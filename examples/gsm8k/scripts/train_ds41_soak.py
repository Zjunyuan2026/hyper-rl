# Copyright 2027 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Run synchronous Native DS4.1 GRPO with a collective stop at publication boundaries."""
import argparse
import gc
import logging
import os
from pathlib import Path
import shutil
from typing import Any, Mapping

import torch
import torch.distributed as dist

from hyper_rl.config.loader import load_config
from hyper_rl.trainer.build import build_resources
from hyper_rl.trainer.sync import SyncTrainer


_MIB = 1024**2
_WARMUP = 10
_PATIENCE = 5
_GROWTH_MIB = {"hbm": 4096, "host": 32768, "shm": 8192}
_MIN_FREE_MIB = {"hbm_free": 1024, "available": 65536, "shm_free": 4096, "cgroup_free": 8192}


def _cgroup_memory(root: Path, membership: str) -> dict[str, int]:
    """Read anonymous and shared memory in a Docker memory cgroup, excluding file cache."""
    legacy = root / "memory"
    v1 = (legacy / "memory.stat").is_file()
    folder = legacy if v1 else root
    # A Docker host namespace can expose the entire controller instead of just its leaf.
    for line in membership.splitlines():
        _, controllers, path = line.split(":", 2)
        if ("memory" in controllers.split(",") if v1 else not controllers):
            leaf = folder / path.lstrip("/")
            if ".." not in leaf.parts and (leaf / "memory.stat").is_file():
                folder = leaf
            break
    stats = dict(line.split() for line in (folder / "memory.stat").read_text().splitlines())
    if v1:
        resident = int(stats["total_rss"]) + int(stats.get("total_shmem", 0))
        limit, usage, inactive = "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"
    else:
        resident = int(stats["anon"]) + int(stats["shmem"])
        limit, usage, inactive = "memory.max", "memory.current", "inactive_file"
    result = {"host": resident // _MIB}
    cap = (folder / limit).read_text().strip()
    if cap != "max":
        working = int((folder / usage).read_text()) - int(stats[inactive])
        result["cgroup_free"] = (int(cap) - working) // _MIB
    return result


def _host_memory() -> dict[str, int]:
    stats = _cgroup_memory(Path("/sys/fs/cgroup"), Path("/proc/self/cgroup").read_text())
    meminfo = Path("/proc/meminfo").read_text().splitlines()
    available = next(line.split()[1] for line in meminfo if line.startswith("MemAvailable:"))
    shm = shutil.disk_usage("/dev/shm")
    stats.update(available=int(available) // 1024, shm=shm.used // _MIB, shm_free=shm.free // _MIB)
    return stats


class MemoryGuard:
    """Keep fixed warmup maxima and consecutive violation counts per local resource."""

    def __init__(self) -> None:
        self.baseline: dict[str, int] = {}
        self.counts: dict[str, int] = {}

    def check(self, step: int, sample: dict[str, int]) -> str:
        """Stop immediately on low headroom or after sustained growth beyond warmup."""
        for key, minimum in _MIN_FREE_MIB.items():
            if key in sample and sample[key] < minimum:
                return f"{key}={sample[key]}MiB below {minimum}MiB"
        for key, delta in _GROWTH_MIB.items():
            if key not in sample:
                continue
            if step <= _WARMUP:
                self.baseline[key] = max(self.baseline.get(key, 0), sample[key])
                continue
            growth = sample[key] - self.baseline[key]
            self.counts[key] = self.counts.get(key, 0) + 1 if growth > delta else 0
            if self.counts[key] >= _PATIENCE:
                return f"{key} grew {growth}MiB over baseline for {_PATIENCE} steps"
        return ""


class SoakTrainer(SyncTrainer):
    """Reuse the synchronous lifecycle, including normal worker teardown after a stop."""

    def __init__(self, resources: Any, root: Path) -> None:
        super().__init__(resources)
        self.stop_file = root / "STOP"
        self.guard = MemoryGuard()
        self.stop_reason = ""

    def _sample(self, step: int, rank: int) -> tuple[dict[str, int], str]:
        if rank == 0 and self.stop_file.exists():
            return {}, "STOP"
        if step % 10 == 0 or 1 in self.guard.counts.values():
            gc.collect()
            torch.npu.empty_cache()
        free, total = torch.npu.mem_get_info(self.device)
        if total <= 0 or not 0 <= free <= total:
            raise ValueError(f"Invalid device memory reading {free}/{total}")
        sample = {
            "hbm": (total - free) // _MIB,
            "hbm_free": free // _MIB,
            "allocated": torch.npu.memory_allocated(self.device) // _MIB,
            "reserved": torch.npu.memory_reserved(self.device) // _MIB,
        }
        if rank == 0:
            sample.update(_host_memory())
        return sample, self.guard.check(step, sample)

    def _train_step(self, batch: Mapping[str, Any]) -> None:
        super()._train_step(batch)
        step = self.state.global_step
        rank = dist.get_rank()
        try:
            local = self._sample(step, rank)
        except Exception as error:  # Every peer still enters the same collective on telemetry failure.
            local = {}, f"monitor failed: {error!r}"
        reports = [None] * dist.get_world_size()
        dist.all_gather_object(reports, local)
        errors = [f"rank={index} {reason}" for index, (_, reason) in enumerate(reports)
                  if reason and reason != "STOP"]
        if errors or reports[0][1] == "STOP":
            self.stop_reason = " | ".join(errors) or "STOP"
            self.state.max_steps = step
        if rank == 0:
            devices = [stats.get("hbm") for stats, _ in reports]
            print(f"SOAK step={step} MiB hbm_by_rank={devices} rank0={reports[0][0]} stop={self.stop_reason or '-'}")


def main() -> None:
    """Enter one torchrun job and distinguish a guard trip from an operator stop."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    config = load_config(str(args.root / "run.yaml"), [])
    if int(os.environ["WORLD_SIZE"]) != 8 or int(os.environ["LOCAL_WORLD_SIZE"]) != 8:
        raise ValueError("Expected one eight-device node")
    if int(os.environ["RANK"]) == 0:
        memory = _host_memory()
        reason = MemoryGuard().check(0, memory)
        if reason:
            raise RuntimeError(f"Insufficient initial memory: {reason}")
        print(f"SOAK host preflight MiB {memory}")
    trainer = SoakTrainer(build_resources(config), args.root)
    trainer.train()
    if trainer.stop_reason and trainer.stop_reason != "STOP":
        raise RuntimeError(f"SOAK memory guard stopped training: {trainer.stop_reason}")


if __name__ == "__main__":
    main()
