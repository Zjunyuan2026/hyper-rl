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
"""CPU checks for bounded Native GRPO monitoring and coordinated decisions."""
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from examples.gsm8k.scripts import train_ds41_soak as soak
from examples.gsm8k.scripts.ds41_soak import prepare, rotate


def test_continuous_recipe(tmp_path):
    """Keep the offload and publication settings without periodic checkpoints."""
    path = Path(__file__).resolve().parents[3] / "examples/gsm8k/configs/deepseek_v41_unified_8npu.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config.pop("consistency")
    config["model"].pop("engram_storage")
    engine = config["rollout"]["vllm"]
    engine["weight_sync"]["bucket_size_mb"] = 721
    engine.update(model_implementation="native", model_path="/native", max_num_batched_tokens=129,
                  engram_config={"cpu_offload": True, "dp_shared_memory": True})
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(config), encoding="utf-8")
    prepare(tmp_path, source, 2**31 - 1, 12)
    result = yaml.safe_load((tmp_path / "run.yaml").read_text(encoding="utf-8"))
    assert result["rollout"]["vllm"] == engine
    assert result["rollout"]["max_new_tokens"] == 12
    assert result["data"]["max_train_samples"] == 6400
    train = result["train"]
    assert train["offload_during_rollout"] and train["max_steps"] == 2**31 - 1
    assert not train["checkpoint"]["save_final"] and train["checkpoint"]["save_steps"] == 0
    with pytest.raises(ValueError, match="response tokens"):
        prepare(tmp_path, source, 1, 129)
    with pytest.raises(FileExistsError):
        prepare(tmp_path, source, 1, 12)


@pytest.mark.parametrize("key,limit", [("hbm", 4096), ("host", 32768), ("shm", 8192)])
def test_fixed_baseline_and_transient_growth(key, limit):
    """A brief excursion resets, sustained growth cannot move the baseline."""
    guard = soak.MemoryGuard()
    for step in range(1, 11):
        assert not guard.check(step, {key: 1000 - step})
    for step in range(11, 15):
        assert not guard.check(step, {key: 1000 + limit})
    assert not guard.check(15, {key: 999 + limit})
    for step in range(16, 20):
        assert not guard.check(step, {key: 1000 + limit})
    assert key in guard.check(20, {key: 1001 + limit})
    assert guard.baseline == {key: 999}


@pytest.mark.parametrize("key", ["available", "shm_free", "hbm_free", "cgroup_free"])
def test_low_headroom_even_in_warmup(key):
    """Do not wait for warmup to complete on low free memory."""
    assert key in soak.MemoryGuard().check(1, {key: 0})


def test_cgroup_versions(tmp_path):
    """Exclude file cache from growth and allow an unbounded v2 cgroup."""
    unit = 1024**2
    (tmp_path / "memory.stat").write_text(f"anon {unit}\nshmem {2 * unit}\nfile {9 * unit}\n")
    (tmp_path / "memory.max").write_text("max\n")
    assert soak._cgroup_memory(tmp_path, "0::/") == {"host": 3}
    legacy = tmp_path / "memory"
    legacy.mkdir()
    (legacy / "memory.stat").write_text("total_rss 0\n")
    legacy = legacy / "docker" / "run"
    legacy.mkdir(parents=True)
    (legacy / "memory.stat").write_text(
        f"total_rss {2 * unit}\ntotal_shmem {unit}\ntotal_inactive_file {3 * unit}\n"
    )
    (legacy / "memory.limit_in_bytes").write_text(str(32 * unit))
    (legacy / "memory.usage_in_bytes").write_text(str(12 * unit))
    assert soak._cgroup_memory(tmp_path, "4:memory:/docker/run") == {"host": 3, "cgroup_free": 23}


@pytest.mark.parametrize("reason", ["", "STOP", "hbm grew", "monitor failed"])
def test_collective_boundary(monkeypatch, tmp_path, reason):
    """All ranks finish the same step even on a remote monitoring failure."""
    trainer = object.__new__(soak.SoakTrainer)
    trainer.state = SimpleNamespace(global_step=0, max_steps=99)
    trainer.stop_file = tmp_path / "STOP"
    trainer.stop_reason = ""
    monkeypatch.setattr(soak.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(soak.dist, "get_rank", lambda: 3)
    monkeypatch.setattr(soak.SyncTrainer, "_train_step", lambda self, batch: setattr(self.state, "global_step", 22))

    def sample(step, rank):
        if reason == "monitor failed":
            raise OSError("missing monitor")
        return {"hbm": 5000}, ""

    def gather(items, local):
        items[:] = [({}, "")] * 8
        items[3] = local
        if reason == "STOP":
            items[0] = {}, reason
        if reason == "hbm grew":
            items[6] = {}, reason

    monkeypatch.setattr(trainer, "_sample", sample)
    monkeypatch.setattr(soak.dist, "all_gather_object", gather)
    trainer._train_step({})
    assert trainer.state.max_steps == (22 if reason else 99)
    assert reason in trainer.stop_reason
    trainer.stop_file.touch()
    assert soak.SoakTrainer._sample(trainer, 22, 0) == ({}, "STOP")


def test_sample_and_cleanup(monkeypatch, tmp_path):
    """Measure whole-device use and avoid collecting caches on every step."""
    calls = []
    trainer = object.__new__(soak.SoakTrainer)
    trainer.stop_file = tmp_path / "STOP"
    trainer.device = "npu:0"
    trainer.guard = soak.MemoryGuard()
    unit = 1024**2
    device = SimpleNamespace(mem_get_info=lambda _: (20000 * unit, 92000 * unit),
                             memory_allocated=lambda _: 1000 * unit,
                             memory_reserved=lambda _: 2000 * unit,
                             empty_cache=lambda: calls.append("cache"))
    monkeypatch.setattr(soak.torch, "npu", device, raising=False)
    monkeypatch.setattr(soak, "gc", SimpleNamespace(collect=lambda: calls.append("gc")))
    monkeypatch.setattr(soak, "_host_memory", lambda: {"host": 512000})
    stats, reason = trainer._sample(1, 0)
    assert not reason and not calls
    assert stats["hbm"] == 72000 and stats["allocated"] == 1000 and stats["host"] == 512000
    stats, reason = trainer._sample(10, 0)
    assert not reason and calls == ["gc", "cache"]
    device.mem_get_info = lambda _: (15000 * unit, 92000 * unit)
    trainer._sample(11, 0)
    trainer._sample(12, 0)
    assert calls == ["gc", "cache"] * 2


def test_rotate(tmp_path):
    """Cap even a stream with no newlines and retain the latest bytes."""
    path = tmp_path / "train.log"
    rotate(BytesIO(b"abcdefghijklmn"), path, 4)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["train.log", "train.log.1", "train.log.2"]
    assert (tmp_path / "train.log.2").read_bytes() == b"efgh"
    assert (tmp_path / "train.log.1").read_bytes() == b"ijkl"
    assert path.read_bytes() == b"mn"
