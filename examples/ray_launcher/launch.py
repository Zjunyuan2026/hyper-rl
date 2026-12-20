# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Run one copy of the native torchrun entry point per dedicated Ray node."""
import os
from pathlib import Path
import signal
import subprocess
import sys

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy


# Pass job settings only. Each Ray worker inherits its own CANN, network and device environment.
_SETTINGS = (
    "HF_MODEL", "VLLM_MODEL", "TRAIN_DATA", "ENGRAM_ASSETS", "LOG_DIR", "CP", "PCP", "EP", "EDP_SHARD",
    "GLOBAL_PROMPTS", "STEPS", "MODE", "PREFLIGHT_ONLY", "DEEPSEEK_V41_RUNTIME", "HYPER_PARALLEL_HF_LOADER",
    "TRAIN_HCCL_PORT", "TRAIN_HCCL_RANGE", "OMP_NUM_THREADS",
)


def run_node(script: str, args: list[str], settings: dict[str, str], rank: int, devices: int) -> None:
    """Run a native launcher and terminate its torchrun process group on cancellation."""
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
    if (len(visible) != devices or not all(device.isdecimal() for device in visible)
            or len(set(map(int, visible))) != devices):
        raise RuntimeError(f"Unexpected Ray NPU assignment on node {rank}: {visible}")
    # Ray can return IDs in set order. torch_npu counts zero devices for non-ascending IDs.
    ordered = sorted(visible, key=int)
    env = dict(os.environ, **settings, USE_RAY="0", NODE_RANK=str(rank))
    env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(ordered)
    env.pop("RAY_ADDRESS", None)
    print(f"Starting node {rank} on {ray.util.get_node_ip_address()} with devices {visible} -> {ordered}", flush=True)
    process = subprocess.Popen(["bash", script, *args], env=env, start_new_session=True)
    try:
        if process.wait():
            raise RuntimeError(f"Node {rank} exited with status {process.returncode}")
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def main() -> None:
    """Submit only to the hosts explicitly assigned to this job, in rank order."""
    script, *args = sys.argv[1:]
    hosts = os.environ["RAY_NODES"].split(",")
    if len(hosts) != len(set(hosts)) or not all(hosts) or int(os.getenv("NNODES", len(hosts))) != len(hosts):
        raise ValueError("RAY_NODES must list one distinct IP per node, master first")
    devices = int(args[2]) * int(args[3]) * int(os.environ.get("PCP", "1"))
    settings = {key: os.environ[key] for key in _SETTINGS if key in os.environ}
    settings.update(NNODES=str(len(hosts)), MASTER_ADDR=hosts[0], MASTER_PORT=os.getenv("MASTER_PORT", "62599"))
    ray.init(address=os.getenv("RAY_ADDRESS", "auto"))
    nodes = {node["NodeManagerAddress"]: node for node in ray.nodes() if node["Alive"]}
    for host in hosts:
        if host not in nodes or nodes[host]["Resources"].get("NPU", 0) != devices:
            raise RuntimeError(f"Expected a dedicated Ray node with {devices} NPUs at {host}. Check ray status.")
    task = ray.remote(num_cpus=1, resources={"NPU": devices}, max_retries=0)(run_node)
    pending = []
    try:
        for rank, host in enumerate(hosts):
            placement = NodeAffinitySchedulingStrategy(node_id=nodes[host]["NodeID"], soft=False)
            pending.append(task.options(scheduling_strategy=placement).remote(
                str(Path(script).resolve()), args, settings, rank, devices,
            ))
        while pending:
            ready, pending = ray.wait(pending)
            ray.get(ready)
    finally:
        for ref in pending:
            ray.cancel(ref, force=False)
        if pending:
            ray.wait(pending, num_returns=len(pending), timeout=40)


if __name__ == "__main__":
    main()
