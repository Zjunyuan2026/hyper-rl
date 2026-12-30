#!/usr/bin/env bash
# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Run inside an existing eight-device A5 container with a prepared 4L192E recipe.
set -eo pipefail
umask 027
config=${1:?Pass the existing run.yaml}
run_dir=${2:?Pass an empty absolute output directory}
host_ip=${3:?Pass the HCCL host IP}
nic=${4:?Pass the HCCL network interface}
[[ "$run_dir" = /* && -d "$run_dir" && -z "$(ls -A "$run_dir")" ]] || {
    echo "Expected an empty output directory: $run_dir" >&2
    exit 1
}
mkdir "$run_dir/cann"
exec >"$run_dir/train.log" 2>&1
trap 'rc=$?; echo "$rc" >"$run_dir/exit.code"; echo "EXIT=$rc"' EXIT
cp "$config" "$run_dir/run.yaml"
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
if [[ -n "${A5_ENV_FILE:-}" ]]; then
    run_home=$HOME
    run_user=$(id -un)
    source "$A5_ENV_FILE"
    export HOME="$run_home" USER="$run_user" LOGNAME="$run_user"
fi
cd "$root"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export ASCEND_PROCESS_LOG_PATH="$run_dir/cann" HCCL_IF_IP="$host_ip"
export HCCL_SOCKET_IFNAME="$nic" SHMEM_UID_SOCK_IFNAME="$nic" GLOO_SOCKET_IFNAME=lo
export HCCL_DETERMINISTIC=true HCCL_BUFFSIZE=384 HCCL_IF_BASE_PORT=62400
export HCCL_NPU_SOCKET_PORT_RANGE=62400-62550 VLLM_HOST_IP=127.0.0.1
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4 MAX_JOBS=4

python - "$run_dir/run.yaml" <<'PY'
import sys
from pathlib import Path

import yaml

import hyper_rl
from hyper_rl.weight_sync.model_adapter import ModelWeightAdapter

print("Hyper-RL", hyper_rl.__file__)
if Path(hyper_rl.__file__).resolve().parent != Path.cwd().resolve() / "hyper_rl":
    raise RuntimeError("Unexpected Hyper-RL import path")
if not hasattr(ModelWeightAdapter, "chunkable_experts"):
    raise RuntimeError("Missing DS4.1 expert chunk support")
cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
train, rollout = cfg["train"], cfg["rollout"]["vllm"]
offload = (train["fsdp_config"]["enable_offload"], train["reference_cpu_offload"], train["offload_during_rollout"])
if any(flag is not False for flag in offload):
    raise ValueError("Expected all training CPU offload flags to be false")
if (cfg["model"]["registry_name"] != "deepseek_v41" or rollout["model_implementation"] != "unified"
        or rollout["weight_sync"]["strategy"] != "full_gather" or rollout["weight_sync"]["bucket_size_mb"] != 64
        or rollout["max_num_batched_tokens"] != 129 or train["world_size"] != 8
        or train["accelerator"]["ep_size"] != 8):
    raise ValueError("Expected unified DS4.1 EP8, 64 MiB full-gather buckets and 129 batched tokens")
print("PASS DS4.1 recipe preflight")
PY

torchrun --standalone --nproc-per-node=8 examples/consistency/scripts/run_consistency.py "$run_dir/run.yaml" \
    --train.max_steps=2 --train.checkpoint.output_dir="$run_dir/ckpt" --audit-actions --report "$run_dir/report.json"

python - "$run_dir/report.json" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if not (report["passed"] and report["audit_actions"] and report["completed_steps"] == 2
        and [check["step"] for check in report["checks"]] == [1, 2]):
    raise RuntimeError("Expected two completed, audited steps")
for check in report["checks"]:
    if not (check["audited_actions"] == check["log_probs_valid_tokens"] > 0 and check["bit_mismatches"] == 0
            and check["sampled_version"] == check["step"] - 1
            and check["rollout_log_probs_diff_max"] == check["rollout_log_probs_diff_mean"] == 0):
        raise RuntimeError(f"Invalid action audit: {check}")
print("PASS 2 STEPS 0DIFF")
PY
