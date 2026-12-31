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
#
# Inside the existing A5 container, use absolute paths and a fresh output directory.
# prepare RUN BASELINE.yaml RELEASE.json
# train   RUN PREPARED_CHECKPOINT HOST_IP IFACE [STEPS]
set -eo pipefail
umask 027
mode=${1:?Expected prepare or train}
run_dir=${2:?Expected empty absolute run directory}
[[ "$run_dir" = /* && -d "$run_dir" && -z "$(ls -A "$run_dir")" ]] || {
    echo "Expected an empty output directory: $run_dir" >&2
    exit 1
}
mkdir "$run_dir/cann"
exec >"$run_dir/$mode.log" 2>&1
trap 'rc=$?; echo "$rc" >"$run_dir/exit.code"; echo "EXIT=$rc"' EXIT
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
if [[ -n "${A5_ENV_FILE:-}" ]]; then
    run_home=$HOME
    run_user=$(id -un)
    source "$A5_ENV_FILE"
    export HOME="$run_home" USER="$run_user" LOGNAME="$run_user"
fi
cd "$root"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export ASCEND_PROCESS_LOG_PATH="$run_dir/cann" HF_HUB_OFFLINE=1
unset HYPER_RL_CONSISTENCY_PROFILE HYPER_RL_UNIFIED_EXECUTION ENABLE_DEEPSEEK_V4_BRIDGE
if [[ "$mode" = prepare ]]; then
    python -m examples.gsm8k.scripts.prepare_ds41_native "$3" "$4" "$run_dir/native" --write
    exit 0
fi
[[ "$mode" = train ]] || { echo "Expected prepare or train"; exit 1; }
model=${3:?Expected prepared checkpoint}
steps=${6:-2}
[[ "$steps" =~ ^[1-9][0-9]*$ && "$steps" -ge 2 ]] || { echo "Need at least two steps"; exit 1; }
export HCCL_IF_IP="${4:?Expected host IP}" HCCL_SOCKET_IFNAME="${5:?Expected network interface}"
export SHMEM_UID_SOCK_IFNAME="$HCCL_SOCKET_IFNAME" GLOO_SOCKET_IFNAME=lo
export HCCL_DETERMINISTIC=true HCCL_BUFFSIZE=384 HCCL_IF_BASE_PORT=62400
export HCCL_NPU_SOCKET_PORT_RANGE=62400-62550 VLLM_HOST_IP=127.0.0.1
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4 MAX_JOBS=4
test -s "$model/model.safetensors.index.json"
cp "$model/native.yaml" "$run_dir/run.yaml"
# A5 requires Model Runner V2 even with PCP=1. Set it before the preflight imports vLLM.
export VLLM_USE_V2_MODEL_RUNNER=1
echo "Native A5 rollout VLLM_USE_V2_MODEL_RUNNER=$VLLM_USE_V2_MODEL_RUNNER"
python - "$model" "$run_dir/run.yaml" "$steps" <<'PY'
import sys
from dataclasses import replace
from pathlib import Path
import yaml
from examples.gsm8k.scripts.prepare_ds41_native import configure_native_engram
from hyper_rl.algorithm.loss import build_algorithm
from hyper_rl.config.validate import validate_config
from vllm.engine.arg_utils import AsyncEngineArgs

model, recipe, steps = sys.argv[1:]
config = yaml.safe_load(Path(recipe).read_text(encoding="utf-8"))
vllm = config["rollout"]["vllm"]
if ("consistency" in config or vllm["model_implementation"] != "native"
        or Path(vllm["model_path"]).resolve() != Path(model).resolve()):
    raise ValueError("Unexpected native checkpoint or model implementation")
configure_native_engram(config)
config["train"]["max_steps"] = int(steps)
config["train"]["checkpoint"]["output_dir"] = str(Path(recipe).parent / "ckpt")
validate_config(config, build_algorithm(config["algorithm"]))
Path(recipe).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
print("Native DS4.1 configuration validated", vllm)

# Resolve the image's platform overrides and revalidate Engram before starting eight trainers.
options = {key: vllm[key] for key in (
    "data_parallel_size", "tensor_parallel_size", "enable_expert_parallel", "engram_config",
    "dtype", "max_model_len", "max_num_seqs", "max_num_batched_tokens", "block_size",
    "enable_chunked_prefill", "enable_prefix_caching", "async_scheduling", "compilation_config",
    "enforce_eager", "gpu_memory_utilization", "kv_cache_memory_bytes", "seed", "logprobs_mode",
) if key in vllm}
args = AsyncEngineArgs(model=model, tokenizer=model, language_model_only=True, enable_sleep_mode=True,
                       additional_config={"weight_nz_mode": 0}, **options)
resolved = args.create_engine_config()
table = replace(resolved.engram_config)
if not (resolved.use_v2_model_runner and table.cpu_offload and table.dp_shared_memory):
    raise ValueError(f"Unexpected A5 native V2 Engram configuration: {table}")
print("PASS Native V2 Engram preflight", table, "training CPU offload disabled")
PY
torchrun --standalone --nproc-per-node=8 scripts/train_rl.py "$run_dir/run.yaml"
python -m examples.gsm8k.scripts.report_ds41_native "$run_dir/train.log" "$steps"
