#!/usr/bin/env bash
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

# Inside the A5 container: OUT NATIVE.yaml UNIFIED.yaml HOST_IP NIC NATIVE_ENV UNIFIED_ENV
# Use a fresh empty output directory. Run once with docker exec -d for the entire sequence.
set -eo pipefail
umask 027
out=${1:?Expected output directory}
[[ "$out" = /* && -d "$out" && -z "$(ls -A "$out")" ]] || {
    echo "Expected empty absolute directory: $out" >&2
    exit 1
}
exec >"$out/driver.log" 2>&1
stage=setup
finish_pair() {
    local rc=$?
    echo "STAGE=$stage EXIT=$rc"
    echo "$rc" >"$out/exit.code"
}
trap finish_pair EXIT
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
root=$PWD
native=${2:?Expected native run.yaml}
unified=${3:?Expected unified run.yaml}
host_ip=${4:?Expected host IP}
nic=${5:?Expected network interface}
native_env=${6:?Expected native environment script}
unified_env=${7:?Expected unified environment script}
for path in "$native" "$unified" "$native_env" "$unified_env"; do
    [[ -s "$path" && -r "$path" ]] || { echo "Missing input: $path"; exit 1; }
done
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
report=examples.gsm8k.scripts.benchmark_ds41
python3 -m "$report" "$out" --prepare "$native" "$unified"

# Isolate the two Ascend runtime environments, including the model runner and operator overlays.
run_stage() (
    local folder="$out/$stage" run_home=$HOME run_user
    run_user=$(id -un)
    if [[ "$stage" = A* ]]; then
        source "$native_env"
        export VLLM_USE_V2_MODEL_RUNNER=1
    else
        source "$unified_env"
    fi
    cd "$root"
    export HOME="$run_home" USER="$run_user" LOGNAME="$run_user"
    export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1
    unset HYPER_RL_UNIFIED_EXECUTION HYPER_RL_CONSISTENCY_PROFILE ENABLE_DEEPSEEK_V4_BRIDGE
    mkdir "$folder/cann"
    export ASCEND_PROCESS_LOG_PATH="$folder/cann" HCCL_IF_IP="$host_ip" HCCL_SOCKET_IFNAME="$nic"
    export SHMEM_UID_SOCK_IFNAME="$nic" GLOO_SOCKET_IFNAME=lo TORCH_GLOO_LAZY_INIT=1
    export HCCL_DETERMINISTIC=true HCCL_BUFFSIZE=384 HCCL_IF_BASE_PORT=62400
    export HCCL_NPU_SOCKET_PORT_RANGE=62400-62550 VLLM_HOST_IP=127.0.0.1
    export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4 MAX_JOBS=4
    if [[ "$stage" = B2 ]]; then
        exec torchrun --standalone --nproc-per-node=8 examples/consistency/scripts/run_consistency.py \
            "$folder/run.yaml" --audit-actions --report "$folder/report.json"
    fi
    exec torchrun --standalone --nproc-per-node=8 scripts/train_rl.py "$folder/run.yaml"
)

for stage in A2 B2 A100 B100; do
    echo "$stage" >"$out/current"
    echo "$(date -Is) START $stage"
    run_stage >"$out/$stage/train.log" 2>&1
    python3 -m "$report" "$out/$stage"
done
echo "PASS DS41 A/B $out/comparison.json"
