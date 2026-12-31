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

# Inside an idle A5 container: OUT NATIVE.yaml HOST_IP NIC NATIVE_ENV
# One continuous policy. Create OUT/STOP to finish after the next publication.
set -eo pipefail
umask 027
out=${1:?Expected output directory}
[[ "$out" = /* && -d "$out" && -z "$(ls -A "$out")" ]] || {
    echo "Expected empty absolute directory: $out" >&2
    exit 1
}
exec >"$out/driver.log" 2>&1
finish_soak() {
    local rc=$?
    echo "$(date -Is) EXIT=$rc"
    echo "$rc" >"$out/exit.code"
}
trap finish_soak EXIT
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
root=$PWD
native=${2:?Expected native run.yaml}
host_ip=${3:?Expected host IP}
nic=${4:?Expected network interface}
native_env=${5:?Expected native environment script}
run_home=$HOME
run_user=$(id -un)
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
helper=examples.gsm8k.scripts.ds41_soak
python3 -m "$helper" "$out" --source "$native" --steps "${STEPS:-2147483647}" --tokens "${TOKENS:-12}"
source "$native_env"
cd "$root"
export HOME="$run_home" USER="$run_user" LOGNAME="$run_user" VLLM_USE_V2_MODEL_RUNNER=1
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1
unset HYPER_RL_UNIFIED_EXECUTION HYPER_RL_CONSISTENCY_PROFILE ENABLE_DEEPSEEK_V4_BRIDGE
mkdir "$out/cann"
export ASCEND_PROCESS_LOG_PATH="$out/cann" ASCEND_GLOBAL_LOG_LEVEL=3
export HCCL_IF_IP="$host_ip" HCCL_SOCKET_IFNAME="$nic" SHMEM_UID_SOCK_IFNAME="$nic"
export GLOO_SOCKET_IFNAME=lo TORCH_GLOO_LAZY_INIT=1 HCCL_DETERMINISTIC=true HCCL_BUFFSIZE=384
export HCCL_IF_BASE_PORT=62400 HCCL_NPU_SOCKET_PORT_RANGE=62400-62550 VLLM_HOST_IP=127.0.0.1
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4 MAX_JOBS=4
echo "$(date -Is) START log=$out/train.log"
torchrun --standalone --nproc-per-node=8 --max-restarts=0 --module examples.gsm8k.scripts.train_ds41_soak "$out" \
    2>&1 | python3 -m "$helper" "$out"
