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
set -euo pipefail
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$scripts/../.." && pwd)
mode=${1:-unified}
steps=${2:-2}
if [[ ! $mode =~ ^(native|unified)$ || ! $steps =~ ^(2|3|50)$ ]]; then
    echo "Usage: bash $0 [native|unified] [2|3|50] [--section.field=value ...]" >&2
    exit 2
fi
if (( $# )); then shift; fi
if (( $# )); then shift; fi
image=${GSM8K_IMAGE:-hyper-rl:consistency-v0.30.0-cann9.2.1-a3-with-wheels}
model=${GSM8K_MODEL:-/mnt/share/zjy1/models/Qwen3-30B-A3B}
data=${GSM8K_DATA:-/mnt/share/zjy1/datasets/gsm8k/prepared-6400-500}
results=${GSM8K_RESULTS:-/home/z00988596/results/gsm8k/official-moe-a3}
for file in "$model/config.json" "$data/train.parquet" "$data/test.parquet"; do
    [[ -r "$file" ]] || { echo "Missing input: $file" >&2; exit 1; }
done
docker image inspect "$image" >/dev/null
mkdir -p -- "$results"
exec docker run --rm --privileged --network host --ipc host --shm-size 64g \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v "$repo:/repo:ro" -v "$model:/models/Qwen3-30B-A3B:ro" \
    -v "$data:/data/gsm8k:ro" -v "$results:/results" -w /repo \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    -e VLLM_PLUGINS=ascend,hyper_rl -e PYTHONDONTWRITEBYTECODE=1 \
    -e GSM8K_RESULTS=/results \
    "$image" bash -c '
        set -eo pipefail
        source /usr/local/Ascend/cann/set_env.sh
        export PYTHONPATH=/repo:${PYTHONPATH:-}
        python examples/gsm8k/patch_a3_moe_layout.py
        bash docker/install_runtime.sh
        exec bash examples/gsm8k/scripts/run_qwen3_moe_16npu.sh "$@"
    ' run-moe-a3 "$mode" "$steps" "$@"
