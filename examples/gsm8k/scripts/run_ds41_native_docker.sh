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
# Run on the host with an existing /workspace and /results bind mount.
# Arguments: CONTAINER HOST_BASELINE_RUN RELEASE_CONFIG HOST_IP
# To reuse a completed conversion, set NATIVE_MODEL to its absolute container path.
set -euo pipefail
umask 027
container=${1:?Expected container name}
baseline=${2:?Expected baseline directory under the host results mount}
release=${3:?Expected release config.json}
host_ip=${4:?Expected host IP}
steps=${STEPS:-2}
nic=$(ip -o -4 addr show up | awk -v ip="$host_ip" '{split($4,a,"/");if(a[1]==ip){split($2,b,"@");print b[1]}}')
[[ -n "$nic" && "$nic" != *$'\n'* ]] || { echo "No unique interface for $host_ip"; exit 1; }
results=$(dirname "$baseline")
[[ -s "$baseline/run.yaml" && -s "$baseline/report.json" && "$(cat "$baseline/exit.code")" = 0 ]] || {
    echo "Expected a completed unified baseline at $baseline"
    exit 1
}
user=$(id -u):$(id -g)
options=(-u "$user" -w /workspace -e "HOME=/home/$(id -un)" -e "A5_ENV_FILE=${A5_ENV_FILE:-/tmp/a5-env.sh}")
launcher=examples/gsm8k/scripts/run_ds41_native.sh
sudo docker exec "${options[@]}" "$container" test -r "/results/${baseline##*/}/run.yaml"
check_idle() {
    local processes info
    processes=$(sudo docker top "$container" -eo pid,etime,comm)
    if grep -Eiq 'python|torchrun|vllm|pt_elastic|run_consistency' <<< "$processes"; then
        echo "Container is busy"
        echo "$processes"
        exit 1
    fi
    info=$(npu-smi info)
    if [[ $(grep -c 'No running processes found in NPU' <<< "$info") != 8 ]]; then
        echo "Need eight idle NPUs"
        echo "$info"
        exit 1
    fi
}
check_idle
job=$(mktemp -d "$results/grpo4l-native.XXXXXX")
dir=/results/${job##*/}
echo "RUN=$job"
sudo docker exec "${options[@]}" "$container" test -w "$dir"
model=${NATIVE_MODEL:-}
if [[ -z "$model" ]]; then
    mkdir "$job/prepare"
    cp "$release" "$job/release.json"
    sudo docker exec -d "${options[@]}" "$container" bash "$launcher" prepare "$dir/prepare" \
        "/results/${baseline##*/}/run.yaml" "$dir/release.json"
    model="$dir/prepare/native"
    echo "Preparing $model. Log: $job/prepare/prepare.log"
    for i in {1..30}; do
        if [[ -f "$job/prepare/prepare.log" ]]; then break; fi
        sleep 1
    done
    [[ -f "$job/prepare/prepare.log" ]] || { echo "Preparation did not start"; exit 1; }
    previous=""
    until [[ -s "$job/prepare/exit.code" ]]; do
        latest=$(tail -n 1 "$job/prepare/prepare.log")
        if [[ "$previous" != "$latest" ]]; then echo "$latest"; previous=$latest; fi
        sleep 10
    done
    tail -n 12 "$job/prepare/prepare.log"
    [[ "$(cat "$job/prepare/exit.code")" = 0 ]] || exit 1
fi
echo "Reusable checkpoint: NATIVE_MODEL=$model"
sudo docker exec "${options[@]}" "$container" test -s "$model/native.yaml"
check_idle
mkdir "$job/train"
sudo docker exec -d "${options[@]}" "$container" bash "$launcher" train "$dir/train" "$model" "$host_ip" "$nic" "$steps"
echo "Submitted. Follow $job/train/train.log"
for i in {1..30}; do
    if [[ -s "$job/train/train.log" ]]; then break; fi
    sleep 1
done
if [[ -f "$job/train/train.log" ]]; then tail -n 16 "$job/train/train.log"; fi
if [[ -s "$job/train/exit.code" ]]; then exit "$(cat "$job/train/exit.code")"; fi
