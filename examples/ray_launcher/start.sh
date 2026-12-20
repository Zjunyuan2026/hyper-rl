#!/usr/bin/env bash
# Run once in each dedicated Pod on an isolated Ray network, head first.
set -euo pipefail
head=${1:?Pass the head IP on every node}
ip=${HCCL_IF_IP:?Set HCCL_IF_IP to the current node IP}
port=${RAY_PORT:-6379}
devices=${NPUS_PER_NODE:-16}
[[ $devices =~ ^[1-9][0-9]*$ ]] || { echo "Invalid NPUS_PER_NODE" >&2; exit 2; }
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-$(seq -s, 0 $((devices - 1)))}
args=(--node-ip-address="$ip" --resources="{\"NPU\":$devices}" --disable-usage-stats)
if [[ $ip == "$head" ]]; then
    exec ray start --head --port="$port" --include-dashboard=false "${args[@]}"
fi
exec ray start --address="$head:$port" "${args[@]}"
