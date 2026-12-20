#!/usr/bin/env bash
# One dedicated 16-NPU A3 host. Probe the Miles text checkpoint without starting a trainer.
set -euo pipefail
model=${VLLM_MODEL:?Set VLLM_MODEL to the converted BF16 checkpoint}
unset VLLM_MODEL
port=${PORT:-18541}
command -v curl >/dev/null || { echo "curl is required for the completion probe"; exit 1; }
mkdir -p "${LOG_DIR:-/tmp}"
logdir=$(mktemp -d "${LOG_DIR:-/tmp}/v41-ep16.XXXXXXXX")
echo "Results: $logdir"
if [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
    set +u
    source /usr/local/Ascend/cann/set_env.sh || exit 1
    set -u
fi
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT ENABLE_DEEPSEEK_V4_BRIDGE
export HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-62600}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-$HCCL_IF_BASE_PORT-$((HCCL_IF_BASE_PORT + 199))}
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_HOST_IP=127.0.0.1
export PYTHONUNBUFFERED=1 GLOO_SOCKET_IFNAME=lo
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENGINE_READY_TIMEOUT_S=7200
# Avoid a second pinned host allocation when vLLM restores processed experts to CPU.
export VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=${VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY:-1}
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-$(seq -s, 0 15)}
view="$logdir/model"
python3 - "$model" "$port" "$view" <<'PY'
import json
import os
import shutil
import socket
import sys
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

root = Path(sys.argv[1]).resolve()
cfg = json.loads((root / "config.json").read_text())
weights = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
files = set(weights.values())
print("vLLM", version("vllm"), "vLLM-Ascend", version("vllm-ascend"), "shards", len(files))
ascend = Path(find_spec("vllm_ascend").origin).parent
if not (ascend / "model_executor/offloader/prefetch.py").is_file():
    sys.exit(f"Missing Ascend weight prefetch implementation in {ascend}. Check the A3 image before loading.")
if (cfg.get("num_hidden_layers"), cfg.get("n_routed_experts")) != (40, 384) or cfg.get("quantization_config"):
    sys.exit("Expected a full Miles BF16 text checkpoint")
if len(files) != 44 or len(weights) != 46968 or any(not (root / f).is_file() for f in files):
    sys.exit("Incomplete V4.1 Flash checkpoint")
devices = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
if len(devices) != 16 or len(set(devices)) != 16:
    sys.exit("Expected 16 distinct visible NPUs")
# On A3, the two shared Engram tables can use int8 codes and one FP32 scale per 32 entries.
if shutil.disk_usage("/dev/shm").free < sum(cfg["engram_num_embeddings"]) * 288:
    sys.exit("Insufficient /dev/shm for the two shared Engram tables")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", int(sys.argv[2])))

# Miles flattens text_config. vLLM reads YaRN before max_position_embeddings is set on flat configs.
if "rope_scaling" not in cfg or not cfg.get("max_position_embeddings"):
    sys.exit("Missing Miles RoPE or context length settings")
top = {"model_type", "architectures", "dtype", "transformers_version", "bos_token_id", "eos_token_id",
       "pad_token_id", "image_token_id"}
native = {key: value for key, value in cfg.items() if key in top}
native["text_config"] = {key: value for key, value in cfg.items() if key not in top}
# vLLM also calls get_config(tokenizer_name), independently of --hf-config-path.
view = Path(sys.argv[3])
view.mkdir()
for name in ("tokenizer.json", "tokenizer_config.json"):
    if not (root / name).is_file():
        sys.exit(f"Missing {root / name}")
for path in root.iterdir():
    if path.name != "config.json" and not path.name.startswith("."):
        (view / path.name).symlink_to(path, target_is_directory=path.is_dir())
(view / "config.json").write_text(json.dumps(native, indent=2))
PY

# Keep 27 layers of routed experts on device to leave host headroom for weight post-processing.
echo "EP16: offload 13/40 expert layers, disable_pin_memory=$VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY"
python3 -m vllm.entrypoints.cli.main serve "$view" --host 127.0.0.1 --port "$port" --served-model-name ds41 \
    --language-model-only --dtype bfloat16 --data-parallel-size 2 --tensor-parallel-size 8 --enable-expert-parallel \
    --tokenizer "$view" --api-server-count 1 --enable-ep-weight-filter \
    --offload-backend prefetch --offload-group-size 3 --offload-num-in-group 1 --offload-prefetch-step 1 \
    --offload-params experts --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --additional-config '{"weight_nz_mode":0}' --safetensors-load-strategy lazy --enforce-eager --block-size 128 \
    --max-model-len 1024 --max-num-batched-tokens 1024 --max-num-seqs 2 --gpu-memory-utilization 0.9 \
    > >(tee "$logdir/server.log") 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
url="http://127.0.0.1:$port"
until curl --noproxy '*' -fs --max-time 3 "$url/health" >/dev/null; do
    if ! kill -0 "$pid" 2>/dev/null; then
        echo "Server exited before becoming healthy. See $logdir/server.log" >&2
        exit 1
    fi
    if (( SECONDS >= 7200 )); then
        echo "Server did not become healthy within 7200s. See $logdir/server.log" >&2
        exit 1
    fi
    sleep 5
done
curl --noproxy '*' -fsS --max-time 600 "$url/v1/completions" -H 'Content-Type: application/json' \
    -d '{"model":"ds41","prompt":"1 + 1 =","temperature":0,"max_tokens":8,"logprobs":1,"ignore_eos":true}' \
    >"$logdir/response.json"
python3 - "$logdir" <<'PY'
import json
import math
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
choice = json.loads((root / "response.json").read_text())["choices"][0]
probs = choice["logprobs"]["token_logprobs"]
if len(probs) != 8 or not all(map(math.isfinite, probs)):
    sys.exit("Missing or nonfinite token log probabilities")
print("Generation PASS", repr(choice["text"]), probs)
log = (root / "server.log").read_text(errors="replace")
ranks = set(map(int, re.findall(r"EP Rank (\d+)/16\].*?number of experts: 24/384\b", log)))
# vLLM's info_once defaults to local rank zero. Do not infer all ranks' ownership from this log.
print("EP16 ranks reporting 24/384 experts:", sorted(ranks))
if not ranks or "PrefetchOffloader] Initialized 13 modules" not in log:
    sys.exit("Missing EP16 or expert prefetch evidence; inspect server.log")
print("EP16 and expert prefetch initialization confirmed")
print("V4.1 standalone inference PASS")
PY
