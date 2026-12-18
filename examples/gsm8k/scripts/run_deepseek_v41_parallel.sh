#!/usr/bin/env bash
# Single-node synchronous GRPO. Arguments are train DP, train TP, rollout DP, rollout TP.
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ $# != 4 ]]; then
    echo "Usage: CP=1|2|4 bash $0 TRAIN_DP TRAIN_TP ROLLOUT_DP ROLLOUT_TP" >&2
    exit 2
fi
dp=$1 tp=$2 rdp=$3 rtp=$4
cp_size=${CP:-1}
[[ $cp_size =~ ^(1|2|4)$ ]] || { echo "CP must be 1, 2 or 4" >&2; exit 2; }
prompts=${GLOBAL_PROMPTS:-8}
steps=${STEPS:-3}
mode=${MODE:-train}
if [[ $mode == cp_consistency || $mode == cp_attention ]]; then steps=1; fi
for n in "$@" "$prompts" "$steps"; do
    [[ $n =~ ^[1-9][0-9]*$ ]] || { echo "Expected positive integer, got $n" >&2; exit 2; }
done
world=$((dp * tp * cp_size))
if ((world <= 1 || world != rdp * rtp || prompts % dp)); then
    echo "Require train DP*TP*CP = rollout DP*TP > 1 and GLOBAL_PROMPTS divisible by train DP" >&2
    exit 2
fi
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-$(seq -s, 0 $((world - 1)))}
if [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
    set +u
    source /usr/local/Ascend/cann/set_env.sh || exit 1
    set -u
fi
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR ENABLE_DEEPSEEK_V4_BRIDGE
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo
export VLLM_ASCEND_ENABLE_NZ=0 VLLM_BATCH_INVARIANT=0 TASK_QUEUE_ENABLE=2 HCCL_DETERMINISTIC=true
export HCCL_IF_BASE_PORT=64600 HCCL_NPU_SOCKET_PORT_RANGE=64600-64799
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HYPER_RL_VLLM_LEADER_FIRST=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
config=examples/gsm8k/configs/deepseek_v41_tiny_gsm8k_8npu.yaml
args=("$config" "--train.accelerator.dp_shard=$dp" "--train.accelerator.tp=$tp" "--train.accelerator.cp=$cp_size"
    "--rollout.vllm.data_parallel_size=$rdp" "--rollout.vllm.tensor_parallel_size=$rtp"
    "--train.prompt_batch_size=$((prompts / dp))"
    "--train.max_steps=$steps" --evaluation.enabled=false --logging.log_samples=0)
entry=scripts/train_rl.py
if [[ $mode == cp_consistency || $mode == cp_attention ]]; then
    if ((cp_size != 1 || tp != 1 || world % 4 || ${EP:-1} != 1)); then
        echo "Use CP=1 EP=1 with TP1 and a world divisible by 4. The check runs CP1/2/4." >&2
        exit 2
    fi
    degrees=(1 2 4)
fi
case $mode in
    train) ;;
    cp_attention) entry=tests/st/_deepseek_v41_cp_attention.py ;;
    cp_consistency)
        if [[ -n ${CP_ENGRAM_PROBE:-} ]]; then
            export CP_ROUTE_REPLAY=1
        fi
        case ${CP_ROUTE_REPLAY:-0} in
            0) ;;
            1)
                if [[ -n ${CP_ENGRAM_PROBE:-} ]]; then
                    degrees=(1 2_replay 4_replay)
                else
                    degrees+=(2_replay 4_replay)
                fi
                export CP_NO_PADDING=${CP_NO_PADDING:-1} CP_SEQUENCE_LENGTH=${CP_SEQUENCE_LENGTH:-384}
                ;;
            *) echo "CP_ROUTE_REPLAY must be 0 or 1" >&2; exit 2 ;;
        esac
        entry=tests/st/_deepseek_v41_cp_consistency.py
        ;;
    reload) entry=tests/st/_deepseek_v41_reload.py ;;
    reward_fixture)
        args+=(--agentic.module_path=tests.st._deepseek_v41_reward_fixture
               --agentic.environment=deepseek_v41_reward_fixture --rollout.num_return_sequences=4
               --train.learning_gate.enabled=true --train.learning_gate.require_mixed_rewards=true)
        ;;
    *) echo "MODE must be train, reload, reward_fixture, cp_consistency or cp_attention" >&2; exit 2 ;;
esac
logs=${LOG_DIR:-output/deepseek_v41}
mkdir -p "$logs"
logs=$(cd "$logs" && pwd -P)
# Keep compiler include paths stable across runs. Never reuse an interrupted run's files.
work="$logs/runtime"
(umask 077 && mkdir "$work") || { echo "Cannot create $work. Check active jobs or choose a new LOG_DIR." >&2; exit 1; }
trap 'rm -rf -- "$work"' EXIT
log="$logs/${mode}_t${dp}x${tp}_cp${cp_size}_r${rdp}x${rtp}_$(date +%Y%m%d_%H%M%S)_$$.log"
args+=("--train.checkpoint.output_dir=$logs/checkpoints" "--logging.wandb.directory=$logs/wandb")
{
    echo "[DeepSeek V4.1] $mode devices=$ASCEND_RT_VISIBLE_DEVICES train=$dp*$tp*$cp_size rollout=$rdp*$rtp"
    echo "[DeepSeek V4.1] prompts=$prompts steps=$steps log=$log"
    if [[ $mode == reward_fixture ]]; then
        echo "[DeepSeek V4.1] TEST ONLY: synthetic rewards [0, 1, 2, 3] per prompt, independent of answer correctness"
    fi
    python examples/gsm8k/scripts/deepseek_v41_runtime.py "$work" "${args[@]}" || exit $?
    if [[ ${PREFLIGHT_ONLY:-0} == 1 ]]; then exit 0; fi
    export PYTHONPATH="$work:$PYTHONPATH"
    export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$logs/torch_extensions}
    launch=(python -m torch.distributed.run --nproc-per-node="$world" --master-port="${MASTER_PORT:-62599}"
            "$entry" "$work/launch.yaml")
    if [[ $mode == cp_consistency || $mode == cp_attention ]]; then
        report=${log%.log}
        mkdir "$report" || exit 1
        echo "[DeepSeek V4.1] $mode reports: $report"
        action="one optimizer step"
        if [[ $mode == cp_attention ]]; then action="forward only, native plus two traced passes"; fi
        for run in "${degrees[@]}"; do
            degree=${run%%_*}
            echo "[DeepSeek V4.1] fixed batch DP=$((world / degree)) CP=$degree case=cp$run, $action"
            "${launch[@]}" "$report" "$run" || exit $?
        done
        if [[ $mode == cp_attention ]]; then
            python "$entry" "$work/launch.yaml" "$report" report || exit $?
        fi
    else
        "${launch[@]}" || exit $?
    fi
    echo "[DeepSeek V4.1] completed $mode"
} 2>&1 | grep --line-buffered -Fvx 'ninja: no work to do.' | tee "$log"
