# GSM8K training examples

**English** | [简体中文](README.zh.md)

Use the paired native and unified runs to compare GSM8K reward, step time and rollout throughput with full models. To check sampled-token log-probability equality after an operator or parallelism change, use the [two-step consistency checks](../consistency/README.md).

<a id="deepseek-v4-1-parallel"></a>

## DeepSeek V4.1 single-node tests

For the [40-layer Flash model builder and 16-device commands](README.zh.md#40-层-flash-缩放模型与单机-16-卡验证),
use the bundled [official Flash metadata](assets/DeepSeek-V4.1-Flash/) offline. Run
`python -m examples.gsm8k.scripts.prepare_deepseek_v41_model --divisor 8`
for a meta-device parameter count. Add `--output "$PAIR"` to export random, paired HF and vLLM text checkpoints.
Divisor 4 keeps eight index heads for TP8. Divisor 8 keeps four for TP4.
Set `CP_SEQUENCE_LENGTH=4097` in `MODE=cp_consistency` for long synthetic inputs. The default remains 385.
Use `CP_NO_PADDING=1 CP_SEQUENCE_LENGTH=384` for a uniform-length control. Check
`gradient_diagnostics` in each CP2/4 summary for module norm ratios, cosine similarities and sign flips
over all gradients. The pass criteria are unchanged.

Add `CP_COMPARE_PADDING=1` to that uniform control for a training-only comparison on models with
up to four layers and input lengths up to 512. Each mesh repeats its forward with four masked
positions appended to the same tokens. Only the original batch is updated. Each `padding.json`
reports the worst valid response position and layer differences in Engram hashes, attention outputs,
expert sets and MLP outputs. CP2/4 also compare their unpadded traces with CP1 in `vs_cp1`.
These additional diagnostics do not affect the verdict.

For a training-only routing control, run the following command with the same model environment.

```bash
MODE=cp_consistency CP_ROUTE_REPLAY=1 CP_COMPARE_PADDING=0 CP_NO_PADDING=1 CP_SEQUENCE_LENGTH=384 CP=1 EP=1 GLOBAL_PROMPTS=8 bash examples/gsm8k/scripts/run_deepseek_v41_parallel.sh 8 1 8 1
```

CP1 saves the original ordered expert IDs in `cp1/routes.pt`. Native CP2/4 and replay CP2/4 each
start from the same weights. Replay uses local slices of CP1 IDs with differentiable current scores,
including during backward recomputation. This control requires unpadded inputs, TP1, EP1 and one
document per micro-batch. It runs independently of vLLM and rollout router replay. Compare the
native and replay errors in `route_comparison.json`. The replay field `overridden_sets` counts
token-layer expert sets replaced during scoring. Any tolerance failure still yields a nonzero exit
after all five reports are written. Missing or inconsistent route coverage stops the test early.

To inspect a single Engram gate during training, set `CP_ENGRAM_PROBE=layer,hc,row,position`.
All indices are zero-based. The row is global and the position indexes the unshifted input.

```bash
MODE=cp_consistency CP_ENGRAM_PROBE=3,3,19,229 CP_COMPARE_PADDING=0 CP_NO_PADDING=1 CP_SEQUENCE_LENGTH=384 GLOBAL_PROMPTS=8 CP=1 EP=1 bash examples/gsm8k/scripts/run_deepseek_v41_parallel.sh 8 1 8 1
```

This runs only CP1 capture and CP2/4 replay with the same thresholds. The local input shard must
uniquely identify the row within its DP batch. The probe retains the graph that received gradients
across checkpoint recomputation. See `engram_comparison.json` for observed gate values, gradients
and the local slope (`dot_grad / gate_grad` when defined). Each case saves tensors in `engram.pt`.
For the chosen HC stream, the probe estimates a token's WKV gradient from the outer product of
its Key gradient (divided by DP×CP for HP averaging) and the projection input. Subtracting its
difference from CP1 gives the residual at HC, Key, WKV and global gradient scope.
`removed_energy_fraction` is the signed fractional decrease in squared error, including cross terms.
Rounding can affect this estimate. It does not measure the effect of removing a token from training.

Trace all three meshes in one forward-only run. The probe detects layer-zero sliding-window attention
and CSA2 compression ratios 1 and 2. The fixed unpadded length must be divisible by four and within 257–512.

```bash
MODE=cp_attention CP_SEQUENCE_LENGTH=384 GLOBAL_PROMPTS=8 CP=1 EP=1 bash examples/gsm8k/scripts/run_deepseek_v41_parallel.sh 8 1 8 1
```

Each mesh checks initial weights and runs one ordinary and two traced Actor scoring passes.
Read `[CP attention]` and `attention_comparison.json` for repeatability, the earliest observed difference
from CP1, and received KV compared with actual sender values, including overlapping window positions.
Coordinates use zero-based global rows and token positions. Compressed KV stages use global compressed
key IDs. `compressed_transport` checks the received full or prefix bank against its senders. `topk`
compares global selections per query, ignoring trailing padding. `sparse_changes_with_matched_q_kv`
counts changed outputs with identical queries, raw windows, selected IDs and selected compressed KV.
Mask handling and kernel rounding
can both affect this count. `fp32_samples` compares both meshes with HP's CPU reference at each
shard's first, last and worst attention positions. Temporary tensors are removed on launcher exit.
Repeat or transport failures return a nonzero status after writing the report. Numerical differences
are diagnostic only. Use `cp_consistency` for the separate training checks.

Analyze the saved single-step AdamW updates on CPU with PyTorch and PyYAML from the repository root.
Pass a run directory or its parent to select the latest complete Engram probe. Use `--config` for a
different launch YAML and `--details` for per-tensor calibration.

```bash
python examples/gsm8k/scripts/analyze_deepseek_v41_adamw.py "${LOG_DIR:-output/deepseek_v41}"
```

`measured` covers the whole model. Error fractions use the sum of squared update differences.
`simulation` uses only saved gradients. It excludes tensors where CPU reconstruction differs by over
0.5% from the CP1 delta vector, replay delta norm or delta difference norm. This leaves CP acceptance
unchanged. Check `measured_error_coverage` before interpreting estimated fractions by strict sign flip
and CP1 gradient magnitude (`small` means below 1e-5). Replay cases only store norms for updates.
`token` estimates the signed reduction in global squared update error and residual relative L2 when
replacing only the selected HC Key outer product with CP1's, holding clipping and other gradients fixed.

Run from the repository root. With the project test dependencies installed, the following checks cover topology,
packed sequences, reload and diagnostics without an NPU, checkpoints or data.

```bash
python -m pytest -q tests/ut/trainer/test_deepseek_v41_parallel.py \
  tests/ut/rollout/test_rollout_topology.py tests/ut/utils/test_monitoring_metrics.py
```

For A3, use Python 3.12, CANN 9.2.1, vLLM and vLLM-Ascend 0.30.0, the pinned Hyper-Parallel wheel and training dependencies.
Choose the block matching your devices. Replace the absolute paths with a matching pair of HF and vLLM checkpoints
including tokenizers, a GSM8K parquet file and a fresh writable log directory supporting symlinks.
Arguments are **trainer DP, trainer TP, rollout DP, rollout TP**. Trainer DP × TP × CP and rollout DP × TP must each equal the visible device count.
The two roles take turns on the same devices. EP shares the trainer devices.

### Training CP on eight devices

Set the model, data, device and log variables in the 4L4E example below. Use the same launcher with
`CP` set per command (default 1). Keep the native rollout at DP8/TP1. Run one command at a time.

```bash
RUN=examples/gsm8k/scripts/run_deepseek_v41_parallel.sh
CP=2 PREFLIGHT_ONLY=1 bash "$RUN" 4 1 8 1
CP=1 STEPS=2 bash "$RUN" 8 1 8 1
CP=2 STEPS=2 bash "$RUN" 4 1 8 1
CP=4 STEPS=2 bash "$RUN" 2 1 8 1
```

The launcher scales local prompts and responses with trainer DP and keeps one document per forward.
These smoke runs exercise the training path. Numerical comparisons require identical weights, tokens and targets.

### Fixed-input CP comparison

Use the same model, dataset, device and output paths as the 4L4E run. From the repository root run

```bash
MODE=cp_consistency CP=1 EP=1 GLOBAL_PROMPTS=8 bash examples/gsm8k/scripts/run_deepseek_v41_parallel.sh 8 1 8 1
```

The launcher runs CP1, CP2 and CP4 sequentially, starting each from the same checkpoint for one Actor update.
The usual preflight still runs. No rollout server is started. CP1 saves 32 synthetic sequences and fixed targets.
The reference uses CP1 scores and the old scores subtract 0.03 times the centered, normalized advantages.
Allow disk space for initial parameters, gradients, updates and mismatches. See `summary.json` in the printed
report directory and `cp*/parameters/comparison.json` for individual tensors. Initial weights must match exactly.
Diagnostic gates use mean/max absolute LogProb errors of 0.01/0.2, loss tolerances of 2% or 1e-4, and about 2%
global relative L2 for gradients and updates. Per-parameter gradients also use 2% L2 and 5% peak limits with a
1e-7 floor. Per-parameter update errors are diagnostic. A failed numerical comparison returns nonzero after CP4.

### DP and TP regression runs

Each block runs preflight, unchanged-policy reload, three synthetic-reward steps and three GSM8K steps in sequence.
Preflight checks files and configuration only. A failed command stops the sequence.

### 4L4E on 8 devices, trainer EP 4

```bash
unset EP EDP_SHARD ENGRAM_ASSETS PREFLIGHT_ONLY DEEPSEEK_V41_HCPRE
export HF_MODEL=/models/DeepSeek-V41-tiny-4L-4E-hf
export VLLM_MODEL=/models/DeepSeek-V41-tiny-4L-4E-vllm
export TRAIN_DATA=/data/gsm8k/train.parquet
export LOG_DIR=/output/deepseek_v41/4l4e
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOBAL_PROMPTS=8 STEPS=3 DEEPSEEK_V41_RUNTIME=compat
RUN=examples/gsm8k/scripts/run_deepseek_v41_parallel.sh

PREFLIGHT_ONLY=1 bash "$RUN" 2 4 4 2 &&
MODE=reload bash "$RUN" 2 4 4 2 &&
MODE=reward_fixture bash "$RUN" 2 4 4 2 &&
MODE=train bash "$RUN" 4 2 4 2
```

### 8L8E on 16 devices, trainer EP 8

```bash
unset EP EDP_SHARD ENGRAM_ASSETS PREFLIGHT_ONLY DEEPSEEK_V41_HCPRE
export HF_MODEL=/models/DeepSeek-V41-tiny-8L-8E/hf
export VLLM_MODEL=/models/DeepSeek-V41-tiny-8L-8E/vllm
export TRAIN_DATA=/data/gsm8k/train.parquet
export LOG_DIR=/output/deepseek_v41/8l8e
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export GLOBAL_PROMPTS=16 STEPS=3 DEEPSEEK_V41_RUNTIME=compat
RUN=examples/gsm8k/scripts/run_deepseek_v41_parallel.sh

PREFLIGHT_ONLY=1 bash "$RUN" 4 4 8 2 &&
MODE=reload bash "$RUN" 4 4 8 2 &&
MODE=reward_fixture bash "$RUN" 4 4 8 2 &&
MODE=train bash "$RUN" 8 2 8 2
```

### Check the results

```bash
grep -hE 'completed |reload=0->1|rollout_log_probs_diff_mean|Failed to load weights|Traceback|Non-finite' "$LOG_DIR"/*.log
```

Look for `completed reload`, `completed reward_fixture` and `completed train`. Investigate NaNs, weight-loading failures and tracebacks.

- **Reload** requires identical greedy tokens before and after publication and a maximum absolute LogP difference
  within `RELOAD_ATOL` (default 0.01). Both models measured zero.
- **Synthetic rewards** assign scores 0 through 3 by sample index within each prompt. Expect `reward/mean=1.5`,
  `train/advantage_min < 0 < train/advantage_max` and a finite positive `train/gradient_norm` at every step.
- **Both training modes** require positive `training/log_probs_valid_tokens`, finite `training/rollout_log_probs_diff_mean`
  and `weight_sync/streaming_acked_buckets` equal to a positive `weight_sync/streaming_bucket_count`.
  Three-step token-weighted LogP MAE (synthetic / GSM8K) measured 0.003667 / 0.003511 for 4L4E and
  0.004830 / 0.004710 for 8L8E. These are reference observations. Both models scored zero on GSM8K, so the runs do not establish convergence.

The tested checkpoints have two Engram heads and support rollout TP 1 or 2. EP defaults to 1 for trainer TP 1,
otherwise to the greatest common divisor of device and expert counts. The launcher uses the HF checkpoint's
`engram_assets.json` or rebuilds it from the rollout configuration. For a separate file, export `ENGRAM_ASSETS` after the unset line.
These runs used `compat` for cropped models. Native execution and full-scale training remain unverified.
See the [Chinese guide](README.zh.md#deepseek-v4-1-parallel) for additional layouts and runtime options.

## 50-step training recipes

| Model | Native | Unified | Launcher |
| --- | --- | --- | --- |
| Qwen3-4B · 8 NPUs | [Config](configs/qwen3_4b_gsm8k_native_50step.yaml) | [Config](configs/qwen3_4b_gsm8k_unified_50step.yaml) | [Host Docker launcher](scripts/run_qwen3_4b_8npu.sh) · [Commands](#launch-on-eight-devices) |
| Qwen3-30B-A3B · 16 NPUs | [Config](configs/qwen3_30b_a3b_gsm8k_native_16npu.yaml) | [Config](configs/qwen3_30b_a3b_gsm8k_unified_16npu.yaml) | [In-container launcher](scripts/run_qwen3_moe_16npu.sh) · [Commands](#launch-on-sixteen-devices) |

Both models use the same [data preparation and checksum verification](#prepare-the-data). See [50-step results](#50-step-results) for the measured rewards.

## Other training recipes

| Task | Configuration |
| --- | --- |
| Qwen3-4B with Codex | [Codex GRPO](configs/qwen3_4b_gsm8k_codex_50step.yaml) |
| GSPO with the internal runner | [GSPO](configs/qwen3_4b_gsm8k_gspo.yaml) |
| PPO with a Critic and the internal runner | [PPO](configs/qwen3_4b_gsm8k_ppo.yaml) |
| Model-based rewards with the internal runner | [Reward Model](configs/qwen3_4b_gsm8k_model_reward.yaml) |
| DeepSeek Harness | [DeepSeek Harness](configs/deepseek_multi_turn.yaml) |
| Qwen3-30B-A3B with the internal runner | [MoE GRPO](configs/qwen3_30b_a3b_gsm8k_vllm.yaml) |
| Qwen3-30B-A3B with Codex | [MoE Codex](configs/qwen3_30b_a3b_codex_multi_turn.yaml) |

Select a recipe for the algorithm and agent runner, then override deployment-specific paths in the CLI.
The Codex recipe retains its existing 50-step filename; use `--train.max_steps` to choose the run length.
See the [MoE guide](../../docs/moe_code_agent.md) for router replay and the
[Agentic RL guide](../../docs/agentic_rl.md) for external runners.

## Run training

Run from the repository root. Each update uses 128 questions with 8 responses per question and a limit of 1,024 generated tokens per response. Training samples at temperature 1. Validation uses greedy generation on 500 fixed questions.

### Prepare the data

Start from the full RL-format GSM8K train/test parquet files (7,473/1,319 rows, with `prompt` and `extra_info`). The script samples 6,400/500 rows without replacement, initializes Python seed 42 independently for each split and preserves draw order. If the prepared files are already available, skip sampling and verify the digests below.

~~~bash
example=examples/gsm8k
export GSM8K_DATA=/absolute/path/to/gsm8k-6400-500
source_data=/absolute/path/to/full-rl-format-gsm8k
mkdir -p "$GSM8K_DATA"
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/$example/scripts:/scripts:ro" -v "$source_data:/source:ro" \
  -v "$GSM8K_DATA:/prepared" --entrypoint python \
  swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/hyper-rl:v0.23.0.post1-code-agent-arm64 \
  /scripts/prepare_50step_data.py /source /prepared
~~~

Verify the prepared splits on the host.

~~~bash
(cd "$GSM8K_DATA" && sha256sum -c - <<'SHA256'
c6042460fb5167bee9f972177c643ecb7f25c33333d77b852415d04cc0239670  train.parquet
29e894be64353f5d4b2caa445be5b9e33d4e1dfd5c73a0bd337db247013ee29a  test.parquet
SHA256
)
~~~

### Launch on eight devices

The full Qwen3-4B model uses FSDP8/TP1 for training and DP4 × TP2 for rollout. Both recipes use Actor-recomputed old log-probabilities, graph execution, prefix caching and chunked prefill. Unified also uses Level 3, PIK and V4 attention.

Run the two commands sequentially on eight available NPUs. Give each run a new results directory. The recipes save every five steps. Allow about 540 GiB per run for ten checkpoints at the measured size of about 53 GiB each, plus space for logs. The launcher selects the image and installs the RL runtime from the mounted checkout. Unified requires the patched V4 wheel. [Wheel build script](../../docker/build_v4_wheel.sh) · [Runtime images](../../docker/README.md)

~~~bash
export GSM8K_MODEL=/absolute/path/to/Qwen3-4B
runs=/absolute/path/to/results
GSM8K_RESULTS="$runs/native" "$example/scripts/run_qwen3_4b_8npu.sh" native

export V4_WHEEL=/absolute/path/to/flash_attn_npu-0.5.0+hpbi1-cp312-cp312-linux_aarch64.whl
GSM8K_RESULTS="$runs/unified" "$example/scripts/run_qwen3_4b_8npu.sh" unified
~~~

For offline installation, set `EXTRA_WHEELS` to a directory containing the wheels for `peft==0.21.2` and `accelerate==1.12.0`. Logs go to `$GSM8K_RESULTS/train.log`. The resolved configuration is in `checkpoints/effective_config.json`. Append `--train.max_steps=3` for a short smoke run.

### Launch on sixteen devices

Run sequentially from the repository root inside a container with Hyper-RL, vLLM-Ascend 0.30 and the required operators installed. The full Qwen3-30B-A3B model uses FSDP8/TP2/EP8 for training and DP8/TP2/EP16 for rollout. Both recipes use full decode graphs and up to 128 sequences per engine. The launcher creates a separate run directory under `GSM8K_RESULTS` for each invocation.

~~~bash
export GSM8K_MODEL=/models/Qwen3-30B-A3B
export GSM8K_DATA=/data/gsm8k-6400-500
export GSM8K_RESULTS=/results
runner=examples/gsm8k/scripts/run_qwen3_moe_16npu.sh
bash "$runner" native 50
bash "$runner" unified 50
~~~

Use `2` in place of `50` for a smoke run. Native defaults to disabled router replay. Append `--train.router_replay.mode=R3` to the native command to enable it. Each run records sampled-token probability differences between Actor and rollout in `train.log`, launch metadata in `run-info.txt` and device samples in `resources.log`.

## 50-step results

### Qwen3-4B

Both runs completed 50 single-turn GRPO updates on eight NPUs, using rule-based rewards and greedy evaluation on the same 500 questions. Native used vLLM 0.23 and Unified used vLLM 0.30.

| Metric | Native | Unified |
| --- | ---: | ---: |
| Initial validation correct | 179/500 (35.8%) | 195/500 (39.0%) |
| Step 50 validation correct | 472/500 (94.4%) | 465/500 (93.0%) |
| Mean training seconds/step, steps 41–50 | 89.08 | 116.61 |
| Rollout output tokens/s, steps 41–50 | 12,219 | 11,184 |

Step time includes rollout, training and weight publication. Validation and checkpointing are timed separately. Rollout throughput divides total generated tokens by total generation time in the window. Separate unified checks at steps 5 and 25 compared full-vocabulary logits for 380,967 and 211,810 response tokens respectively. The maximum absolute difference was zero in both. Three independent cold-start evaluations of the unified step 50 weights each scored 465/500 (mean 93.0%, sample standard deviation 0). All 500 response texts and per-question rewards matched. This measures evaluation repeatability for fixed weights. Each training curve represents one run.

![GSM8K training and validation rewards for Qwen3-4B](images/qwen3_4b_gsm8k_reward.png)

### Qwen3-30B-A3B

At step 50, native and unified each answered 468/500 questions correctly (93.6%). Both runs recorded valid probability comparisons at every training step. Unified reported a maximum absolute sampled-token log-probability difference of zero in all 50 steps. Mean training step time was 248.25 s for native and 371.61 s for unified.

![GSM8K training reward and validation accuracy over 50 steps for Qwen3-30B-A3B](images/qwen3_30b_a3b_gsm8k_reward.png)

## Rewards and agent interaction

The rule-based reward is implemented in `agent.py::compute_gsm8k_reward()`.
It extracts the answer from the generated text and compares it with the dataset answer.
The model-based reward recipe uses its configured reward model instead.

Use the selected YAML recipe to configure multi-turn interaction, chat templates,
turn limits, and observation budgets. CLI overrides can adjust these values for a run.

See the [vLLM guide](../../docs/vllm_rollout.md) for rollout settings.
