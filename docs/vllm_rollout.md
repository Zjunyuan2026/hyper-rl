# vLLM Rollout

**English** | [简体中文](vllm_rollout.zh.md)

## Scope

Native-vLLM remains the default. Optional unified execution registers HP Qwen3 Dense and MoE models,
reusing the training builder, replacement plan and supported parallel strategies.
Shared V4 attention, Level 3, PIK and graph-capable unified EP retain paged KV, prefix caching, chunked prefill
and `FULL_AND_PIECEWISE` graphs. See [Unified Execution](../hyper_rl/unified_execution/README.md) for recipes and scope.
The plugin entry point is `hyper_rl.rollout.vllm_plugin:install_runtime_hooks`, which installs weight synchronization, tool evidence, partial service, and required sampling fixes.
Version-sensitive private lifecycle hooks must match supported vLLM/vLLM-Ascend combinations; unknown versions fail explicitly.

## Qwen3-30B-A3B

MoE uses the HP replacement rules declared in this run's YAML and native rollout. Existing constraints such as GRPO, colocation, and disabled EPLB remain; MoE PPO and disjoint deployment are unsupported.
full_gather reconstructs per-expert checkpoint weights from GroupedExperts shards and updates target storage through native layerwise reload.
Receivers retain independent tensors to prevent dangling references after bucket release; acknowledgments must cover every DP×TP worker.

## DeepSeek V4.1 text GRPO

This downstream integration adds the `DeepseekV41ForCausalLM` identity, dense-to-packed
training input adaptation, a separate `rollout.vllm.model_path`, and checkpoint-style
weight publication. See the [tiny recipe](../examples/gsm8k/configs/deepseek_v41_tiny_grpo.yaml).
The input adapter right-pads each packed document to the least common multiple
of the model's compression ratios, as required by candidate-pool attention.
It restores logits only at original token coordinates; alignment padding does
not become a sampled token or a loss target.
Use colocated native vLLM, `full_gather`, eager inference, and training FSDP with
TP/CP/PP/EP and DP replication set to one. The inherited V4 identity uses the same
publication adapter; it has no separate real-device acceptance result here.

HyperParallel owns model construction and training operators; vLLM-Ascend owns
inference operators. Reuse the pinned HyperParallel package in the prepared image;
`bash docker/install_runtime.sh` verifies its version and registers the RL plugin.
Do not replace HyperParallel with an arbitrary source checkout.
The runtime must also provide matching DSV4.1 vLLM-Ascend support. The generic runtime
installer does not patch or rebuild inference operators.

The training checkpoint uses the flat HyperParallel configuration while the rollout
checkpoint uses the nested vLLM configuration and matching initial tensors/tokenizer.
Publication maps attention, mHC, and expert names into the rollout namespace, then uses
native layerwise reload to preserve Ascend fused-expert layouts. Role construction
freezes the Engram embedding table before optimizer construction. These tables are
loaded from the rollout checkpoint and excluded from publication; keep them identical
between roles. Publication rejects a table that has been made trainable again.

On the affected Ascend A3 runtime, the HcPre premix-tail fix is an external prerequisite:
in `csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h`, the `CopyIn(xGm[...], xLocal, ...)`
inside the stage-2 tail loop must use `curRowFactor * tilingData->hcMult`, rather than
`tilingData->stage2RowFactor * tilingData->hcMult`, for the row count. Verify the exact
source revision, back up the runtime, compile `hc_pre` for `ascend910_93`, and replace
only its kernel directory, per-op config, AscendC source directory and dynamic script.
Do not overwrite the shared op libraries or global kernel configuration with a
single-op package. This repository does not install that fix automatically.

CPU regression tests cover adapter shapes/gradients and publication contracts with
explicit backend mocks. They do not establish real-device numerical consistency,
full-model support, or learning quality. A zero reward from random tiny weights is
not evidence of learning; missing rollout log-probabilities are not zero discrepancy.

<!-- markdownlint-disable-next-line MD033 -->
<a id="moe-r3-路由重放"></a>

### MoE R3 Router Replay

`train.router_replay.mode: R3` enables expert capture and Actor replay; the default is `disabled`.
See the [MoE guide](moe_code_agent.md#moe-r3) for detailed scope.

## Ownership

All training ranks participate in parameter gathering; the coordinator rank manages the shared HTTP control endpoint.
Workers acknowledge versions after actual loading completes; a DP engine return value cannot replace acknowledgment from every physical worker.
Configuration validation distinguishes colocated device mappings from disjoint device sets and verifies endpoint consistency across training ranks.

## Requests and Admission

Requests must carry a committed policy version. After pausing admission, wait for active requests to finish or pause them through the partial protocol before updating parameters.
Token IDs, raw logprobs, worker version, and optional routing traces return together; tool/observation tokens do not become model actions.
The sampler fix restores RNG offsets for discarded requests during partial prefill; it does not recreate the deleted consistency-model path.

## Policy Lifecycle

Rollout wakes only after training releases shard and optimizer residency. Publication failure neither wakes the KV cache nor commits a version.
Admission resumes only after loading, cache handling, and committed-version checks all succeed.
Restart recovery begins with the new process's actual state and republishes Actor; an old checkpoint version does not prove that new workers have loaded it.

## Weight Synchronization

`WeightPublisher` directly implements streaming full_gather, without a strategy-selection layer around a single implementation.
Colocation uses IPC; disjoint deployment uses HCCL. Transfer one bucket at a time and release it after acknowledgment; an oversized parameter occupies its own bucket.
Bucket plans cache only names and layouts, not fully gathered parameters; tied weights and MoE mappings retain their respective native loading semantics.
The old `direct_reshard` configuration and RPCs have been removed.

## Configuration

```yaml
rollout:
  engine: vllm
  vllm:
    model_implementation: native
    weight_sync:
      strategy: full_gather
      bucket_size_mb: 128
```

This illustrates fields only; launch with a complete example configuration declaring the model, data, algorithm, and devices.
Before running, install both the main project and `.`, verify that `hyper_rl.__file__` resolves to the current checkout, and inspect plugin metadata for the new entry point.

## Validation Status

CPU unit tests validate transaction ordering, failure propagation, parameter content, single-bucket memory lifecycles, and recovery protocols.
NPU training, actual IPC/HCCL, MoE, vLLM graph capture, and long-term learning must each be accepted separately on explicitly allocated devices.
Historical device results do not automatically establish that device paths pass after this refactor.

## Change Gates

Do not make tests pass by disabling probability recording, relaxing version checks, or skipping worker acknowledgments.
Entry points, configuration, plugins, and receivers must migrate together; see the [architecture](architecture.md) for the complete contract.
