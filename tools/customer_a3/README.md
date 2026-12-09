# Personal A3 validation launcher

This launcher is for the existing customer A3 container and its personal mounts.
It does not create a Kubernetes job, change host networking, or download models.
Run it inside the container with Python 3.12 and `-S`; initialization loads CANN
before importing the training environment.

## Commands

Save `validate.py` as `/home/rl/validate.py` once. Then use:

```bash
# Eight devices, two steps, current source mounted at /repo.
python -S /home/rl/validate.py mine --background

# Eight devices, two steps, colleague source at /home/rl/hyper-rl.
python -S /home/rl/validate.py colleague --background

# Select a different step count; each invocation creates fresh outputs.
python -S /home/rl/validate.py mine 50 --background

# Follow the latest launch or training log. Ctrl+C only exits this viewer.
python -S /home/rl/validate.py log
```

The source checkout is imported directly. Both source checkouts remain unchanged.
The API-leader-first shutdown correction is installed in memory in each training
rank. A different source fingerprint or a newly created container triggers full
initialization again; ordinary repeated runs reuse the initialization marker.

## Existing inputs

- New source: `/repo`, mounted read-only from the personal Git checkout.
- Colleague source: `/home/rl/hyper-rl`.
- Colleague config: `/home/rl/experiments/dsv41_tiny/rl_dsv41_tiny_abA.yaml`.
- Router shim: `sitecustomize.py` and `patch_topk_softplus_sqrt.py` in that experiment directory.
- Models: `/home/rl/models/DeepSeek/DeepSeek-V41-tiny-4L-4E-{hf,vllm}`.
- Dataset: `/home/rl/datasets/gsm8k-6400-500/{train,test}.parquet`.
- Compiled HcPre stage: `/home/rl/tmp/hcpre-fixed.dCezw3`.

These external assets are not included in this repository. The tiny model has
random initial weights; this test does not establish full-model support or learning.
The staged operator must match the tested A3 `ascend910_93` runtime and image.

## Initialization and outputs

First initialization backs up the four HcPre items and `AsyncLLM` source, then
installs the staged HcPre files with digest verification. Only HcPre-specific
items are copied; shared operator API libraries and global configurations remain
unchanged. The installed vLLM shutdown method is structurally checked before its
output-task cancellation is moved ahead of engine shutdown. Unknown implementations
fail explicitly. The source file is backed up before replacement.

Usage telemetry is disabled with `VLLM_NO_USAGE_STATS=1` and `DO_NOT_TRACK=1`.
The output task is cancelled before its producer is stopped. The Hyper-RL client
signals its API leader first, retaining bounded process-group escalation for
unresponsive processes. Genuine engine exceptions remain visible.

The existing `docker/install_runtime.sh` registers the Hyper-RL plugin entrypoint.
The lightweight source requires the pinned HyperParallel package already installed
in the image. NPU availability and the router shim are verified once during
initialization. No training or optimizer algorithm is changed by the launcher.

Per-run files live under `/home/rl/results/validation/` and include `train.yaml`,
`launch.json`, `train.log`, `result.json`, and checkpoints. The source digest is
recorded. A lock prevents two launcher runs from sharing devices; it does not
detect unrelated manually started NPU workloads. Master/API ports are checked
before starting. Avoid running manual training at the same time.

A zero trainer exit status is insufficient by itself: the launcher also requires
the final step metric and checkpoint-export message and rejects the observed usage
thread and `EngineDeadError` failures. Other warnings remain in the full log.

The shutdown logic has CPU regression tests. The complete launcher and shutdown
fix still require an A3 two-step run in the customer container; earlier manual
two-step success is not evidence that these new shutdown changes are validated.
