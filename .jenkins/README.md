# CI integration

## 独立门禁团队部署

首次验收可使用已交付的 `hyper-rl-grpo-30b-8npu-cann93.tar.gz`。本次门禁环境为 openEuler 22.03 LTS-SP1、
Linux aarch64、Ascend 910B3、驱动 26.0.rc1.b080、用户态 CANN 9.3.0.beta.2、CPython 3.12。
以下命令使用 Bash，以 Jenkins agent 的服务账号执行。调度器为两个 NPU 阶段各独占同一台机器上的 8 张 NPU。
该账号需要设备访问权、可写工作区和缓存目录，以及可用的本机回环网络、HCCL 端口。
管理员部署驱动；服务账号可以在用户目录部署 toolkit、910b-ops 和 NNAL/ATB。
宿主机已有其他 CANN 时，在干净的作业 shell 中只加载选定的安装目录。

9.3 仅由 Jenkins 作业加载。个人 9.2 镜像继续使用镜像原有的启动命令；已有用户目录安装的 9.2.1 仍可使用原 env.sh。请将 9.3 装入独立目录，仅在门禁 shell 加载 env-cann93.sh。若旧代理不可用且允许直连华为云仓库，可在安装命令前设置 no_proxy=repo.huaweicloud.com。安装命令需要 curl、sha256sum、unzip、tar 和 zstd。

### 首次安装与资源准备

在包含交付包的目录执行。将配套的 .sha256 文件放在同一目录。

```bash
set -e
sha256sum -c hyper-rl-grpo-30b-8npu-cann93.tar.gz.sha256
mkdir -p "$HOME/hyper-rl-baseline"
tar -xzf hyper-rl-grpo-30b-8npu-cann93.tar.gz -C "$HOME/hyper-rl-baseline"
cd "$HOME/hyper-rl-baseline"
uname -m
npu-smi info
python3 -m pip install --user uv==0.13.13
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12
# 首次新装运行一次。若已部署同版设施，设置 HYPER_RL_CANN_ROOT 指向含 cann/ 和 nnal/ 的根目录。
bash .jenkins/ascend-full/install-cann93.sh
# 系统 libstdc++ 缺 GLIBCXX_3.4.29 时，额外运行 bash .jenkins/ascend-full/install-cxx.sh
source .jenkins/ascend-full/env-cann93.sh
uv sync --project .jenkins/ascend --locked --python 3.12
uv sync --project .jenkins/ascend-full --locked --python 3.12
```

初装需能取得两个 uv.lock 引用的分发文件、Python、CANN 安装包，以及按需使用的 C++ 运行库。
受限网络可预置相同文件及 uv 缓存。CANN 脚本会按 SHA-256 校验
`${XDG_CACHE_HOME:-$HOME/.cache}/hyper-rl-cann` 内的三个安装包。
四个项目专用 wheel 位于交付包的 `.artifacts/`。平台侧另行提供完整的 Hugging Face
Qwen3-30B-A3B 权重、配置、tokenizer 和约定版本的 GSM8K parquet 两个 split。
多分片模型目录应提供完整的 safetensors 分片及对应的 `model.safetensors.index.json`。
训练使用 FSDP4、TP2、EP4；同机推理使用 DP4、TP2，统一执行使用 EP8。
训练期间 BF16 Actor 在 NPU 上执行 AdamW，Reference 使用 CPU offload。原生 GRPO 使用 eager、vLLM 同步调度和一级休眠，以避免异步采样结果依赖额外的主机锁页内存。统一执行使用二级休眠。两项 8 卡 ST 均关闭数据加载器的锁页内存，并在下次采样前通过 full gather 发布权重。已有训练配方省略 `rollout.vllm.async_scheduling` 时沿用 vLLM 的原有默认行为。
示例配方读取 `prompt` 和 `extra_info`，请使用与模型和奖励函数匹配的数据格式。

### Jenkins 作业

首次可在上述 baseline 目录运行。正式 PR 作业从待测提交的 checkout 根目录运行；
把与该提交 lockfile 匹配的四个 wheel 配置到 checkout 的 `.artifacts/`，并确保该提交包含
门禁脚本、两个 uv 项目和测试源码。源码采用 editable 安装，覆盖 checkout 会改变受测版本。
各并发作业使用独立工作区。平台在每个执行 shell 注入以下设置，
根据真实挂载、设备分配及本机空闲端口调整示例值。

```bash
set -eo pipefail
export PATH="$HOME/.local/bin:$PATH"
source .jenkins/ascend-full/env-cann93.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
export RL_ST_MODEL=/models/Qwen3-30B-A3B RL_ST_DATA=/data/gsm8k
export RL_ST_DEVICES=0,1,2,3,4,5,6,7
export RL_ST_RESULT_ROOT="$PWD/output/grpo"
mkdir -p reports "$RL_ST_RESULT_ROOT"
```

首次准入顺序执行以下四个入口。常规 PR 可按本文的变更范围表选择阶段。
拆成不同 Jenkins stage 时，每个 shell 重新加载上述环境。

```bash
bash .jenkins/ascend/gate.sh ut -q --junitxml=reports/ut.xml
bash .jenkins/ascend/gate.sh st-pr -q --junitxml=reports/st-pr.xml
export RL_ST_HCCL_BASE_PORT=62000
bash .jenkins/ascend/gate.sh st-grpo -q --junitxml=reports/st-grpo.xml
```

两项 NPU 测试复用完整模型配方，以单机 8 卡运行两步作业。训练端预留 62000–62099，推理端预留 62600–62799。首次部署需分别取得两个通过结果。

```bash
bash .jenkins/ascend/gate.sh st-consistency -q --junitxml=reports/st-consistency.xml
```

Jenkins 记录受测 Git SHA、制品版本、设备/驱动/CANN、模型和数据版本，保留
`reports/*.xml`、生成的 YAML 以及 `RL_ST_RESULT_ROOT` 中的结果。
作业应传播脚本退出码。首次准入要求 UT 成功，三个 ST 的 XML **各含一个通过用例，
零失败、零错误、零跳过**。缺报告或被选中的 ST 跳过应判为未完成；
独立平台还需将 Jenkins 状态回传并配置为仓库合并检查。

## GRPO merge and environment gates

| Stage | When to select | Acceptance |
| --- | --- | --- |
| `st-pr` | GRPO PRs | Two CPU/Gloo ranks run real GRPO with controlled rewards and a tiny DDP actor. Check parameter updates, publication order, resume and replica equality. |
| `st-grpo` | New Ascend worker, runtime/lock changes, synchronous training or publication changes | 8 colocated NPUs, full Qwen3-30B-A3B, TP2, FSDP4 and EP4. Both steps must produce rewards and valid tokens, run the optimizer, report finite metrics and publish the expected policy version via full gather. Equal rewards can produce a zero gradient. |
| `st-consistency` | Model onboarding, attention kernels or rollout/replay changes | A two-step model-specific GRPO recipe must produce independent rollout log probabilities. Before **each** update require positive valid-token count, finite metrics, and zero maximum sampled-token log-probability difference from actor replay. |

Run `bash .jenkins/ascend/gate.sh st-pr -q` for the CPU check. For the NPU
stages, load the full environment described below, then run:

```bash
source .jenkins/ascend-full/env-cann93.sh
export RL_ST_MODEL=/models/Qwen3-30B-A3B RL_ST_DATA=/data/gsm8k
export RL_ST_DEVICES=0,1,2,3,4,5,6,7
bash .jenkins/ascend/gate.sh st-grpo -q
bash .jenkins/ascend/gate.sh st-consistency -q
```

No external Jenkins job is provisioned by this checkout.
Run the host gate from the repository root on Linux aarch64 with an Ascend
driver and CANN installed. The checked-in HyperParallel wheel requires CPython
3.12. Install uv once with an existing Python, then load the host toolkit
(adjust its path for your installation).

```bash
python3 -m pip install --user uv==0.13.13
export PATH="$HOME/.local/bin:$PATH"
source .jenkins/ascend-full/env-cann93.sh
OMP_NUM_THREADS=2 bash .jenkins/ascend/gate.sh ut -q
bash .jenkins/ascend/gate.sh st-pr -q
```

UT and st-pr use the lightweight lockfile. Use separate workspaces for concurrent jobs.
Pass pytest options after the stage, e.g. `ut --junitxml=ut.xml`.

On dependency changes, edit [the gate manifest](ascend/pyproject.toml),
run `uv lock --project .jenkins/ascend` and validate both stages before
submitting the manifest and lockfile together. Initial setup needs access
to the configured PyPI mirror, the PyTorch CPU index and, if Python 3.12
is missing, uv's Python download service.

Run `.agent/scripts/check_agents_catalog.py`, pre-commit checks and `./build.sh` before release.

## Full ST on an Ascend 910B worker

Use the full gate bundle for a fresh worker. It contains the source, a separate
Python 3.12 lockfile and the ARM64 wheels for HyperParallel, vLLM (empty backend),
Arctic Inference and the patched V4 attention operator. The lock verifies the
wheel hashes. Public dependencies are downloaded on the first sync.

```bash
# On a node with a working 910B driver, install the toolkit and ops once.
bash .jenkins/ascend-full/install-cann93.sh
# Only on nodes with an older libstdc++:
bash .jenkins/ascend-full/install-cxx.sh
source .jenkins/ascend-full/env-cann93.sh
uv sync --project .jenkins/ascend-full --locked
```

The V4 wheel requires libstdc++ with GLIBCXX_3.4.29. On a worker with an
older system library, put a compatible GCC runtime library directory first
in LD_LIBRARY_PATH for the job. The validated host used libstdc++ 15.2.0.
Use separate workspaces and scheduler-allocated devices for concurrent jobs.
