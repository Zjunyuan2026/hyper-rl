# SGLang 同步 GRPO 接入

首个配方使用单机 16 张 Ascend NPU 和完整 Qwen3-30B-A3B。该路径处于实验阶段，尚未在 NPU 上验收。
训练沿用 HyperParallel 的 DP Shard 8、TP 2、EP 8、EDP Shard 2。每个训练 DP 组的 TP rank 0
管理一个独立的 SGLang TP 2 进程组，共 8 个本机服务。每个服务的内部 DP 为 1。

## 准备环境

- 按[运行环境说明](../docker/README.md)安装固定的 HyperParallel 官方 wheel、匹配的 CANN、Torch 和 torch_npu。
- 在独立推理环境中安装兼容 Ascend 的 SGLang、sgl-kernel-npu、safetensors。仅热更新模式需要可用的 torch-memory-saver。
  实现按 SGLang v0.5.10 的 [HTTP 接口](https://github.com/sgl-project/sglang/blob/v0.5.10/python/sglang/srt/entrypoints/http_server.py)
  和[内存适配器](https://github.com/sgl-project/sglang/blob/v0.5.10/python/sglang/srt/utils/torch_memory_saver_adapter.py)
  编写。该版本号标识接口基线，Ascend 镜像和内存管理实现仍需实测。请在隔离的单机训练环境使用本地控制接口。
- 使用含 config.json、tokenizer、model.safetensors.index.json 和全部原始分片的 HF 模型目录。
  数据目录需包含 train.parquet 和 test.parquet，使用 prompt、extra_info 字段。
- 默认 HTTP 端口为 30000、30100 至 30700。每个副本独占 100 个 HCCL 端口，合计 62000–62799。
  启动器默认训练通信端口为 64600–64799。更换范围时请保持隔离。
- 所有进程必须能读写同一结果目录。每步写入全量权重，新旧两版短暂共存。按 BF16 约 60 GB/版估算，
  至少预留两版空间并留出余量。实际使用量随 Actor 参数类型变化，另需考虑训练检查点和日志。

## 在远程主机准备推理环境

使用同一台单机 16 卡 Linux 主机。先验证驱动、具体芯片型号、可用卡和共享目录，确认资源归属。
训练容器沿用仓库原有环境和官方 wheel。不要在其中直接用 pip 覆盖 Torch 或 torch_npu。
[SGLang v0.5.10 的 NPU 构建文件](https://github.com/sgl-project/sglang/blob/v0.5.10/docker/npu.Dockerfile)
默认面向 A3、CANN 8.5.0、Python 3.11、Torch 2.8.0、torch_npu 2.8.0.post2。
训练仓库的 pyproject.toml 使用 Torch 2.10.0、torch_npu 2.10.0.post7。两者需分别准备。

1. 在目标容器中准备独立的推理 Python 环境和对应 CANN。按上述构建文件选择架构与芯片对应的
   sgl-kernel-npu 包。固定 SGLANG_TAG=v0.5.10，并指定与目标机器匹配的 SGLANG_KERNEL_NPU_TAG。
   构建文件默认使用 main，不能据此推断当前 main 的算子包兼容旧版 Torch。
2. 设置 HYPER_RL_SGLANG_PYTHON 为推理环境的 Python 或可执行包装脚本绝对路径。
   若两侧需要不同的 CANN，用包装脚本清除训练侧库路径并加载推理环境，如下所示。
   示例路径需替换为实际环境。单独的 Python 虚拟环境无法隔离 CANN 动态库。

```bash
#!/usr/bin/env bash
set -eo pipefail
unset PYTHONHOME PYTHONPATH CONDA_PREFIX VIRTUAL_ENV ASCEND_HOME_PATH ASCEND_OPP_PATH
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver
source /opt/inference/ascend-toolkit/set_env.sh
exec /opt/inference/venv/bin/python "$@"
```

3. 给包装脚本执行权限。保留启动器传入的 ASCEND_RT_VISIBLE_DEVICES 和 HCCL 端口。
   当前实现由训练进程启动本地子进程，模型、代码和结果路径均须对该子进程可见。
   不支持直接指定另一台主机上的常驻 HTTP 服务。
4. 在训练容器内导出变量并执行预检。预检会检查设备可见性、模型分片、双份磁盘空间、Qwen3 MoE、
   split_qkv_rmsnorm_rope。热更新模式还需给预检传入 --memory-saver。导入成功无法证明算子和分配器能在实际 NPU 正确执行。

```bash
export HYPER_RL_SGLANG_PYTHON=/opt/inference/sglang-python
"$HYPER_RL_SGLANG_PYTHON" examples/gsm8k/scripts/check_sglang_ascend.py /models/Qwen3-30B-A3B /results
```

## 单独检查一组 TP 2 推理服务

使用训练容器的 Python 启动客户端，通过 HYPER_RL_SGLANG_PYTHON 指定服务端环境。
仅在分配给本次测试的两张空闲卡上执行。下面以物理卡 0、1 为例，环境变量只作用于该命令。
该测试不启动训练进程，不需要 GSM8K 数据集，也不需要先通过 16 卡预检。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m examples.gsm8k.scripts.probe_sglang_tp \
    --model /models/Qwen3-30B-A3B
```

客户端在同一对卡上先后启动两次 SGLang，每次完成贪心解码探测和四条随机采样请求。
日志中的 inference_only 只说明推理路径完成。两次都读取初始模型，策略版本保持为 0。
如需测试显存休眠与原权重在线重载，可追加 `--memory-saver`。指定 `--port` 可修改 HTTP 端口。

## 启动两步验证

在仓库根目录的 Linux 训练容器中执行以下命令。

```bash
export GSM8K_MODEL=/models/Qwen3-30B-A3B
export GSM8K_DATA=/data/gsm8k
export GSM8K_RESULTS=/results
bash examples/gsm8k/scripts/run_qwen3_moe_16npu.sh sglang 2
```

[示例配置](../examples/gsm8k/configs/qwen3_30b_a3b_gsm8k_sglang_16npu.yaml)
每步使用 8 道题、每题采样 4 个回答，最多生成 1024 个 token。默认关闭评估和保存。
可将步数改成 50，启动器会打开最终检查点。此配方的采样量与 native 性能基线不同。

## 执行和故障处理

1. 完成训练状态卸载后，推理服务按实际 TP 组的设备列表启动。请求直接携带 token ID。
   TP 组校验请求一致性，只有组内 rank 0 采样，其他 rank 复用相同的 token 和环境结果。
2. 服务返回的每个回答必须具有当前权重版本和有效的结束原因。启用概率采集时，
   使用温度 1、无截断采样，检查概率对应的 token ID。Actor 重算更新前的策略概率。
3. 默认设置 enable_memory_saver=false，采样后关闭服务进程组，释放推理资源并完成训练更新。全部 rank 按一致顺序执行 Full Gather。
   rank 0 将融合 QKV 和分组专家还原为 HF 权重，按原始分片头校验名称和形状。
   单个参数可能超过 bucket_size_mb，分桶不会拆开单个参数。
4. Actor 卸载后，各组从刚导出的快照重新启动 SGLang。两步测试共启动三次，分别加载版本 0、1、2。
   每次启动和热更新后，所有服务都要生成两个 token，检查预填充、解码、概率与服务端策略版本。
   该探测采用固定输入和贪心解码，不计入训练样本。
   每个副本需要确认加载成功，且 server_info 的模型路径和版本必须匹配。
   所有副本确认后才允许新版本采样，随后清理上一版临时目录。异常时停止训练，禁止继续使用部分更新的副本。
   异常强杀可能留下临时分片，清理前需确认对应服务已退出。

只支持单轮内部环境、规则奖励、同步 GRPO 和磁盘发布。暂不支持异步、分离部署、R3、Unified 和蒸馏。
需要在目标环境验证内存池的实际释放量、HCCL 集合通信、MoE 权重更新数值、第二步采样版本及训练稳定性。
两步运行只能验证链路，学习效果需另看同题奖励差异、梯度和独立评估。

## 两步验收

启动器在训练进程全部正常退出后解析本次 train.log。固定两步验收使用默认批量、单轮和关闭评估的配置。
依次要求版本 0 采样、8 个副本确认版本 1、第一步训练指标、版本 1 采样、8 个副本确认版本 2、第二步指标。
每步 32 个回答，至少一题组内奖励不同，梯度范数为正，损失有限，有有效 token 和优化器更新。
第 1 步对照原始 HF 分片，第 2 步对照第 1 步快照。每步至少一个参数在转为 BF16 后仍有差异，
验收记录的 changed_bf16 字段给出首个不同的张量名称。两个快照的张量 SHA256 也必须不同。通过后写入 two-step-evidence.json。摘要来自训练侧导出，
无法单独证明推理侧每个算子读到的张量数值完全一致。若奖励全部相同，保留失败记录并检查回答和截断情况。

本路径依靠磁盘发布，无 NPU IPC 直传，也不复用 vLLM Worker。全量哈希和磁盘 I/O 都会增加耗时。
默认的重启方式用额外启动耗时换取更少的运行时依赖。若目标环境支持显存休眠和在线重载，
可以显式追加 `--rollout.sglang.enable_memory_saver=true`。该模式通过 release/resume 接口切换内存，
调用 update_weights_from_disk 并清空旧缓存。两种模式均要求所有副本成功，不自动切换模式。

## A3 首轮联调日志

在仓库根目录设置好上述模型路径和推理解释器。先选择两张已分配的空闲卡，在 Bash 子进程中执行探针。
子进程退出后，双卡可见性设置不会影响后续 16 卡训练。

~~~bash
(
  diag=$(mktemp -d) || exit 1
  echo "Probe directory: $diag"
  export HYPER_RL_SGLANG_LOG_DIR="$diag/sglang"
  status=0
  ASCEND_RT_VISIBLE_DEVICES=0,1 python -m examples.gsm8k.scripts.probe_sglang_tp \
    --model "$GSM8K_MODEL" > "$diag/probe.log" 2>&1 || status=$?
  echo "$status" > "$diag/exit_code"
  python examples/gsm8k/scripts/summarize_sglang_run.py "$diag" | tee "$diag/diagnostics.txt"
  exit "$status"
)
~~~

探针成功后再运行上面的 16 卡两步命令。启动器退出时会生成 diagnostics.txt。
若进程卡住或被强制终止，可使用下面的命令读取当前日志。将 RUN_DIR 设为启动时打印的结果目录。

~~~bash
python examples/gsm8k/scripts/summarize_sglang_run.py "$RUN_DIR" > "$RUN_DIR/diagnostics-live.txt"
~~~

先提供执行命令和摘要，检查并删除其中的敏感路径、数据及凭据。摘要只做有限的脱敏。
如需追查启动失败，按 SGLANG_START 对应的副本和策略版本查找 sglang/replica-*-v*.log。
同版本重复启动会追加到同一个文件。若出现 OOM，保留 resources.log 中故障时间附近的采样。

## CPU 测试

在安装项目测试依赖的环境执行以下命令。测试通过模拟服务和小张量检查接口，无需启动推理服务。

```bash
python -m pytest tests/ut/config/test_sglang_config.py tests/ut/rollout/test_sglang*.py \
  tests/ut/weight_sync/test_sglang_weight_sync.py tests/ut/trainer/test_trainer_orchestration.py
```
