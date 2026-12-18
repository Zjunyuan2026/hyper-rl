# GSM8K 训练示例

[English](README.md) | **简体中文**

这里提供完整模型在 GSM8K 上的 native 与 unified 训练对照，比较 reward、耗时和吞吐。验证算子或并行改动后逐 token 的 log-prob 是否一致，请使用[两步数值验收](../consistency/README.md)。

<a id="deepseek-v4-1-parallel"></a>

## DeepSeek V4.1 单机同步训推测试

从仓库根目录执行。训练和推理轮流使用同一组设备。启动参数依次为 **训练 DP、训练 TP、推理 DP、推理 TP**。训练 DP × TP × CP = 推理 DP × TP = 可见设备数。EP 复用训练设备。

### 40 层 Flash 缩放模型与单机 16 卡验证

以 [DeepSeek-V4.1-Flash 官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json) 为输入，调用 HyperParallel 的裁剪接口。只构建文本主干，使用固定种子随机初始化，关闭视觉与 MTP，移除原始量化标记。保留全部 40 层、三段压缩比例、KV 和索引共享位置、第 20 层候选池（2048 块）、Top6 路由与官方词表。Engram 每个哈希桶基数独立设为 65536，可通过 `--bucket-base` 调整。专家激活比例和哈希冲突率随裁剪变化，不能用该模型评估预训练模型的回答质量。

| 方案 | 隐藏维度 | MoE 中间维度 | 注意力头 / 索引头 | 路由专家 | 参数量 | 满足维度整除的 TP |
|---|---:|---:|---:|---:|---:|---|
| D4 | 1280 | 576 | 16 / 8 | 96 | 94.93 亿 | 1、2、4、8 |
| D8 | 640 | 288 | 8 / 4 | 48 | 14.55 亿 | 1、2、4 |

仓库已包含[官方配置、tokenizer、模板和许可证](assets/DeepSeek-V4.1-Flash/)。拉取代码后即可离线构建，无需下载权重或传输压缩包。可用 `--source` 指定其他本地原始元数据目录。请从仓库根目录使用配套 HyperParallel，在内存充足的机器上用单个 Python 进程构建。先用 D8 走通流程，切换 D4 时设置 `DIVISOR=4` 并重新执行从设置 `PAIR` 开始的步骤。

```bash
export DIVISOR=8 HF_HUB_OFFLINE=1
export PAIR="/home/rl/models/DeepSeek/DeepSeek-V41-40L-D$DIVISOR"
python -m examples.gsm8k.scripts.prepare_deepseek_v41_model --divisor "$DIVISOR"
python -m examples.gsm8k.scripts.prepare_deepseek_v41_model --divisor "$DIVISOR" --output "$PAIR"
```

省略 `--output` 只生成临时 Engram 资源并统计 meta 参数量。正式构建拒绝覆盖现有目录，输出 `hf/`、`vllm/` 和含输入摘要的 `manifest.json`。每个分片按训练权重名称映射后回读核验，冻结的 Engram 表按 BF16 比较。D4 单份 BF16 参数约 19 GB，两份权重约 38 GB，构建还需要临时空间及主机内存。训练引擎加载、推理加载和显存峰值均需在目标 A3 上另行验证。

下面假设同一容器可见 16 个逻辑设备。保持推理 DP16、TP1，逐条运行，先确认预检，再运行两步训练。若冷启动耗时或内存不足，先检查日志和资源。训练 TP 大于 1 时当前实现要求开启 EP，下面的 TP 对照两侧固定 EP16。各组使用相同的全局 16 条提示。只读模型目录可复用，日志目录需要可写。

```bash
export HF_MODEL="$PAIR/hf" VLLM_MODEL="$PAIR/vllm" TRAIN_DATA=/home/rl/datasets/gsm8k-6400-500/train.parquet LOG_DIR="/home/rl/results/dsv41_d$DIVISOR" RUN=examples/gsm8k/scripts/run_deepseek_v41_parallel.sh GLOBAL_PROMPTS=16 STEPS=2 ASCEND_RT_VISIBLE_DEVICES="$(seq -s, 0 15)"
PREFLIGHT_ONLY=1 MODE=reward_fixture CP=1 EP=1 bash "$RUN" 16 1 16 1
MODE=reward_fixture CP=1 EP=1 bash "$RUN" 16 1 16 1
MODE=reward_fixture CP=1 EP=16 bash "$RUN" 16 1 16 1
MODE=reward_fixture CP=1 EP=16 bash "$RUN" 4 4 16 1
MODE=reward_fixture CP=2 EP=16 bash "$RUN" 2 4 16 1
MODE=cp_consistency CP_SEQUENCE_LENGTH=385 CP=1 EP=1 bash "$RUN" 16 1 16 1
MODE=cp_consistency CP_SEQUENCE_LENGTH=4097 CP=1 EP=1 bash "$RUN" 16 1 16 1
```

`reward_fixture` 验证训推流程，采样结果会变化。固定输入数值检查仅覆盖 TP1、EP1 下的 CP1/2/4。它跳过推理引擎，`CP_SEQUENCE_LENGTH` 控制合成输入总长度，默认 385，最后至多 256 个位置用于回答。4097 用来检查跨分片长前缀和非整除边界。D4 一轮检查仅 CP1 的三组 FP32 快照就可能接近 114 GB，运行前检查日志盘空间。按每次运行的 `summary.json` 和各组 `parameters/comparison.json` 判读结果。

### 4L4E 八卡训练 CP

沿用下方 A3 环境要求。设置容器内的模型、数据和输出路径。源码与模型可以只读挂载，日志目录需要可写并支持符号链接。
使用同一个启动器，`CP` 默认为 1。以下命令固定推理 DP8、TP1 和全局 8 条提示，每次只运行一组。

```bash
export HF_MODEL=/models/DeepSeek-V41-tiny-4L-4E-hf VLLM_MODEL=/models/DeepSeek-V41-tiny-4L-4E-vllm TRAIN_DATA=/data/gsm8k/train.parquet LOG_DIR=/output/deepseek_v41/cp
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 GLOBAL_PROMPTS=8 STEPS=2 DEEPSEEK_V41_RUNTIME=compat
RUN=examples/gsm8k/scripts/run_deepseek_v41_parallel.sh
CP=2 PREFLIGHT_ONLY=1 bash "$RUN" 4 1 8 1
CP=1 bash "$RUN" 8 1 8 1
CP=2 bash "$RUN" 4 1 8 1
CP=4 bash "$RUN" 2 1 8 1
```

启动器按训练 DP 计算本地提示数和响应批量，保持 `micro_batch_size=1`。预检只检查配置和资源。
两步训练可检查启动和反向传播流程。验证数值一致性还需固定输入、模型权重和训练目标，比较有效 token 的 LogProb 与梯度。

### 固定输入的 CP 一致性测试

设置上面的模型、数据、设备和日志路径后，从仓库根目录运行下面一行。保留原有预检依赖，运行时跳过 vLLM 采样。

```bash
MODE=cp_consistency CP=1 EP=1 GLOBAL_PROMPTS=8 bash examples/gsm8k/scripts/run_deepseek_v41_parallel.sh 8 1 8 1
```

参数从 DP8、TP1、CP1 开始。启动器依次创建 CP1、CP2、CP4 三个独立的训练进程组，每组从同一检查点执行一次 Actor 更新。
CP1 保存 8 组共 32 条合成序列，每组共享前 129 个 token，响应长度 250～256。固定奖励为 0、1、2、3。
参考 LogProb 来自 CP1 初始策略。为避免组内优势抵消使策略损失恒为零，旧策略目标使用参考 LogProb 减去 0.03 倍的优势。
CP2 和 CP4 直接重放上述数据。该测试用于定位训练侧数值偏差，不能证明真实采样或多步收敛一致。

在启动日志的 `consistency reports` 路径中查看 `summary.json`。每组目录的 `parameters/comparison.json` 给出逐参数结果。
请为 CP1 初始权重、裁剪前梯度、单步更新量和超差张量预留磁盘空间。初始参数必须逐字节相等。
默认诊断阈值为有效 token LogProb 平均绝对误差 ≤ 0.01、最大绝对误差 ≤ 0.2。Loss 使用 2% 相对或 1e-4 绝对容差。
梯度范数、梯度和更新量的全局 L2 允许约 2% 偏差。梯度还按参数检查相对 L2 和最大误差（2%、5%，绝对余量 1e-7）。
逐参数更新量偏差只用于定位。数值超差时仍会完成三组比较并返回非零状态。初始化、通信或执行失败会提前退出。

Indexer 的 KL 辅助损失独立注入梯度，HP 默认对本地查询取均值。训练 CP 适配将系数乘以本地查询长度与整条有效序列长度之比，并排除右侧填充查询，使各分片梯度之和与 CP1 使用相同分母。此修正只应用于启用了 Indexer KL 的训练微批次。

默认的 385 变长用例与 384 等长用例使用不同的有效输入，不能直接用两次结果的差值判断填充的影响。用下面的命令在每个 CP 配置内做配对对照。它只用训练引擎，不涉及训推一致性。

```bash
MODE=cp_consistency CP_SEQUENCE_LENGTH=384 CP_NO_PADDING=1 CP_COMPARE_PADDING=1 CP=1 EP=1 GLOBAL_PROMPTS=8 bash examples/gsm8k/scripts/run_deepseek_v41_parallel.sh 8 1 8 1
```

每组先运行 384 个有效 token，再在末尾追加 4 个被屏蔽的位置，仅多做一次无梯度前向。CP1 会移除填充，CP2/4 会保留尾部，分片边界也随之改变。只有原始输入参与单步更新。为限制逐层记录的开销，配对模式限 4 层以内、原长不超过 512 且为 4 的倍数。

各组 `padding.json` 的 `padding` 给出有效回答位置的 LogProb 误差。`row`、`query`、`target` 表示最大误差的样本、预测位置、目标位置，均从 0 开始。`padded_vs_unpadded` 对比同一组加填充前后，CP2/4 的 `vs_cp1` 对比未填充输入与 CP1。逐层检查 Engram 哈希编号、注意力输出、MoE 专家集合和 MLP 输出。若有效位置的哈希编号变化，优先检查跨分片上下文。专家集合变化还需排查分数接近时的排序差异。配对结果单独报告，不参与原有验收判定。

CP2/4 的 `summary.json` 中，`gradient_diagnostics.indexer.norm_ratio` 表示该模块梯度范数与 CP1 之比，配合 `cosine` 区分倍数偏移与方向差异。`sign_flips` 统计双侧非零、符号相反的元素，`flips_ref_ge_1e_5` 仅计参考梯度绝对值至少为 1e-5 的翻转。统计覆盖所有被比较的梯度，包含通过的张量。以上字段仅用于诊断，不改变验收标准。

### 固定 CP1 专家路由的训练侧对照

使用同一份权重、相同输入和相同精度阈值，依次运行 CP1、原生 CP2/4、回放 CP2/4。每组都从初始权重开始，独立更新一步。该诊断只运行 Actor，无需启动 vLLM 或配置 `train.router_replay.mode`。

```bash
MODE=cp_consistency CP_ROUTE_REPLAY=1 CP_COMPARE_PADDING=0 CP_NO_PADDING=1 CP_SEQUENCE_LENGTH=384 CP=1 EP=1 GLOBAL_PROMPTS=8 bash examples/gsm8k/scripts/run_deepseek_v41_parallel.sh 8 1 8 1
```

回放要求 TP1、EP1、微批大小 1 和可被 4 整除的等长输入。单独开启 `CP_ROUTE_REPLAY=1` 时，脚本默认使用 384 个有效 token。Padding 对照需另行运行。

CP1 记录每个输入位置的专家编号及顺序，保存到 `cp1/routes.pt`，并核对原生训练路由。回放先按 DP 分配样本，再按 CP 分配连续的输入位置。只固定专家编号，当前 Router 分数决定组合权重。HyperRL 的微批作用域覆盖概率计算、训练前向和反向重算。各组 `summary.json` 的 `routes` 记录检查结果，缺少调用或实际编号不符时会报错。

查看本次报告目录下的 `route_comparison.json` 或日志中的 `[CP route comparison]`。分别比较同一 CP 度下 `native` 和 `replay` 的 LogProb、梯度、更新量误差。`overridden_sets` 统计回放前向中实际替换的 token 与层的组合数，忽略专家顺序。前层已回放，因此该计数可能与独立原生运行不同。若回放显著降低偏差，说明专家选择变化放大了误差，仍需单独评估剩余偏差。任一组超差都会在五组报告写完后返回非零状态。原生组验收结果独立保留。

### 定点检查 Engram 门控和反向梯度

若已通过逐参数报告定位到某层的 Engram，可设置 `CP_ENGRAM_PROBE=层号,HC编号,全局样本行,输入位置`。四个编号都从 0 开始，输入位置不做 next-token 偏移。使用现有模型环境，在仓库根目录运行以下示例。

```bash
MODE=cp_consistency CP_ENGRAM_PROBE=3,3,19,229 CP_COMPARE_PADDING=0 CP_NO_PADDING=1 CP_SEQUENCE_LENGTH=384 GLOBAL_PROMPTS=8 CP=1 EP=1 bash examples/gsm8k/scripts/run_deepseek_v41_parallel.sh 8 1 8 1
```

脚本只跑 CP1 原生记录、CP2 回放、CP4 回放，沿用路由对照的输入约束及验收阈值。目标位置所在的局部序列应当能唯一识别该 DP 分片内的样本。诊断仅观察训练步骤，遇到重算时保留实际收到反向梯度的记录。若缺少记录或匹配多次，测试会报错。

日志中的 `[CP Engram probe]` 和本轮目录的 `engram_comparison.json` 汇总三组结果。即使最终精度断言失败，也可查看已写出的报告。每组的 `engram.pt` 保存所选位置的隐藏状态、投影输入、Key、门控中间值和梯度，以及同步后裁剪前的 WKV 参数梯度。

- 先核对 `token_id`、`hash`，再比较实际的 `dot`、`clamp`、`signed_root`、`gate`。当 `gate_grad` 非零时，`gate_slope` 为 `dot_grad / gate_grad`。对照 `key_grad_norm` 和 `hidden_max_abs` 判断小的前向差异是否伴随梯度放大。
- 将所选 HC 的 Key 输出梯度除以 DP×CP，按 HP 梯度平均口径与实际 WKV 输入做外积。用该位置相对 CP1 的外积差估计其影响。对每个范围（`hc`、`key`、`wkv`、`all_gradients`），`removed_energy_fraction` 等于从梯度差中减去该项前后的平方范数降幅。负值表示存在抵消，总差为零时返回 null。该估计受低精度乘加和归约舍入影响。
- `all_gradients.residual_relative_l2` 使用原 CP1 全局梯度范数作分母。它描述梯度差的算术分解，不能预测删除该 token 后重新训练的效果或 AdamW 更新偏差。

### 一次定位第 0 层 Attention 的前向差异

在已设置模型、数据和设备环境变量的训练容器内，从仓库根目录运行以下命令。

```bash
MODE=cp_attention CP_SEQUENCE_LENGTH=384 GLOBAL_PROMPTS=8 CP=1 EP=1 bash examples/gsm8k/scripts/run_deepseek_v41_parallel.sh 8 1 8 1
```

脚本自动读取第 0 层的压缩比，支持纯滑窗以及压缩比为 1 或 2 的 CSA2。固定无 Padding 输入，序列长度需在 257 到 512 之间且能被 4 整除。脚本依次运行 CP1、CP2、CP4。每组校验初始权重，执行一次普通前向和两次带探针的前向。它不运行 rollout、反向传播或优化器更新。

直接查看日志中的 `[CP attention]` 和本轮目录的 `attention_comparison.json`。各组的 `diagnosis` 优先报告重复性或探针干扰，再报告 KV 传输异常，最后列出相对 CP1 最早有差异的观测点。若 CP1 自身不稳定，其他组的比较也应暂停解读。

- `transport` 按全局位置逐项核对各分片收到的 KV 和同组发送前的 KV。相邻分片重复接收的滑窗位置会分别检查。
- 压缩层的 `compressed_transport` 单独核对发送前与接收后的压缩 KV，兼容完整汇聚和前缀传输。`topk` 比较每个查询选择的全局压缩键索引，忽略末尾补齐的空槽。
- `stages` 记录输入、位置编码、投影、RoPE、注意力与输出投影的变动数、最大绝对差及全局坐标。坐标采用从零开始的样本行号和序列位置。压缩层的 `compressed_latent`、`compressed_rope`、`compressed_received` 和 `compressed_transport` 使用全局压缩键编号。
- `sparse_changes_with_matched_q_kv` 统计 Q、滑窗内 KV、Top-K 索引及所选压缩 KV 均相同、注意力输出却不同的查询。该指标本身不能区分掩码、算子实现和舍入差异。
- `fp32_samples` 使用 HyperParallel 的 CPU FP32 参考实现，对每个分片的首尾位置和注意力输出差异最大的位置做抽样对照。比较各组与各自参考值的偏差，以及两组参考值之间的偏差。

临时张量随启动脚本退出清理。重复性或 KV 传输检查失败时，脚本写出汇总后返回非零状态。普通浮点差异仅作定位，训练精度仍需使用 `cp_consistency` 验收。

### 离线分析 AdamW 单步更新误差

完成上述 Engram 诊断后，在仓库根目录运行以下命令。只需 CPU、PyTorch 和 PyYAML，无需加载模型或重新训练。

```bash
python examples/gsm8k/scripts/analyze_deepseek_v41_adamw.py "${LOG_DIR:-output/deepseek_v41}"
```

脚本打印选中的最近一次完整诊断目录，也可直接传入本轮的目录。默认使用启动脚本的 tiny 配方，若使用了其他配方，请通过 `--config` 指定原 YAML。加 `--details` 可查看逐参数校验结果。所有比例用小数表示。

- `measured` 使用全模型实测更新量。误差占比的分母是所有参数更新差的平方和。`relative_l2_excluding_engram_error` 只从分子扣除 Engram 误差，分母仍为 CP1 整体更新范数。
- `simulation` 只分析保留了梯度的参数。脚本用裁剪前梯度和原裁剪系数重算 FP32 AdamW 第一步。若 CP1 更新向量、回放组更新范数或更新差范数的相对偏差超过 0.5%，该参数列入 `rejected`。这一检查只用于离线估计，原 CP 验收标准不变。
- 先读 `measured_error_coverage` 了解已校验参数覆盖的实测误差占比。`estimated_fraction_of_total_error` 按 CP1 梯度绝对值是否小于 1e-5（`small`）及是否严格异号（`flip`）分组。未保存的梯度无法分组。回放组仅有实测范数，分组结果为估计值。
- `token` 只将所选 HC 的 Key 梯度外积替换为 CP1 对应项，保持其他梯度和裁剪系数不变。`removed_error_fraction` 为估算的全局更新误差平方和降幅，可为负。`residual_update_relative_l2` 为替换后的全局相对 L2 估计。该计算无法预测重新训练后的变化。

### 单独检查训推差异

`reward_fixture` 保留真实采样，使用固定奖励。训练更新前，Actor 在同一批采样结果上重算 LogProb，只比较有效回答 token。已有日志可直接在对应的 `LOG_DIR` 下查看，无需重新训练。

```bash
grep -H 'hyper_rl.utils.monitoring | step=' "$LOG_DIR"/reward_fixture_*.log | grep -oE '^.*\.log:.*step=[0-9]+ \||((training/(log_probs_valid_tokens|rollout_log_probs_diff_(mean|max|std)|rollout_actor_log_probs_pearson_corr)|weight_sync/streaming_(acked_buckets|bucket_count))=[^, ]+)'
```

先核对有效 token 数和权重同步确认桶数，再看平均绝对差、最大绝对差和相关系数，尤其关注首次权重更新后的下一步。各 CP 配置独立采样，跨运行的均值仅供观察趋势。固定输入的 CP 验收阈值不适用于判定训推一致性。

### 本地单元测试

在已安装项目测试依赖的环境中运行以下命令，无需 NPU、模型或数据集。覆盖并行配置、序列对齐、权重重载和指标聚合。

```bash
python -m pytest -q tests/ut/trainer/test_deepseek_v41_parallel.py \
  tests/ut/rollout/test_rollout_topology.py tests/ut/utils/test_monitoring_metrics.py
```

### A3 回归测试

实测环境为 Python 3.12、CANN 9.2.1、vLLM 和 vLLM-Ascend 0.30.0，需安装[项目锁定的 Hyper-Parallel wheel](../../pyproject.toml) 和训练依赖。
根据可用设备选择下面一组命令。若另有 Engram 资源文件，在 `unset` 之后设置 `export ENGRAM_ASSETS=/path/to/engram_assets.json`。请将路径替换为容器内的绝对路径。HF 和 vLLM 目录须包含同一策略的对应权重、配置和 tokenizer。
模型与数据可只读挂载。每次测试使用独立、可写且支持符号链接的日志目录。

每组依次执行预检、原权重重载、3 步人工奖励训练和 3 步真实 GSM8K 奖励训练。任一命令失败，后续命令不会执行。
预检只准备文件并检查配置。重载和人工奖励使用不同的训推拓扑，真实奖励使用相同拓扑。

#### 4L4E，8 个设备，训练 EP 4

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

#### 8L8E，16 个设备，训练 EP 8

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

### 检查结果

在同一终端查看本次日志。三个阶段应分别出现 `completed reload`、`completed reward_fixture`、`completed train`。

```bash
grep -hE 'completed |reload=0->1|rollout_log_probs_diff_mean|Failed to load weights|Traceback|Non-finite' "$LOG_DIR"/*.log
```

- **重载**。策略版本从 0 切换到 1，参数保持不变。各 rank 的贪心 token 应一致，LogP 最大绝对差不超过 `RELOAD_ATOL`（默认 0.01）。两种模型实测均为 0。
- **人工奖励**。每个提示的 4 条回答按采样序号获得 0、1、2、3 分。每步应有 `reward/mean=1.5`、`train/advantage_min < 0 < train/advantage_max` 和有限且为正的 `train/gradient_norm`。此模式仅用于测试。
- **两种训练模式**。每步 `training/log_probs_valid_tokens` 应为正，`training/rollout_log_probs_diff_mean` 应为有限值，`weight_sync/streaming_acked_buckets` 应等于正数 `weight_sync/streaming_bucket_count`。检查是否出现 NaN、权重加载失败或异常回溯。
- **实测参考**。按有效 token 加权的三步训推 LogP MAE（人工奖励 / 真实奖励）为 4L4E 的 0.003667 / 0.003511 和 8L8E 的 0.004830 / 0.004710。采样会影响结果，这些值仅供对照。真实奖励均为零，本次仅验证流程，不证明收敛。

### 4L4E 八卡并行配置

下表使用 CP=1。八卡时先分别选择两端的 TP，再用 `DP = 8 / TP` 算出各自的 DP。下表每个单元格都给出了完整的四个参数。

| 训练 DP | 训练 TP | 默认训练 EP | 推理 DP8、TP1 | 推理 DP4、TP2 |
| ---: | ---: | ---: | :--- | :--- |
| 8 | 1 | 1 | `8 1 8 1` | `8 1 4 2` |
| 4 | 2 | 4 | `4 2 8 1` | `4 2 4 2` |
| 2 | 4 | 4 | `2 4 8 1` | `2 4 4 2` |
| 1 | 8 | 4 | `1 8 8 1` | `1 8 4 2` |

在设置好上面的 4L4E 环境变量后，任选一条运行。无需修改 [YAML 配置](configs/deepseek_v41_tiny_gsm8k_8npu.yaml)。

```bash
# 训推并行相同，均为 DP4、TP2
MODE=train STEPS=3 bash "$RUN" 4 2 4 2

# 训推并行不同，训练 DP2、TP4，推理 DP4、TP2
MODE=train STEPS=3 bash "$RUN" 2 4 4 2
```

- **推理 TP 限制**。当前模型只有 2 个 Engram 头，现有推理分片方式要求头数能被 TP 整除。因此 `2 4 4 2` 可用，反过来的 `4 2 2 4` 会在预检时失败。
- **专家并行 EP**。启动脚本按训练 TP 自动选择表中的 EP。EP 使用同一组设备，不再乘入总卡数。训练 TP 大于 1 时需要 EP 大于 1，且 EP 必须整除 4 个路由专家。
- **批量大小**。`GLOBAL_PROMPTS` 默认是 8，必须能被训练 DP 整除。例如训练 DP2 时，每组分到 4 条提示。比较不同拓扑时建议保持全局提示数不变。

### 更换模型规模和镜像

上表只适用于当前 4L4E 模型。更换模型时，把 `HF_MODEL` 和 `VLLM_MODEL` 指向同一策略的两份权重目录，
先执行 `PREFLIGHT_ONLY=1 bash "$RUN" 4 2 4 2`。检查日志里的层数、专家数、EP 和运行模式。
预检通过仅表示配置和文件准备成功。全量模型的显存需求、算子支持和训练精度仍需在目标硬件验证。

- 训练 TP 为 1 时默认 EP 为 1，否则取总卡数与路由专家数的最大公约数。可用 `EP` 和 `EDP_SHARD` 覆盖。
  当前训练方案要求 TP 大于 1 时 EP 也大于 1。词表大小能被 TP 整除时，启动器让 Hyper-Parallel 规划词嵌入和输出层的切分。
- 推理启用 Engram 时，哈希列数为 `engram_n_heads × (engram_max_ngram_size - 1)`。
  DP 组共享表时列数须能被推理 TP 整除。还要满足注意力头数和分组等约束。
- 训练配置中的 `v41_model_mode=validation_crop` 默认使用 `compat`，保留旧 A3 镜像的 HcPre、路由、加载和退出适配。
  只有镜像已修复 HcPre premix 时才可在兼容模式下使用 `DEEPSEEK_V41_HCPRE=native32`。
- `v41_model_mode=full` 或未声明该字段时默认使用 `native`，直接使用镜像内的 vLLM 和 vLLM-Ascend。
  已修复的镜像也可用 `DEEPSEEK_V41_RUNTIME=native` 对减层模型关闭兼容补丁。若旧减层模型缺少模式字段，需先核对导出配置，
  切换 `DEEPSEEK_V41_RUNTIME` 不会改变模型的 Engram 布局。

Engram 资源优先取 `ENGRAM_ASSETS`，其次取训练目录中的 `engram_assets.json`。缺省时由 Hyper-Parallel
从推理目录的嵌套 `text_config` 重建，减层模型沿用导出的桶大小和对齐参数，全量模型使用 `released=True`。
脚本在 `LOG_DIR/runtime` 生成临时配置并链接权重，仅 `compat` 会复制并修改 4 个镜像 Python 文件。
正常退出后只保留日志和编译缓存。同一日志目录一次只运行一个任务。

## 50 步训练配方

| 模型 | Native | Unified | 运行入口 |
| --- | --- | --- | --- |
| Qwen3-4B · 8 NPU | [配置](configs/qwen3_4b_gsm8k_native_50step.yaml) | [配置](configs/qwen3_4b_gsm8k_unified_50step.yaml) | [宿主机 Docker 启动器](scripts/run_qwen3_4b_8npu.sh) · [运行命令](#启动八卡实验) |
| Qwen3-30B-A3B · 16 NPU | [配置](configs/qwen3_30b_a3b_gsm8k_native_16npu.yaml) | [配置](configs/qwen3_30b_a3b_gsm8k_unified_16npu.yaml) | [容器内启动器](scripts/run_qwen3_moe_16npu.sh) · [运行命令](#启动十六卡实验) |

两组实验共用[数据划分](#划分-gsm8k-数据集)和[文件校验](#校验训练集和验证集)流程。训练与验证结果见 [50 步结果](#50-步结果)。

## 其他训练配方

| 任务 | 配置 |
| --- | --- |
| Qwen3-4B，使用 Codex | [Codex GRPO](configs/qwen3_4b_gsm8k_codex_50step.yaml) |
| GSPO，使用内部 runner | [GSPO](configs/qwen3_4b_gsm8k_gspo.yaml) |
| PPO，使用 Critic 与内部 runner | [PPO](configs/qwen3_4b_gsm8k_ppo.yaml) |
| 模型奖励，使用内部 runner | [Reward Model](configs/qwen3_4b_gsm8k_model_reward.yaml) |
| DeepSeek Harness | [DeepSeek Harness](configs/deepseek_multi_turn.yaml) |
| Qwen3-30B-A3B，使用内部 runner | [MoE GRPO](configs/qwen3_30b_a3b_gsm8k_vllm.yaml) |
| Qwen3-30B-A3B，使用 Codex | [MoE Codex](configs/qwen3_30b_a3b_codex_multi_turn.yaml) |

按算法和 agent runner 选择配方，再通过 CLI 覆盖部署相关路径。
Codex 配方保留已有的 50-step 文件名；实际运行步数由 `--train.max_steps` 选择。
路由重放见 [MoE 指南](../../docs/moe_code_agent.zh.md)，
外部 runner 见 [Agentic RL 指南](../../docs/agentic_rl.zh.md)。

## 运行训练

从仓库根目录启动。每步使用 128 道题，每题采样 8 个回答，生成上限为 1,024 token。训练温度为 1，验证在固定的 500 题上贪心生成。

### 划分 GSM8K 数据集

输入目录需要包含 RL 格式的 `train.parquet` 和 `test.parquet`，两者均含 `prompt` 和 `extra_info` 列。从原始训练集和测试集分别抽样：

| 原始文件 | 抽样 | 用途 |
| --- | --- | --- |
| `train.parquet` | 从 7,473 题中抽 6,400 题 | 每步 128 题，50 步使用全部 6,400 题 |
| `test.parquet` | 从 1,319 题中抽 500 题 | 每次验证都使用这 500 题 |

[数据准备脚本](scripts/prepare_50step_data.py)对两个文件分别初始化 `random.Random(42)`，无放回抽样，按抽取顺序写出。训练配置设置了 `data.shuffle: false`。先在仓库根目录设置示例和切分目录：

~~~bash
example=examples/gsm8k
export GSM8K_DATA=/absolute/path/to/gsm8k-6400-500
~~~

已有切分文件时直接进入校验。首次准备数据时执行：

~~~bash
source_data=/absolute/path/to/full-rl-format-gsm8k
mkdir -p "$GSM8K_DATA"
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/$example/scripts:/scripts:ro" -v "$source_data:/source:ro" \
  -v "$GSM8K_DATA:/prepared" --entrypoint python \
  swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/hyper-rl:v0.23.0.post1-code-agent-arm64 \
  /scripts/prepare_50step_data.py /source /prepared
~~~

### 校验训练集和验证集

在宿主机执行以下命令。两个文件都显示 `OK` 即可按相同题目和顺序复现实验。

~~~bash
(cd "$GSM8K_DATA" && sha256sum -c - <<'SHA256'
c6042460fb5167bee9f972177c643ecb7f25c33333d77b852415d04cc0239670  train.parquet
29e894be64353f5d4b2caa445be5b9e33d4e1dfd5c73a0bd337db247013ee29a  test.parquet
SHA256
)
~~~

### 启动八卡实验

完整 Qwen3-4B 采用训练 FSDP8/TP1、rollout DP4 × TP2。两份配方均由 Actor 重算旧策略 log-prob，使用图执行、前缀缓存和 chunked prefill；unified 还启用 Level 3、PIK 和 V4 Attention。

在可用的八张 NPU 上依次执行。每组使用独立的新结果目录，每 5 步保存一次。按本次约 53 GiB/份的记录，每组为十份 checkpoint 预留约 540 GiB 及日志空间。启动脚本选择对应镜像并安装挂载仓库的 RL 运行时。unified 需要修补版 V4 wheel，可用仓库的[构建脚本](../../docker/build_v4_wheel.sh)生成。[镜像说明](../../docker/README.zh.md)

~~~bash
export GSM8K_MODEL=/absolute/path/to/Qwen3-4B
runs=/absolute/path/to/results
GSM8K_RESULTS="$runs/native" "$example/scripts/run_qwen3_4b_8npu.sh" native

export V4_WHEEL=/absolute/path/to/flash_attn_npu-0.5.0+hpbi1-cp312-cp312-linux_aarch64.whl
GSM8K_RESULTS="$runs/unified" "$example/scripts/run_qwen3_4b_8npu.sh" unified
~~~

离线运行时可设置 `EXTRA_WHEELS`，指向包含 `peft==0.21.2` 和 `accelerate==1.12.0` 两个 wheel 的目录。日志写入 `$GSM8K_RESULTS/train.log`，实际解析配置位于 `checkpoints/effective_config.json`。冒烟检查可在命令末尾加 `--train.max_steps=3`。

### 启动十六卡实验

在已安装 Hyper-RL、vLLM-Ascend 0.30 及所需算子的容器内，从仓库根目录依次运行。完整 Qwen3-30B-A3B 使用训练 FSDP8/TP2/EP8，rollout DP8/TP2/EP16。两份配方均启用 decode 全图，每个 engine 最大并发 128。启动器在 `GSM8K_RESULTS` 下为每次运行创建单独目录。

~~~bash
export GSM8K_MODEL=/models/Qwen3-30B-A3B
export GSM8K_DATA=/data/gsm8k-6400-500
export GSM8K_RESULTS=/results
runner=examples/gsm8k/scripts/run_qwen3_moe_16npu.sh
bash "$runner" native 50
bash "$runner" unified 50
~~~

短跑可将 `50` 改为 `2`。Native 默认关闭 R3；给 native 命令追加 `--train.router_replay.mode=R3` 即可验证路由回放。每次训练的 `train.log` 都记录 Actor 与 rollout 的采样 token 概率差，运行信息和设备采样分别写入 `run-info.txt` 和 `resources.log`。

## 50 步结果

### Qwen3-4B

两组均在八张 NPU 上完成了 50 步单轮 GRPO 训练，使用规则奖励，并在相同的 500 道题上贪心评估。Native 使用 vLLM 0.23，Unified 使用 vLLM 0.30。

| 指标 | Native | Unified |
| --- | ---: | ---: |
| 初始验证答对 | 179/500（35.8%） | 195/500（39.0%） |
| 第 50 步验证答对 | 472/500（94.4%） | 465/500（93.0%） |
| 第 41–50 步平均训练秒/步 | 89.08 | 116.61 |
| 第 41–50 步 rollout 输出 tokens/s | 12,219 | 11,184 |

训练步计时包含 rollout、训练和权重发布，评估与 checkpoint 另外计时。输出吞吐按区间总输出 token 数除以总生成时间计算。unified 第 5、25 步的独立复核分别覆盖 380,967、211,810 个响应 token，两次全词表 logits 最大绝对差均为 0。对同一份 unified step 50 权重独立冷启动复评三次，均为 465/500，均值 93.0%，样本标准差为 0，500 题的回答文本与逐题 reward 均一致。该复评衡量固定权重的评估重复性。两条训练曲线各来自一次独立训练。

![Qwen3-4B 在 GSM8K 上的训练和验证 reward](images/qwen3_4b_gsm8k_reward.png)

### Qwen3-30B-A3B

第 50 步，native 和 unified 均答对 468/500（93.6%）。两组每个训练步均有有效的概率对照，unified 在全部 50 步的采样 token 最大绝对 log-prob 差均为 0。50 步平均训练耗时分别为 248.25 秒/步和 371.61 秒/步。

![Qwen3-30B-A3B 在 GSM8K 上的 50 步训练 reward 和验证准确率](images/qwen3_30b_a3b_gsm8k_reward.png)

## 奖励与 Agent 交互

规则奖励由 `agent.py::compute_gsm8k_reward()` 实现。
它从生成文本中提取答案，并与数据集答案比较。
模型奖励配方改用其配置的奖励模型。

通过所选 YAML 配方配置多轮交互、聊天模板、
轮次上限及观察预算，也可使用 CLI 覆盖本次运行的这些设置。

rollout 配置见 [vLLM 指南](../../docs/vllm_rollout.zh.md)。
