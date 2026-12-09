# 单文件 A3 运行环境

本目录的 Dockerfile 不需要任何本地 wheel、安装包、补丁文件或辅助脚本。只保存 Dockerfile 即可发起联网构建：

```bash
DOCKER_BUILDKIT=1 docker build --platform linux/arm64 --build-arg MAX_JOBS=8 -t hyper-rl:a3-source-runtime -f Dockerfile .
```

在本仓库根目录也可以执行：

```bash
DOCKER_BUILDKIT=1 docker build --platform linux/arm64 --build-arg MAX_JOBS=8 -t hyper-rl:a3-source-runtime -f docker/a3-source/Dockerfile docker/a3-source
```

需要 ARM64 Linux、支持 BuildKit 的 Docker 和 Buildx 插件，以及访问 Quay、GitHub、GitCode、PyTorch 和华为软件仓库的网络。构建会下载和编译依赖，耗时及磁盘占用明显高于使用预编译项目 wheel。

## 构建内容

- 官方 A3 底座 `quay.io/ascend/cann:9.2.1-a3-ubuntu22.04-py3.12`，提供 Ubuntu、Python、CANN A3 算子及 ATB。
- 固定版本的 Torch CPU、Torch-NPU、Triton-Ascend 及 GRPO 运行依赖。
- 固定提交的 vLLM 和 vLLM-Ascend，编译 A3 算子及 batch-invariant 扩展。
- 固定提交的 HyperParallel，从源码构建原生 indexed 扩展并安装。
- 固定提交的 FlashAttention-NPU 和 CATLASS，应用 Dockerfile 内嵌的 canonical rowsum 补丁并编译 V4。
- Accelerate、PEFT 等依赖；安装后的版本、源码补丁和编译日志保存在 `/opt/a3-source-build/`。

“不需要 wheel 文件”指不需要用户提供 wheel 构建上下文。pip 仍可能下载第三方发行 wheel，或在源码安装过程中临时生成 wheel。这不等于从源代码编译所有第三方组件。

不依赖原来的 A2 consistency 镜像，但仍依赖官方 A3 CANN 基础镜像，不是从空白 Ubuntu 重建 CANN。Codex CLI、DeepSeek 工具和原始镜像里的其他非训练工具不属于本运行环境。模型、数据、RL 源码、宿主机驱动及设备映射在运行时另行提供。

## 验证边界

该文件依据原镜像历史、固定版本上游 A3 Dockerfile 和已验证 A3 适配流程整理。已检查 Dockerfile 中的 shell/Python 语法和本地文件依赖；远程 Docker Buildx 原生解析检查通过（无警告），官方 A3 底座元数据可访问。**尚未完成这个独立源码路径的端到端镜像构建，也未进行 A3 模型测试。**

`docker/a3/` 是已在 ARM64 服务器构建通过的原有方案；它使用 A2 consistency 底座和附带 wheel，不能把它的验证结果等同于本文件通过。

本文件固定核心源码提交和关键依赖，但未锁定所有传递依赖或官方 CANN 镜像摘要，因此不承诺逐字节重建原镜像。构建末尾保留 `pip check`、A3 构建标记和关键包版本检查，遇到不匹配会失败，而不会静默跳过。
