# A3 镜像构建

本轻量分支不携带 wheel 和 Buildx 二进制。已有运行镜像的用户无需重新构建镜像。
需要从零构建时，先另行准备下表中的精确 wheel，放回 `wheels/` 和 `wheels/runtime/`，
并对照 `wheels/SHA256SUMS` 校验；缺少文件时不能直接构建。

在 ARM64 Linux 构建机器上，克隆本仓库后执行：

```bash
cd docker/a3
bash build.sh
```

需要 Docker（支持 BuildKit）、Docker Buildx 插件、bash、curl、sha256sum 和网络。先用 `docker buildx version` 确认插件可用；缺少时构建脚本会在下载前退出。脚本校验本目录文件及 wheel 的 SHA256，自动下载 A3 算子安装包，再构建镜像。构建不占用 NPU，但需要足够的 CPU、内存和磁盘：基础镜像约 25.3 GB，安装包约 2.5 GB，另需解包和编译空间。

## 基础镜像与 A3 适配

Dockerfile 默认使用以下完整仓库地址的 A2 基础镜像，本机没有时由 Docker 自动拉取：

```text
swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/hyper-rl:consistency-v0.30.0-cann9.2.1-arm64
```

在其基础上安装 CANN 9.2.1 A3 算子包，并使用原有源码及补丁重编译 vLLM-Ascend。默认目标为 `ascend910_9382`，Python 为 CPython 3.12。私有仓库若要求认证，需先执行 `docker login swr.cn-east-3.myhuaweicloud.com`；构建脚本不能提供访问权限。

可以提前导入对应基础镜像，再指定本地标签：

```bash
BASE_IMAGE=hyper-rl:consistency-v0.30.0-cann9.2.1-arm64 bash build.sh
```

A3 安装包也可提前放在本目录，文件名为 `Ascend-cann-A3-ops_9.2.1_linux-aarch64.run`。安装前执行官方 `--check`，这不等于额外的独立发布者 SHA256 校验。安装使用 `--quiet` 参数，需遵守厂商许可。离线编译还取决于基础镜像已有的构建依赖及缓存。

默认按标签获取基础镜像。如需固定镜像版本，应使用仓库的 manifest digest（RepoDigest）覆盖 `BASE_IMAGE`，不能用本地 image ID 代替。

## 已安装的 wheel

| 包 | 版本 |
| --- | --- |
| HyperParallel | `1.2.0.dev20261128+gcb2dabb5` |
| FlashAttention-NPU | `0.5.0+hpbi1` |
| Accelerate | `1.15.0` |
| PEFT | `0.21.2` |

wheel 实际安装到镜像，并保留原文件在 `/opt/hyper-rl-wheels/`。安装使用 `--no-index --no-deps`，检查版本及 `pip check`，不自动升级其他依赖。HyperParallel 与仓库 `.artifacts/manifest.json` 中固定的 wheel 相同。

生成镜像名为 `hyper-rl:consistency-v0.30.0-cann9.2.1-a3-with-wheels`。构建记录位于 `/opt/a3-vllm-build/`。降低编译并发可执行：

```bash
MAX_JOBS=4 bash build.sh
```

## 运行与验证范围

镜像包含运行依赖，不包含模型、数据、项目源码和宿主机驱动。运行时需要兼容的 A3 驱动、设备映射以及源码、模型和数据挂载；HyperRL 继续从源码运行。该目录不修改训练启动器行为。

Dockerfile 合并自历史 A3 适配流程，并增加 wheel 安装与校验。2026-12-01 已在 ARM64 A2 服务器实际构建成功（Docker 27.2.0、Buildx 0.19.3、MAX_JOBS=32），最终退出码为 0。验证镜像 ID 为 `sha256:7322b75c2bf2b790377995266c0080abba9261cbc378aea483502d9a3014e106`。

构建及最终镜像检查确认：CANN A3 ops 9.2.1、vLLM-Ascend 构建标记 A3、四个 wheel 的版本及 SHA256 均通过，`pip check` 无冲突。实际构建修复了缺少 Buildx 时未提前报错、额外 Docker Hub 前端拉取依赖，以及基础镜像源码树旧 `egg-info` 导致 FastAPI 约束回退的问题。重编译前保留旧元数据记录并清理生成物，不降级 FastAPI、不绕过依赖检查。

本次构建未挂载 NPU，不能作为 A3 内核运行或训推一致性验收。完整模型两步测试及数值一致性检查仍需在 A3 上完成。
