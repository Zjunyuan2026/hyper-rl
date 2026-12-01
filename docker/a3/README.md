# A3 镜像构建

在 ARM64 Linux 构建机器上，克隆本仓库后执行：

```bash
cd docker/a3
bash build.sh
```

需要 Docker（支持 BuildKit）、bash、curl、sha256sum 和网络。脚本校验本目录文件及 wheel 的 SHA256，自动下载 A3 算子安装包，再构建镜像。构建不占用 NPU，但需要足够的 CPU、内存和磁盘：基础镜像约 25.3 GB，安装包约 2.5 GB，另需解包和编译空间。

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

Dockerfile 合并自历史 A3 适配流程，并增加 wheel 安装与校验。发布时完成静态检查及文件哈希检查，尚未在全新 ARM64 主机重新构建或在 A3 上验收，构建成功也不代表完整模型训练通过。
