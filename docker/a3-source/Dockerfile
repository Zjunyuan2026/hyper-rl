# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
# Self-contained online build: no local COPY, wheel or helper-script inputs.
# Uses the bundled BuildKit frontend to avoid a Docker Hub frontend pull.
ARG CANN_IMAGE=quay.io/ascend/cann:9.2.1-a3-ubuntu22.04-py3.12
FROM ${CANN_IMAGE}
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
USER root
ARG MAX_JOBS=8
ARG HP_A3_SOC_VERSION=ascend910_9382
ARG PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
ARG ASCEND_INDEX_URL=https://mirrors.huaweicloud.com/ascend/repos/pypi
ARG VLLM_COMMIT=ced6857afa0ea7b2e3f0846a62e1394e90f15607
ARG VLLM_ASCEND_COMMIT=c09d3e20b9c45c80b34ae3781440d90904a44023
ARG HYPER_PARALLEL_COMMIT=cb2dabb516bcbbb8a46a6abf62f29cd1f0b3f08d
ARG FLASH_ATTN_COMMIT=2e5320494cb474365bacaf42c94abf0c7de0affc
ARG FLASH_CATLASS_COMMIT=769cd40a8716b28650b6bebb08db4834eea4462f
ENV DEBIAN_FRONTEND=noninteractive \
    SOC_VERSION=${HP_A3_SOC_VERSION} \
    HP_A3_TARGET_SOC=${HP_A3_SOC_VERSION} \
    PYTHONUNBUFFERED=1 \
    TASK_QUEUE_ENABLE=1 \
    OMP_NUM_THREADS=1
WORKDIR /workspace

RUN <<'BASH'
set -eo pipefail
[[ $(uname -m) == aarch64 ]]
python3 -c 'import sys; assert sys.version_info[:2] == (3, 12)'
grep -qx 'package_name=Ascend-cann-A3-ops' /usr/local/Ascend/cann-9.2.1/aarch64-linux/ascend_ops_install.info
grep -qx 'version=9.2.1' /usr/local/Ascend/cann-9.2.1/aarch64-linux/ascend_ops_install.info
test -f /usr/local/Ascend/nnal/atb/set_env.sh
apt-get update
apt-get install -y --no-install-recommends ca-certificates git curl wget patch build-essential \
    cmake ninja-build protobuf-compiler libprotobuf-dev numactl libnuma-dev libibverbs-dev \
    libhiredis-dev clang-15 pkg-config libssl-dev libgomp1
update-alternatives --install /usr/bin/clang clang /usr/bin/clang-15 20
update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-15 20
rm -rf /var/lib/apt/lists/*
mkdir -p /opt/a3-source-build /vllm-workspace /opt/src
cat > /opt/a3-source-build/constraints.txt <<'EOF'
torch==2.10.0+cpu
torch-npu==2.10.0.post7
torchvision==0.25.0+cpu
torchaudio==2.10.0+cpu
triton-ascend==3.6.0.post2
transformers==5.14.1
numpy==1.26.4
opencv-python-headless==4.11.0.86
fastapi==0.136.0
starlette==1.0.1
setuptools>=77.0.3,<81
ray==2.48.0
pyarrow==24.0.0
accelerate==1.15.0
peft==0.21.2
EOF
BASH

# Fetch exact revisions, including the vLLM-Ascend CATLASS gitlink.
RUN <<'BASH'
set -euo pipefail
fetch_source() {
    git init "$3"
    git -C "$3" fetch --depth 1 "$1" "$2"
    git -C "$3" checkout --detach FETCH_HEAD
    test "$(git -C "$3" rev-parse HEAD)" = "$2"
}
fetch_source https://github.com/vllm-project/vllm.git "$VLLM_COMMIT" /vllm-workspace/vllm
fetch_source https://github.com/vllm-project/vllm-ascend.git "$VLLM_ASCEND_COMMIT" /vllm-workspace/vllm-ascend
git -C /vllm-workspace/vllm-ascend submodule update --init --depth 1 csrc/third_party/catlass
fetch_source https://github.com/mindspore-ai/hyper-parallel.git "$HYPER_PARALLEL_COMMIT" /opt/src/hyper-parallel
fetch_source https://github.com/MinghuasLab/flash-attention-npu.git "$FLASH_ATTN_COMMIT" /opt/src/flash-attention-npu
fetch_source https://gitcode.com/cann/catlass.git "$FLASH_CATLASS_COMMIT" /opt/src/flash-attention-npu/csrc/catlass
python3 - <<'PY'
from pathlib import Path
repairs = [
    ('/vllm-workspace/vllm/requirements/common.txt', 'opencv-python-headless >= 4.13.0', 'opencv-python-headless == 4.11.0.86'),
    ('/vllm-workspace/vllm-ascend/requirements.txt', 'fastapi<0.124.0', 'fastapi>=0.133.0,<0.137.0'),
    ('/vllm-workspace/vllm-ascend/pyproject.toml', 'fastapi<0.124.0', 'fastapi>=0.133.0,<0.137.0'),
    ('/opt/src/hyper-parallel/setup.py', "version='1.2.0.dev0'", "version='1.2.0.dev20261128+gcb2dabb5'"),
]
for filename, old, new in repairs:
    path = Path(filename)
    text = path.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f'Unexpected source at {filename}: {old}')
    path.write_text(text.replace(old, new))
PY
git -C /vllm-workspace/vllm diff > /opt/a3-source-build/vllm.patch
git -C /vllm-workspace/vllm-ascend diff > /opt/a3-source-build/vllm-ascend.patch
BASH

# Resolve dependencies before compilation; never fetch prebuilt project wheels.
RUN <<'BASH'
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PIP_CONSTRAINT=/opt/a3-source-build/constraints.txt
python3 -m pip install --index-url "$PIP_INDEX_URL" 'setuptools>=77.0.3,<81' wheel packaging ninja cmake pybind11 setuptools-scm setuptools-rust
python3 -m pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.10.0+cpu torchvision==0.25.0+cpu torchaudio==2.10.0+cpu
python3 -m pip install --index-url "$PIP_INDEX_URL" --extra-index-url "$ASCEND_INDEX_URL" \
    torch-npu==2.10.0.post7 triton-ascend==3.6.0.post2 \
    -r /vllm-workspace/vllm/requirements/common.txt \
    -r /vllm-workspace/vllm-ascend/requirements.txt \
    -r /opt/src/hyper-parallel/requirements.txt \
    'fastapi[standard]==0.136.0' starlette==1.0.1 numpy==1.26.4 \
    opencv-python-headless==4.11.0.86 ray==2.48.0 torchdata==0.11.0 \
    datasets pyarrow==24.0.0 matplotlib psutil colorlog plotly expecttest \
    accelerate==1.15.0 peft==0.21.2 concurrent-log-handler
VLLM_TARGET_DEVICE=empty SETUPTOOLS_SCM_PRETEND_VERSION=0.30.0 \
    python3 -m pip install --no-deps --no-build-isolation -e /vllm-workspace/vllm
python3 -m pip uninstall -y triton
# Both distributions can own triton/; restore Ascend files after removing CUDA Triton.
python3 -m pip install --no-deps --force-reinstall --index-url "$PIP_INDEX_URL" \
    --extra-index-url "$ASCEND_INDEX_URL" triton-ascend==3.6.0.post2
BASH

# Rebuild every Ascend custom kernel for A3, with batch-invariant build support.
RUN <<'BASH'
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export SOC_VERSION="$HP_A3_TARGET_SOC" BASH_ENV=/dev/null
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_BATCH_INVARIANT=1 COMPILE_CUSTOM_KERNELS=1
export MAX_JOBS SETUPTOOLS_SCM_PRETEND_VERSION=0.30.0
export LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH:-}
rm -rf /vllm-workspace/vllm-ascend/vllm_ascend.egg-info
python3 -m pip install --no-deps --no-build-isolation -v -e /vllm-workspace/vllm-ascend \
    2>&1 | tee /opt/a3-source-build/vllm-ascend-build.log
python3 - <<'PY'
import ast
from pathlib import Path
root = Path('/vllm-workspace/vllm-ascend/vllm_ascend')
values = {node.targets[0].id: ast.literal_eval(node.value)
          for node in ast.parse((root / '_build_info.py').read_text()).body
          if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
if values.get('__device_type__') != 'A3':
    raise RuntimeError(f'Unexpected target: {values}')
if not list(root.glob('vllm_ascend_C*.so')) or not (root / 'libvllm_ascend_kernels.so').is_file():
    raise RuntimeError('Missing compiled vLLM-Ascend libraries')
PY
python3 -m pip check
BASH

ENV PATH=/root/.cargo/bin:${PATH}
RUN <<'BASH'
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PROTOC_INCLUDE=/usr/include
cd /vllm-workspace/vllm
./build_rust.sh
# Match the upstream A3 Dockerfile's auxiliary components using A3 kernels.
python3 -m pip install --no-deps \
    https://mindie.obs.cn-north-4.myhuaweicloud.com/buildtools/docker_images_tools/Mooncake/v0.3.14.rc1/mooncake_transfer_engine-0.3.13-cp312-cp312-manylinux_2_35_aarch64.whl
mfcli kernel install --soc-version A3
python3 -m pip install --no-deps \
    https://mirrors.huaweicloud.com/ascend/repos/pypi/flash_linear_attention_npu_a3/flash_linear_attention_npu_a3-26.9.1-py3-none-manylinux_2_34_aarch64.whl
BASH

# Embed the canonical rowsum patch directly: no external patch file is required.
RUN <<'BASH'
set -euo pipefail
cat > /opt/a3-source-build/flash-attention-rowsum.patch <<'PATCH'
--- a/csrc/ascend910/flash_attn_npu_4/online_softmax.hpp
+++ b/csrc/ascend910/flash_attn_npu_4/online_softmax.hpp
@@ -748,30 +748,10 @@
     void CalcLocalRowSum(uint32_t sUbOffset, uint32_t rowNumCurLoopRound, uint32_t columnNum, uint32_t columnNumRound,
         uint32_t rowOffset)
     {
-        // *** ll = rowsum(ls32)
-        if (columnNum == 512) {
-            RowsumSPECTILE512(
-                lsUbTensor[sUbOffset],
-                llUbTensor[rowOffset],
-                tvUbTensor,
-                rowNumCurLoopRound,
-                columnNum,
-                columnNumRound);
-        } else if (columnNum == 256) {
-            RowsumSPECTILE256(
-                lsUbTensor[sUbOffset],
-                llUbTensor[rowOffset],
-                tvUbTensor,
-                rowNumCurLoopRound,
-                columnNum,
-                columnNumRound);
-        } else {
-            RowsumTAILTILE(
-                lsUbTensor[sUbOffset],
-                llUbTensor[rowOffset],
-                tvUbTensor,
-                rowNumCurLoopRound,
-                columnNum,
-                columnNumRound);
-        }
+        // Use the same 64-column reduction order for full and tail KV tiles.
+        // The specialized 256/512 trees associate partial sums differently,
+        // so a causal prefix can change when future masked keys are appended.
+        RowsumTAILTILE(
+            lsUbTensor[sUbOffset], llUbTensor[rowOffset], tvUbTensor,
+            rowNumCurLoopRound, columnNum, columnNumRound);
     }
PATCH
cd /opt/src/flash-attention-npu
git apply --check /opt/a3-source-build/flash-attention-rowsum.patch
git apply /opt/a3-source-build/flash-attention-rowsum.patch
BASH

RUN <<'BASH'
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 MAX_JOBS
export FLASH_ATTN_BUILD_NPU=910 FLASH_ATTN_BUILD_VERSION=v4
export FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_LOCAL_VERSION=hpbi1
export FLASH_ATTN_ENABLE_MSSANITIZER=FALSE
python3 -m pip install --no-deps --no-build-isolation -v /opt/src/flash-attention-npu \
    2>&1 | tee /opt/a3-source-build/flash-attention-build.log
cd /opt/src/hyper-parallel
export HYPER_PARALLEL_NATIVE_OUTPUT_ROOT=/opt/src/hyper-parallel/build/native/payload/hyper_parallel
bash hyper_parallel/data/indexed/build.sh
python3 -m pip install --no-deps --no-build-isolation .
python3 -m pip check
python3 -m pip freeze > /opt/a3-source-build/pip-freeze.txt
python3 - <<'PY'
import json
from importlib.metadata import version
from pathlib import Path
expected = {'hyper-parallel': '1.2.0.dev20261128+gcb2dabb5', 'flash-attn-npu': '0.5.0+hpbi1',
            'torch': '2.10.0+cpu', 'torch-npu': '2.10.0.post7', 'vllm-ascend': '0.30.0',
            'accelerate': '1.15.0', 'peft': '0.21.2'}
actual = {name: version(name) for name in expected}
if actual != expected:
    raise RuntimeError(f'Unexpected installed packages: {actual}')
Path('/opt/a3-source-build/versions.json').write_text(json.dumps(actual, indent=2))
print('A3_SOURCE_BUILD_METADATA_PASS; hardware execution not tested')
PY
BASH

RUN <<'BASH'
set -euo pipefail
cat > /usr/local/bin/a3-entrypoint <<'EOF'
#!/bin/bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/cann-9.2.1/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.2.1/opp/vendors/batch_invariant/op_api/lib:${LD_LIBRARY_PATH:-}
exec "$@"
EOF
chmod +x /usr/local/bin/a3-entrypoint
BASH
ENTRYPOINT ["/usr/local/bin/a3-entrypoint"]
CMD ["/bin/bash"]
