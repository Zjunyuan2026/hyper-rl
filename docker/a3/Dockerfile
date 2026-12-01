# syntax=docker/dockerfile:1
# Consolidated from historical backup 97f73f8732d9d7e6a595bb8dfef9f717d83373e0.
ARG BASE_IMAGE=swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/hyper-rl:consistency-v0.30.0-cann9.2.1-arm64@sha256:f139fa4776cf71fa1ebf00c47fa1f4c313deec48267c2102a1a42d968634fb08

# Build with DOCKER_BUILDKIT=1. The context contains the official A3 installer.
# The installer is mounted during RUN and is not retained in the final image.
FROM scratch AS installer
COPY Ascend-cann-A3-ops_9.2.1_linux-aarch64.run /a3-ops.run

FROM ${BASE_IMAGE}
USER root
RUN python -c 'import platform, sys; assert platform.machine() == "aarch64"; assert sys.version_info[:2] == (3, 12)'
RUN --mount=type=bind,from=installer,source=/a3-ops.run,target=/tmp/a3-ops.run,readonly \
    /bin/bash -c 'set -euo pipefail; \
    sha256sum /tmp/a3-ops.run > /opt/a3-ops-installer.sha256; \
    bash /tmp/a3-ops.run --check; \
    bash /tmp/a3-ops.run --install --type=toolkit --install-path=/usr/local/Ascend \
        --install-for-all --force --quiet; \
    test "$(readlink -f /usr/local/Ascend/cann)" = /usr/local/Ascend/cann-9.2.1; \
    grep -qx "package_name=Ascend-cann-A3-ops" \
        /usr/local/Ascend/cann-9.2.1/aarch64-linux/ascend_ops_install.info; \
    grep -qx "version=9.2.1" \
        /usr/local/Ascend/cann-9.2.1/aarch64-linux/ascend_ops_install.info; \
    find /usr/local/Ascend/cann-9.2.1/opp/built-in/op_impl/ai_core/tbe/kernel/config/ascend910_93 \
        -type f -iname "*ones*" -print -quit | grep -q .; \
    cp /usr/local/Ascend/cann-9.2.1/aarch64-linux/ascend_ops_install.info /opt/a3-ops-install.info'

# The base image defines ENV SOC_VERSION, which shadows an ARG with that name.
ARG HP_A3_SOC_VERSION=ascend910_9382
ARG MAX_JOBS=8
ENV SOC_VERSION=${HP_A3_SOC_VERSION}
ENV HP_A3_TARGET_SOC=${HP_A3_SOC_VERSION}
COPY rebuild_vllm_ascend_a3.sh /opt/hyper-rl/rebuild_vllm_ascend_a3.sh
RUN MAX_JOBS=${MAX_JOBS} bash /opt/hyper-rl/rebuild_vllm_ascend_a3.sh

# Keep the exact offline wheels as well as installing them in the image.
COPY wheels/ /opt/hyper-rl-wheels/
COPY verify_wheels.py /opt/hyper-rl/verify_wheels.py
RUN cd /opt/hyper-rl-wheels && sha256sum -c SHA256SUMS \
    && python -m pip install --no-index --no-deps --force-reinstall \
       /opt/hyper-rl-wheels/hyper_parallel-*.whl \
       /opt/hyper-rl-wheels/flash_attn_npu-*.whl \
       /opt/hyper-rl-wheels/runtime/*.whl \
    && python /opt/hyper-rl/verify_wheels.py \
    && python -m pip check
