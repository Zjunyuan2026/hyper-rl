#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ $(uname -m) != aarch64 ]]; then
    echo 'Run this build on an ARM64 Linux host.' >&2
    exit 1
fi
command -v docker >/dev/null
if ! docker buildx version >/dev/null 2>&1; then
    echo 'Docker Buildx is required. Install the Docker buildx plugin before building.' >&2
    exit 1
fi
sha256sum -c BUNDLE_SHA256SUMS
installer=Ascend-cann-A3-ops_9.2.1_linux-aarch64.run
url='https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.1/Ascend-cann-A3-ops_9.2.1_linux-aarch64.run'
if [[ ! -s "$installer" ]]; then
    curl --fail --location --retry 3 --continue-at - \
        --referer https://www.hiascend.com/ "$url" -o "$installer.part"
    bash "$installer.part" --check
    mv -- "$installer.part" "$installer"
fi
bash "$installer" --check
args=()
if [[ -n ${BASE_IMAGE:-} ]]; then args+=(--build-arg "BASE_IMAGE=$BASE_IMAGE"); fi
DOCKER_BUILDKIT=1 docker build "${args[@]}" \
    --build-arg "HP_A3_SOC_VERSION=${HP_A3_SOC_VERSION:-ascend910_9382}" \
    --build-arg "MAX_JOBS=${MAX_JOBS:-8}" \
    -t "${IMAGE_TAG:-hyper-rl:consistency-v0.30.0-cann9.2.1-a3-with-wheels}" .
