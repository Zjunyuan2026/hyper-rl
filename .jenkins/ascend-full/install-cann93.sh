#!/usr/bin/env bash
# Install the gate toolkit into its own prefix, separate from existing CANN stacks.
set -eo pipefail
prefix=${1:-"$HOME/.local/share/hyper-rl-cann-9.3.0.beta.2"}
cache=${XDG_CACHE_HOME:-"$HOME/.cache"}/hyper-rl-cann/9.3.0.beta.2
if [[ -e "$prefix/cann" ]]; then
    echo "CANN already exists under $prefix; select the installed prefix or use a fresh directory." >&2
    exit 1
fi
mkdir -p "$prefix" "$cache"
prefix=$(cd "$prefix" && pwd)
cd "$cache"
for component in toolkit 910b-ops nnal; do
    name="ascend-cann-$component-9.3.0.beta.2-0"
    run="Ascend/Ascend-cann-${component}_9.3.0.beta.2_linux-aarch64.run"
    case "$component" in
        toolkit) digest=6bdf4c13aa7ed6c569470c5321bb7d7af2c7c5ec5a6a46e3c7830c828640c577 ;;
        910b-ops) digest=6e9a7a261c96291075d7c59d00efc250c6368ccf129068a30fcc886da724246c ;;
        nnal) digest=c4ca1218cf0b2146b8d3216ccc6177221dbb53a09b9b6f4be7b7f46f486e8a1a ;;
    esac
    if ! echo "$digest  $name.conda" | sha256sum --status --check; then
        curl -fL --retry 3 -o "$name.part" "https://repo.huaweicloud.com/ascend/repos/conda/linux-aarch64/$name.conda"
        echo "$digest  $name.part" | sha256sum --check
        mv -- "$name.part" "$name.conda"
    fi
    unzip -p "$name.conda" "pkg-$name.tar.zst" | tar --zstd -xf - "$run"
    bash "$run" --check
    if [[ $component == nnal ]]; then
        source "$prefix/cann/set_env.sh"
    fi
    bash "$run" --quiet --install --install-path="$prefix"
done
printf 'export HYPER_RL_CANN_ROOT=%q\n' "$prefix"
