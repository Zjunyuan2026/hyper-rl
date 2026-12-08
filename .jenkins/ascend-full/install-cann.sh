#!/usr/bin/env bash
# Install the user-space stack on a Linux aarch64 worker with a 910B driver.
set -euo pipefail
prefix=${1:-"$HOME/.local/share/hyper-rl-cann"}
if [[ -e "$prefix/cann" ]]; then
    echo "An installation exists under $prefix; source its cann/set_env.sh or choose a fresh prefix." >&2
    exit 1
fi
cache=${XDG_CACHE_HOME:-"$HOME/.cache"}/hyper-rl-cann
mkdir -p "$cache" "$prefix"
cd "$cache"
for package in toolkit 910b-ops nnal; do
    file="Ascend-cann-${package}_9.2.1_linux-aarch64.run"
    case "$package" in
        toolkit) digest=1040480caaedb27c5b73e62901403fac3b23836c44409f0c246bc810a017dbe8 ;;
        910b-ops) digest=b2548ae4e096fdcb4d462c2cb1a9dee78442a6e66a4aff85f4e5ca4fdd621ecd ;;
        nnal) digest=211b2c934dac0206778b5489c148b61ebf85c9f2402a0dd5cf2610fa7778cde0 ;;
    esac
    if ! echo "$digest  $file" | sha256sum --status --check; then
        curl -fL --retry 3 -o "$file.part" "https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.1/$file"
        echo "$digest  $file.part" | sha256sum --check
        mv -- "$file.part" "$file"
    fi
    bash "$file" --check
    if [[ $package == nnal ]]; then
        set +u
        source "$prefix/cann/set_env.sh"
        set -u
    fi
    bash "$file" --quiet --install --install-path="$prefix"
done
printf 'source %q\n' "$prefix/cann/set_env.sh" "$prefix/nnal/atb/set_env.sh"
