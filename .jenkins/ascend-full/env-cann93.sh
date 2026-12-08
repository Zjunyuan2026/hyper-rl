# Source from the checkout root in a fresh Jenkins job shell.
export HYPER_RL_CANN_ROOT=${HYPER_RL_CANN_ROOT:-"$HOME/.local/share/hyper-rl-cann-9.3.0.beta.2"}
if [[ $(basename "$(readlink -f "$HYPER_RL_CANN_ROOT/cann")") != cann-9.3.0-beta.2 ]]; then
    echo "The gate requires CANN 9.3.0.beta.2 in $HYPER_RL_CANN_ROOT" >&2
    return 1
fi
source .jenkins/ascend-full/env.sh
