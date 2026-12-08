# Source in bash before running the full gate. Scope all paths to this job.
_gate_cann=${HYPER_RL_CANN_ROOT:-"$HOME/.local/share/hyper-rl-cann"}
source "$_gate_cann/cann/set_env.sh" || return 1
source "$_gate_cann/nnal/atb/set_env.sh" || return 1
_gate_cxx=${HYPER_RL_CXX_LIB:-"$HOME/.local/share/hyper-rl-gate-cxx/lib"}
if [[ -d "$_gate_cxx" ]]; then
    export LD_LIBRARY_PATH="$_gate_cxx:${LD_LIBRARY_PATH:-}"
fi
unset _gate_cann _gate_cxx
