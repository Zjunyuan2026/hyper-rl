# HyperRL Project Overview

HyperRL owns RL algorithms, trajectories, policy roles, rollout orchestration, weight publication and recovery.
HyperParallel is an independently installed dependency. Do not copy its core implementation into this repository.
Use native Torch APIs and preserve the RL training contracts in hyper-rl.md.
Changes requiring HyperParallel internals must be made and validated in its own repository.
The pinned dependency source is recorded in UPSTREAM.json and requirements.txt.
