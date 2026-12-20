# Optional Ray launcher for DeepSeek V4.1

Ray starts one native launcher per host. Training uses torchrun and HCCL. All Ray imports stay in this directory.
Leave `USE_RAY` unset or set it to `0` for [native launches](../gsm8k/README.md#deepseek-v4-1-parallel).

Use dedicated Pods on a trusted, isolated network. Ray allows code execution by connected clients.
Check network isolation before using host networking. These commands assume Ray 2.48, the same absolute
checkout and data paths on each host, an independent `HCCL_IF_IP` per host and 16 allocated NPUs per host.
For a different device count set `NPUS_PER_NODE` on every host. Run from the repository root.

1. Set `HEAD_IP` to the first Pod's reachable IPv4 address on each host. Start the head first.
   Run the same command once on each remaining host. Skip this step for an existing dedicated cluster.

   ```bash
   bash examples/ray_launcher/start.sh "$HEAD_IP"
   ```

2. On the head, check that both hosts have joined and that 32 NPUs are available.

   ```bash
   ray status --address="$HEAD_IP:6379"
   ```

3. Export `HF_MODEL`, `VLLM_MODEL`, `TRAIN_DATA`, `LOG_DIR` and `WORKER_IP` on the head.
   Submit once on the head. The order of `RAY_NODES` determines node rank. Use `PREFLIGHT_ONLY=1` to
   check both model configurations without starting the training processes.

   ```bash
   USE_RAY=1 RAY_ADDRESS="$HEAD_IP:6379" RAY_NODES="$HEAD_IP,$WORKER_IP" MASTER_PORT=62599 CP=2 PCP=2 EP=2 EDP_SHARD=16 GLOBAL_PROMPTS=16 STEPS=2 MODE=reward_fixture HYPER_PARALLEL_HF_LOADER=legacy bash examples/gsm8k/scripts/run_deepseek_v41_parallel.sh 8 2 4 2
   ```

Use a fresh log directory for each run. The driver waits for every node and requests cancellation of the other
launchers if a node fails. Check for remaining processes before retrying after a failure.
The Ray cluster stays up between launches. Release the dedicated job when finished.
