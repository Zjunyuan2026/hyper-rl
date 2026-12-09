# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Personal A3 validation launcher. Run with python -S /home/rl/validate.py mine 2.

No network access, package downloads, Kubernetes mutations, or changes to either
source checkout. First use prepares the current container's operators. Training
imports the selected source directly. Every run has separate output directories.
"""
import argparse
import ast
import datetime
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import runpy


REVISION = "a3-validation-v1"
ROOT = Path("/home/rl")
BASE = ROOT / "results/validation"
EXPERIMENT = ROOT / "experiments/dsv41_tiny"
STAGE = ROOT / "tmp/hcpre-fixed.dCezw3/vendors/custom_transformer/op_impl/ai_core/tbe"
ITEMS = (
    "kernel/ascend910_93/hc_pre",
    "kernel/config/ascend910_93/hc_pre.json",
    "custom_transformer_impl/ascendc/hc_pre",
    "custom_transformer_impl/dynamic/hc_pre.py",
)


def digest(path):
    """Return a file digest without importing the ML environment."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def patch_client(text):
    """Signal the owned API leader first; keep group cleanup as a fallback."""
    old = "            os.killpg(process_group_id, signal.SIGTERM)"
    new = (
        "            if parent_running:\n"
        "                os.kill(process_group_id, signal.SIGTERM)\n"
        "            else:\n"
        "                os.killpg(process_group_id, signal.SIGTERM)"
    )
    if new in text:
        return text
    if text.count(old) != 1 or "parent_running = self._process.poll() is None" not in text:
        raise RuntimeError("Unrecognized Hyper-RL close() implementation; no patch applied")
    result = text.replace(old, new, 1)
    # inspect.getsource(bound_class_method) retains its class indentation.
    ast.parse(textwrap.dedent(result))
    return result


def patch_async_shutdown(text):
    """Cancel the waiting output task before stopping its engine producer.

    Match the installed implementation structurally. No exception filtering or
    logger suppression is installed; unexpected engine death remains visible.
    """
    tree = ast.parse(text)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AsyncLLM")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "shutdown")
    engine = handler = cancel = None
    for node in method.body:
        code = ast.get_source_segment(text, node)
        if isinstance(node, ast.If) and "engine_core.shutdown(" in code:
            engine = node
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "handler" for t in node.targets):
            handler = node
        if isinstance(node, ast.If) and "cancel_task_threadsafe(handler)" in code:
            cancel = node
    if engine is None or handler is None or cancel is None:
        raise RuntimeError("Unrecognized vLLM AsyncLLM.shutdown(); no patch applied")
    if handler.lineno < cancel.lineno < engine.lineno:
        return text
    lines = text.splitlines(keepends=True)
    between = lines[engine.end_lineno:handler.lineno - 1]
    if engine.lineno >= handler.lineno or any(line.strip() for line in between):
        raise RuntimeError("Unexpected shutdown statements; no patch applied")
    if any(line.strip() for line in lines[handler.end_lineno:cancel.lineno - 1]):
        raise RuntimeError("Unexpected handler cancellation statements; no patch applied")
    replacement = (
        lines[handler.lineno - 1:cancel.end_lineno]
        + ["\n"] + lines[engine.lineno - 1:engine.end_lineno]
    )
    result = "".join(lines[:engine.lineno - 1] + replacement + lines[cancel.end_lineno:])
    ast.parse(result)
    return result


def backup_write(path, text, backup):
    """Back up the original once before an atomic replacement."""
    if path.read_text() == text:
        return
    saved = backup / path.name
    if not saved.exists():
        shutil.copy2(path, saved)
    temp = path.with_name(path.name + ".validation-tmp")
    temp.write_text(text)
    shutil.copymode(path, temp)
    temp.replace(path)


def runtime_environment(source):
    """Build the tested A3 environment for trainer and spawned workers."""
    raw = subprocess.check_output([
        "bash", "-c", "source /usr/local/Ascend/cann/set_env.sh >/dev/null && env -0",
    ])
    env = dict(os.fsdecode(item).split("=", 1) for item in raw.split(b"\0") if item)
    for key in (
        "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
        "ENABLE_DEEPSEEK_V4_BRIDGE", "PYTORCH_NPU_ALLOC_CONF",
    ):
        env.pop(key, None)
    env.update({
        "PYTHONPATH": str(source) + ":" + str(EXPERIMENT),
        "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        "HCPRE_PAD_ROWS": "0", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_HOST_IP": "127.0.0.1", "GLOO_SOCKET_IFNAME": "lo",
        "VLLM_ASCEND_ENABLE_NZ": "0", "VLLM_BATCH_INVARIANT": "0",
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
        "HCCL_IF_BASE_PORT": "62600", "HCCL_NPU_SOCKET_PORT_RANGE": "62600-62799",
        "HCCL_DETERMINISTIC": "true", "TASK_QUEUE_ENABLE": "2", "OMP_NUM_THREADS": "4",
        "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1",
    })
    return env


def source_fingerprint(source):
    """Fingerprint selected source without copying or changing the checkout."""
    files = sorted((source / "hyper_rl").rglob("*.py"))
    if not files:
        raise RuntimeError("Missing source checkout: " + str(source))
    fingerprint = hashlib.sha256(REVISION.encode())
    for path in files:
        fingerprint.update(str(path.relative_to(source)).encode())
        fingerprint.update(path.read_bytes())
    patch_client((source / "hyper_rl/rollout/vllm.py").read_text())
    return fingerprint.hexdigest()


def initialize(source, fingerprint, env):
    """Perform full initialization only once per container and runtime revision."""
    stamp_key = hashlib.sha256((str(source) + fingerprint + REVISION).encode()).hexdigest()[:16]
    stamp = Path("/tmp") / ("hyper-rl-validation-" + stamp_key + ".json")
    if stamp.exists():
        print("Initialization cached for this container.", flush=True)
        return
    print("First initialization: dependencies, HcPre and shutdown patch...", flush=True)
    backup = Path(tempfile.mkdtemp(prefix="runtime-backup-", dir=BASE))
    # Disable sitecustomize for this discovery subprocess only.
    probe_env = env.copy()
    probe_env.pop("PYTHONPATH", None)
    probe = subprocess.check_output([
        sys.executable, "-c",
        "import importlib.util,json; from pathlib import Path; "
        "print(json.dumps({k:str(Path(importlib.util.find_spec(k).origin).parent) "
        "for k in ('vllm','vllm_ascend')}))",
    ], env=probe_env, text=True)
    paths = json.loads(probe.splitlines()[-1])
    vendor = Path(paths["vllm_ascend"]) / "_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe"
    engine = Path(paths["vllm"]) / "v1/engine/async_llm.py"
    if not str(vendor.resolve()).startswith("/vllm-workspace/") or not str(engine.resolve()).startswith("/vllm-workspace/"):
        raise RuntimeError("Runtime is outside the expected container layer; refusing modification")
    patched_engine = patch_async_shutdown(engine.read_text())
    fixed_source = STAGE / "custom_transformer_impl/ascendc/hc_pre/hc_pre_m_k_split_core.h"
    if "curRowFactor * tilingData->hcMult, curDFactor" not in fixed_source.read_text():
        raise RuntimeError("The staged HcPre tail-row fix is missing")
    for name in ITEMS:
        if not (STAGE / name).exists() or not (vendor / name).exists():
            raise RuntimeError("Missing HcPre item: " + name)
    with tarfile.open(backup / "hcpre-original.tar", "w") as archive:
        for name in ITEMS:
            archive.add(vendor / name, arcname=name)
    for name in ITEMS:
        src, dst = STAGE / name, vendor / name
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
            for item in src.rglob("*"):
                if item.is_file() and digest(item) != digest(dst / item.relative_to(src)):
                    raise RuntimeError("HcPre verification failed: " + str(item))
        else:
            shutil.copy2(src, dst)
            if digest(src) != digest(dst):
                raise RuntimeError("HcPre verification failed: " + name)
    backup_write(engine, patched_engine, backup)
    subprocess.run(["bash", "-c", 'source /usr/local/Ascend/cann/set_env.sh && bash "$1/docker/install_runtime.sh"',
                    "validation-init", str(source)], env=env, check=True)
    check = (
        "import torch,torch_npu,patch_topk_softplus_sqrt; "
        "patch_topk_softplus_sqrt.install(); "
        "assert torch.npu.is_available() and torch.npu.device_count() >= 8; "
        "print('Runtime ready: NPU, router and plugins')"
    )
    subprocess.run(["bash", "-c", 'source /usr/local/Ascend/cann/set_env.sh && exec "$@"',
                    "validation-check", sys.executable, "-c", check], env=env, check=True)
    stamp.write_text(json.dumps({"backup": str(backup), "source_sha256": fingerprint}))
    print("Initialization complete; backups: " + str(backup), flush=True)


CONFIG_CODE = """
import json,sys,yaml
from pathlib import Path
template,target,steps,mode=sys.argv[1:]
d=yaml.safe_load(Path(template).read_text())
r=Path(target)
b='/home/rl/models/DeepSeek/DeepSeek-V41-tiny-4L-4E'
d['model'].update(weights_path=b+'-hf',tokenizer_path=b+'-hf')
d['data'].update(train_path='/home/rl/datasets/gsm8k-6400-500/train.parquet',
                 test_path='/home/rl/datasets/gsm8k-6400-500/test.parquet')
d['rollout']['vllm'].update(model_path=b+'-vllm',port=19501)
d['train']['max_steps']=int(steps)
d['train']['checkpoint'].update(output_dir=str(r/'checkpoints'),save_steps=int(steps),load_path=None)
d['logging']['wandb']['directory']=str(r/'wandb')
(r/'train.yaml').write_text(yaml.safe_dump(d,sort_keys=False))
print('Configuration ready:',r/'train.yaml',flush=True)
"""


def train(mode, steps):
    """Initialize as needed, then stream a foreground-owned run into its log."""
    # Linux-only locking is deliberately loaded after argument parsing.
    import fcntl
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / "validation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("A validation is already running; use the log command") from exc
        for port in (62599, 19501):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))
        source = Path("/repo") if mode == "mine" else ROOT / "hyper-rl"
        template = (source / "examples/gsm8k/configs/deepseek_v41_tiny_grpo.yaml" if mode == "mine"
                    else EXPERIMENT / "rl_dsv41_tiny_abA.yaml")
        fingerprint = source_fingerprint(source)
        env = runtime_environment(source)
        initialize(source, fingerprint, env)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        run = Path(tempfile.mkdtemp(prefix=mode + "-" + stamp + "-", dir=BASE))
        (BASE / "latest.txt").write_text(str(run))
        (BASE / "latest-log.txt").write_text(str(run / "train.log"))
        subprocess.run([sys.executable, "-c", CONFIG_CODE, str(template), str(run), str(steps), mode],
                       env=env, check=True)
        (run / "launch.json").write_text(json.dumps({
            "source": str(source), "source_sha256": fingerprint, "steps": steps,
            "devices": "0,1,2,3,4,5,6,7", "revision": REVISION,
        }, indent=2))
        print("Log: " + str(run / "train.log"), flush=True)
        command = ["bash", "-c", 'source /usr/local/Ascend/cann/set_env.sh && exec "$@"',
                   "validation", sys.executable, "-u", "-m", "torch.distributed.run",
                   "--nnodes=1", "--nproc_per_node=8", "--master_addr=127.0.0.1", "--master_port=62599",
                   str(Path(__file__).resolve()), "_worker", str(source), str(run / "train.yaml")]
        with (run / "train.log").open("w") as log:
            process = subprocess.Popen(command, cwd=source, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                status = process.wait()
            except KeyboardInterrupt:
                os.kill(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=30)
                raise
            log.write("TRAIN_EXIT_CODE=" + str(status) + "\n")
        text = (run / "train.log").read_text(errors="replace")
        result = {
            "exit_code": status,
            "last_step_metric": "train/global_step=" + str(steps) + "," in text,
            "checkpoint_export_reported": "exported final HF checkpoint" in text,
            "usage_error": "_report_usage_worker" in text and "JSONDecodeError" in text,
            "engine_dead_error": "EngineDeadError" in text,
        }
        (run / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
        return status if status else (0 if all((result["last_step_metric"], result["checkpoint_export_reported"],
                                               not result["usage_error"], not result["engine_dead_error"])) else 2)


def main():
    """Run one personal test or inspect its last log without reinitialization."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("mine", "colleague", "log"))
    parser.add_argument("steps", type=int, nargs="?", default=2)
    parser.add_argument("--background", action="store_true", help="continue after closing PuTTY")
    args = parser.parse_args()
    if args.mode == "log":
        path = (BASE / "latest-log.txt").read_text().strip()
        return subprocess.call(["tail", "-n", "60", "-f", path])
    if args.steps < 1:
        parser.error("steps must be positive")
    if args.background:
        BASE.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", prefix="launcher-", suffix=".log", dir=BASE,
                                         delete=False) as output:
            launcher = Path(output.name)
            process = subprocess.Popen([
                sys.executable, "-S", str(Path(__file__).resolve()), args.mode, str(args.steps),
            ], stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        (BASE / "latest-launcher.txt").write_text(str(launcher))
        (BASE / "latest-log.txt").write_text(str(launcher))
        print("Background PID:", process.pid)
        print("Log: tail -n 60 -f " + str(launcher))
        return 0
    return train(args.mode, args.steps)


def worker():
    """Run selected source with the close-order fix scoped to this training process."""
    # The ML package is optional for log/help modes and is loaded only by ranks.
    import hyper_rl.rollout.vllm as runtime
    selected = Path(sys.argv[2]).resolve()
    loaded = Path(inspect.getfile(runtime)).resolve()
    if not loaded.is_relative_to(selected):
        raise RuntimeError("Wrong source imported: " + str(loaded))
    client_class = getattr(runtime, "VLLMHTTPClient", None) or getattr(runtime, "_VLLMHTTPClient")
    method = inspect.getsource(client_class.close)
    namespace = {}
    exec(compile(textwrap.dedent(patch_client(method)), "<validation-close-order>", "exec"),
         runtime.__dict__, namespace)
    client_class.close = namespace["close"]
    config = sys.argv[3]
    sys.argv = [str(selected / "scripts/train_rl.py"), config]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1 and sys.argv[1] == "_worker":
            worker()
        else:
            sys.exit(main())
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print("VALIDATION FAILED: " + str(error), file=sys.stderr, flush=True)
        sys.exit(1)
