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
"""Local SGLang v0.5.10 service and token-level HTTP protocol."""

import json
import logging
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Mapping, Optional
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from hyper_rl.rollout.base import GenerationSettings


logger = logging.getLogger(__name__)


def completion_record(row: Mapping[str, Any], settings: GenerationSettings, version: int) -> tuple:
    """Validate sampled IDs, their probabilities and the serving policy together."""
    meta = row["meta_info"]
    if str(meta["weight_version"]) != str(version):
        raise RuntimeError("SGLang served a different policy version")
    tokens = row["output_ids"]
    reason = meta["finish_reason"]["type"]
    if reason not in ("stop", "length") or not 0 < len(tokens) <= settings.max_new_tokens:
        raise ValueError(f"Invalid SGLang completion: {reason}, tokens={len(tokens)}")
    if any(type(token) is not int or token < 0 for token in tokens):
        raise ValueError("Invalid SGLang token IDs")
    probs = None
    if settings.collect_log_probs:
        entries = meta.get("output_token_logprobs")
        if (not isinstance(entries, list) or len(entries) != len(tokens)
                or any(not isinstance(entry, (list, tuple)) or len(entry) < 2
                       or type(entry[1]) is not int or entry[1] != token
                       or type(entry[0]) not in (int, float) for entry, token in zip(entries, tokens))):
            raise ValueError("Missing or misaligned SGLang token probabilities")
        probs = [float(entry[0]) for entry in entries]
        if not all(math.isfinite(prob) and prob <= 0 for prob in probs):
            raise ValueError("Invalid SGLang log probability")
    return tokens, probs, reason


class SGLangClient:
    """Own one isolated TP server for a single trainer request group."""

    def __init__(self, config: Mapping[str, Any], model_path: str, replica: int, devices: str):
        self.config = config
        self.replica = replica
        self.port = config["port"] + 100 * replica
        self.model_path = str(model_path)
        self.devices = devices
        self.hccl = config["server_hccl_if_base_port"] + 100 * replica
        self.process = None
        self.verified_version = None
        self.http = build_opener(ProxyHandler({}))

    def _request(self, route: str, data: Optional[dict] = None, timeout: Optional[float] = None) -> Any:
        if self.process is None or self.process.poll() is not None:
            code = self.process.returncode if self.process is not None else None
            raise RuntimeError(f"SGLang replica {self.replica} on {self.devices} exited before {route}, code={code}")
        request = Request(
            f"http://127.0.0.1:{self.port}/{route}",
            data=None if data is None else json.dumps(data).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with self.http.open(request, timeout=timeout or self.config["request_timeout"]) as response:
                body = response.read()
        except HTTPError as error:
            if route == "health" and error.code == 503:
                raise
            detail = error.read(1024).decode("utf-8", errors="replace")
            raise RuntimeError(
                f"SGLang replica {self.replica} {route} HTTP {error.code}: {detail}"
            ) from error
        except (URLError, TimeoutError, ConnectionError) as error:
            if route == "health":
                raise
            raise RuntimeError(f"SGLang replica {self.replica} devices={self.devices} "
                               f"port={self.port} route={route} failed: {error}") from error
        if route == "health":
            return None
        result = json.loads(body) if body else None
        if isinstance(result, dict) and ("error" in result or result.get("success") is False):
            raise RuntimeError(f"SGLang {route} failed: {result}")
        return result

    def start(self, path: Optional[str] = None, version: int = 0) -> None:
        """Launch only after trainer offload and wait for initial model readiness."""
        if self.process is not None:
            raise RuntimeError("SGLang server already started")
        if path is not None:
            self.model_path = str(path)
        env = os.environ.copy()
        for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                    "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE", "RANK_TABLE_FILE", "RANK_ID", "RANK_SIZE"):
            env.pop(key, None)
        env.update(ASCEND_RT_VISIBLE_DEVICES=self.devices, HCCL_IF_BASE_PORT=str(self.hccl),
                   SGLANG_RETURN_ORIGINAL_LOGPROB="1",
                   HCCL_NPU_SOCKET_PORT_RANGE=f"{self.hccl}-{self.hccl + 99}")
        executable = env.get("HYPER_RL_SGLANG_PYTHON", sys.executable)
        if "HYPER_RL_SGLANG_PYTHON" in env:
            for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"):
                env.pop(key, None)
        command = [
            executable, "-m", "sglang.launch_server", "--model-path", self.model_path,
            "--host", "127.0.0.1", "--port", str(self.port), "--device", "npu",
            "--tp-size", str(self.config["tensor_parallel_size"]), "--dtype", self.config["dtype"],
            "--context-length", str(self.config["context_length"]), "--weight-version", str(version),
            "--mem-fraction-static", str(self.config["mem_fraction_static"]),
            "--disable-cuda-graph", "--skip-tokenizer-init",
        ]
        if self.config["enable_memory_saver"]:
            command.append("--enable-memory-saver")
        # A stale process on the same port must never receive this run's weights.
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", self.port))
        folder = os.environ.get("HYPER_RL_SGLANG_LOG_DIR")
        if folder:
            directory = Path(folder)
            directory.mkdir(parents=True, exist_ok=True)
            output = directory / f"replica-{self.replica}-v{version}.log"
            with output.open("ab") as log:
                self.process = subprocess.Popen(command, env=env, start_new_session=True,
                                                stdout=log, stderr=subprocess.STDOUT)
        else:
            output = "inherited"
            self.process = subprocess.Popen(command, env=env, start_new_session=True)
        logger.info("SGLANG_START replica=%d version=%d devices=%s port=%d pid=%d log=%s",
                    self.replica, version, self.devices, self.port, self.process.pid, output)
        deadline = time.monotonic() + self.config["startup_timeout"]
        while time.monotonic() < deadline:
            try:
                self._request("health", timeout=3)
                break
            except (URLError, TimeoutError, ConnectionError):
                time.sleep(1)
        else:
            raise TimeoutError(f"SGLang replica {self.replica} startup timeout on port {self.port}, log={output}")
        self._verify_service(self.model_path, version)
        self._probe(version)

    def _probe(self, version: int) -> None:
        """Require actual prefill and decode on the serving replica before admitting its policy."""
        settings = GenerationSettings(
            max_new_tokens=2, temperature=0.0, top_p=1.0, top_k=-1, do_sample=False,
            pad_token_id=0, eos_token_id=0, ignore_eos=True, collect_log_probs=True,
        )
        records = self.generate([[10, 11, 12]], settings, None, version)
        tokens, probs, _ = records[0]
        if len(tokens) != 2 or len(probs) != 2:
            raise RuntimeError("SGLang failed the two-token prefill/decode probe")
        self.verified_version = version
        logger.info("SGLANG_PROBE replica=%d version=%d tokens=%s logprobs=%s",
                    self.replica, version, tokens, probs)

    def _verify_service(self, path: str, version: int) -> None:
        info = self._request("server_info")
        expected = {"weight_version": str(version), "model_path": path, "tp_size": self.config["tensor_parallel_size"],
                    "enable_memory_saver": self.config["enable_memory_saver"]}
        observed = {key: info.get(key) for key in expected}
        observed["weight_version"] = str(observed["weight_version"])
        if observed != expected:
            raise RuntimeError(f"SGLang replica {self.replica} did not confirm policy: "
                               f"expected={expected}, observed={observed}")

    def generate(self, prompts: list, settings: GenerationSettings, seeds: Optional[tuple], version: int) -> list:
        """Preserve request order with one output per explicit prompt row."""
        params = {
            "max_new_tokens": settings.max_new_tokens,
            "temperature": settings.temperature if settings.do_sample else 0.0,
            "top_p": settings.top_p, "top_k": settings.top_k or -1, "ignore_eos": settings.ignore_eos,
            "stop_token_ids": [] if settings.ignore_eos else list(settings.eos_token_ids),
            "no_stop_trim": True,
        }
        if seeds is not None and len(seeds) != len(prompts):
            raise ValueError("Expected one SGLang seed per prompt")
        if not prompts:
            return []
        rows = self._request("generate", {
            "input_ids": prompts, "return_logprob": settings.collect_log_probs,
            "sampling_params": params if seeds is None else [dict(params, sampling_seed=seed) for seed in seeds],
            "stream": False,
        })
        if isinstance(rows, dict):
            rows = [rows]
        if not isinstance(rows, list) or len(rows) != len(prompts):
            raise ValueError("SGLang completion count mismatch")
        return [completion_record(row, settings, version) for row in rows]

    def release(self) -> None:
        """Pause the service memory pools while the trainer is active."""
        self._request("release_memory_occupation", {})

    def resume(self) -> None:
        """Restore the service pools after trainer offload."""
        self._request("resume_memory_occupation", {})

    def reload(self, path: str, version: int) -> None:
        """Require an explicit load acknowledgement and invalidate all stale KV entries."""
        result = self._request("update_weights_from_disk", {
            "model_path": path, "load_format": "safetensors", "weight_version": str(version), "flush_cache": True,
        })
        if not isinstance(result, dict) or result.get("success") is not True:
            raise RuntimeError(f"SGLang did not acknowledge policy {version}")
        self._verify_service(path, version)
        self._probe(version)

    def close(self) -> None:
        """Terminate only this client's server process group."""
        if self.process is None:
            return
        self.verified_version = None
        group = self.process.pid
        try:
            os.killpg(group, signal.SIGTERM)
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                # The parent may exit before the TP workers have released their devices.
                self.process.poll()
                os.killpg(group, 0)
                time.sleep(0.2)
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.process.wait(timeout=10)
        logger.info("SGLANG_STOP replica=%d pid=%d exit=%s", self.replica, group, self.process.returncode)
        self.process = None
