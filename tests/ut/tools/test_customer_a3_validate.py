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
"""CPU tests for shutdown ordering without importing Torch or vLLM."""
import ast
import inspect
import linecache
from pathlib import Path
import signal
import subprocess
import textwrap
from types import SimpleNamespace
import unittest

from tools.customer_a3 import validate


ASYNC = '''class AsyncLLM:
    def shutdown(self, timeout=None):
        shutdown_prometheus()
        if engine_core := getattr(self, "engine_core", None):
            engine_core.shutdown(timeout=timeout)

        handler = getattr(self, "output_handler", None)
        if handler is not None:
            cancel_task_threadsafe(handler)
'''


class ShutdownTests(unittest.TestCase):
    """Keep real faults visible while changing normal shutdown sequencing."""

    def test_async_handler_is_cancelled_before_engine_shutdown(self):
        patched = validate.patch_async_shutdown(ASYNC)
        events = []
        ns = {
            "shutdown_prometheus": lambda: events.append("metrics"),
            "cancel_task_threadsafe": lambda task: events.append(("cancel", task)),
        }
        exec(patched, ns)
        client = ns["AsyncLLM"]()
        client.engine_core = SimpleNamespace(shutdown=lambda **kw: events.append("engine"))
        client.output_handler = "pending-output"
        client.shutdown()
        self.assertEqual(events, ["metrics", ("cancel", "pending-output"), "engine"])
        self.assertEqual(patched, validate.patch_async_shutdown(patched))

    def test_async_unexpected_source_fails_instead_of_suppressing(self):
        with self.assertRaises(RuntimeError):
            validate.patch_async_shutdown(ASYNC.replace("cancel_task_threadsafe(handler)", "pass"))

    def test_async_engine_error_still_propagates(self):
        ns = {"shutdown_prometheus": lambda: None, "cancel_task_threadsafe": lambda task: None}
        exec(validate.patch_async_shutdown(ASYNC), ns)
        client = ns["AsyncLLM"]()
        def fail(**kw):
            raise RuntimeError("real engine failure")
        client.engine_core = SimpleNamespace(shutdown=fail)
        with self.assertRaisesRegex(RuntimeError, "real engine failure"):
            client.shutdown()

    def close_function(self):
        path = Path(__file__).parents[3] / "hyper_rl/rollout/vllm.py"
        text = validate.patch_client(path.read_text(encoding="utf-8"))
        tree = ast.parse(text)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "VLLMHTTPClient")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "close")
        module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
        return module

    def run_close(self, parent_alive=True, timeout=False, missing=False):
        events = []
        def send(kind, pid, sig):
            events.append((kind, pid, sig))
            if missing:
                raise ProcessLookupError()
        ns = {
            "os": SimpleNamespace(kill=lambda p, s: send("pid", p, s),
                                  killpg=lambda p, s: send("group", p, s)),
            "signal": SimpleNamespace(SIGTERM=signal.SIGTERM, SIGKILL=9), "subprocess": subprocess,
        }
        exec(compile(self.close_function(), "<close-test>", "exec"), ns)
        waits = []
        def wait(timeout):
            waits.append(timeout)
            if len(waits) == 1 and timeout == 20 and timed_out:
                raise subprocess.TimeoutExpired("vllm", timeout)
        timed_out = timeout
        client = SimpleNamespace(
            _process=SimpleNamespace(pid=321, poll=lambda: None if parent_alive else 0, wait=wait),
            _close_async_runtime=lambda: None,
            _kill_process_group=lambda pid: send("group", pid, 9),
            _wait_process_group_exit=lambda pid, **kwargs: events.append(("group-exit", pid)),
        )
        ns["close"](client)
        self.assertIsNone(client._process)
        return events, waits

    def test_live_api_leader_gets_signal_without_signalling_workers(self):
        events, waits = self.run_close()
        self.assertEqual(events, [("pid", 321, signal.SIGTERM), ("group-exit", 321)])
        self.assertEqual(waits, [20])

    def test_unresponsive_api_escalates_only_its_owned_group(self):
        events, waits = self.run_close(timeout=True)
        self.assertEqual(events[:2], [("pid", 321, signal.SIGTERM), ("group", 321, 9)])
        self.assertEqual(waits, [20, 10])

    def test_dead_leader_cleans_remaining_group(self):
        events, waits = self.run_close(parent_alive=False)
        self.assertEqual(events[0], ("group", 321, signal.SIGTERM))
        self.assertEqual(waits, [])

    def test_concurrent_exit_is_harmless(self):
        events, waits = self.run_close(missing=True)
        self.assertEqual(events, [("pid", 321, signal.SIGTERM)])
        self.assertEqual(waits, [])

    def test_inspected_class_method_is_validated_without_class_indentation(self):
        path = Path(__file__).parents[3] / "hyper_rl/rollout/vllm.py"
        original = path.read_text(encoding="utf-8")
        tree = ast.parse(original)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "VLLMHTTPClient")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "close")
        source = "class InspectedClient:\n" + "".join(original.splitlines(keepends=True)[
            method.lineno - 1:method.end_lineno])
        filename = "<validation-inspected-client>"
        linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
        try:
            namespace = {}
            exec(compile(source, filename, "exec"), namespace)
            extracted = inspect.getsource(namespace["InspectedClient"].close)
            self.assertTrue(extracted.startswith("    def close"))
            patched = validate.patch_client(extracted)
            compiled = compile(textwrap.dedent(patched), "<worker-close>", "exec")
            exec(compiled, namespace)
            self.assertTrue(callable(namespace["close"]))
            self.assertEqual(patched, validate.patch_client(patched))
        finally:
            linecache.cache.pop(filename, None)

    def test_invalid_method_syntax_is_still_rejected(self):
        source = (
            "    def close(self):\n"
            "        parent_running = self._process.poll() is None\n"
            "        try:\n"
            "            os.killpg(process_group_id, signal.SIGTERM)\n"
            "        except ProcessLookupError\n"
            "            pass\n"
        )
        with self.assertRaises(SyntaxError):
            validate.patch_client(source)


if __name__ == "__main__":
    unittest.main()
