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
"""Verify installed wheel identities without requiring an NPU during build."""
import json
from importlib.metadata import version
from pathlib import Path

expected = {
    "hyper-parallel": "1.2.0.dev20261128+gcb2dabb5",
    "flash-attn-npu": "0.5.0+hpbi1",
    "accelerate": "1.15.0",
    "peft": "0.21.2",
}
actual = {name: version(name) for name in expected}
if actual != expected:
    raise RuntimeError(f"Unexpected installed versions: {actual}")
record = Path("/opt/a3-vllm-build")
before = json.loads((record / "versions-after.json").read_text())
after = {name: version(name) for name in before}
if before != after:
    raise RuntimeError(f"Base dependencies changed: {before} -> {after}")
(record / "installed-project-wheels.json").write_text(json.dumps(actual, indent=2))
print("PROJECT_WHEEL_VERSIONS_PASS (hardware execution not tested)")
