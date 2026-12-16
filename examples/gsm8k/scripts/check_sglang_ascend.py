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
"""Check the inference interpreter before starting the 16 trainer processes."""

import importlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys


def main() -> None:
    """Validate installed NPU bindings, source checkpoint and peak staging space."""
    model, results = map(Path, sys.argv[1:3])
    print("SGLang interpreter", sys.executable, sys.version)
    for package in ("torch", "torch-npu", "sglang", "safetensors"):
        print(package, version(package))
    torch = importlib.import_module("torch")
    importlib.import_module("torch_npu")
    if torch.npu.device_count() != 16:
        raise RuntimeError("SGLang must see the same 16 Ascend devices as the trainer")
    for module in ("sgl_kernel_npu", "sgl_kernel_npu.norm.split_qkv_rmsnorm_rope",
                   "sglang.srt.models.qwen3_moe", "sglang.srt.entrypoints.http_server"):
        print("imported", module, importlib.import_module(module).__file__)
    if "--memory-saver" in sys.argv[3:]:
        saver = importlib.import_module("sglang.srt.utils.torch_memory_saver_adapter")
        saver.TorchMemorySaverAdapter.create(True)
    if not importlib.import_module("sglang.srt.models.qwen3_moe")._is_npu:
        raise RuntimeError("SGLang did not select the Ascend model path")
    index = json.loads((model / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = set(index["weight_map"].values())
    size = sum((model / name).stat().st_size for name in shards)
    free = shutil.disk_usage(results).free
    print("checkpoint bytes", size, "free staging bytes", free)
    if not size or free < 2 * size:
        raise RuntimeError("SGLang disk transport requires space for two complete model snapshots")
    print("SGLang import checks complete. Real operator execution is checked by the rollout.")


if __name__ == "__main__":
    main()
