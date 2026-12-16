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
"""Check bucket conversion against small CPU safetensors."""

import json
from pathlib import Path

import pytest
from safetensors.torch import load_file, save_file
import torch

from hyper_rl.weight_sync.packed_weight import build_packed_weight_buckets
from hyper_rl.weight_sync.sglang import DiskPublisher
from hyper_rl.workers.engine.model import ModelRegistration


def test_grouped_experts_disk_publication(tmp_path):
    """Split two experts, guard the HF index and remove only owned snapshots."""
    config = {"num_experts": 2, "hidden_size": 3, "moe_intermediate_size": 2}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    model = ModelRegistration("qwen3_moe", "qwen3_moe", str(tmp_path), str(tmp_path),
                              "Qwen3MoeForCausalLM", "qwen3_moe", "qwen3_moe", False)
    publisher = DiskPublisher({"staging_dir": tmp_path, "bucket_size_mb": 1}, model)
    prefix = "model.layers.0.mlp.experts"
    tensor = torch.arange(24, dtype=torch.float32).view(2, 4, 3)
    state = publisher.source.local_state({f"{prefix}.gate_up_proj": tensor})
    bucket, = build_packed_weight_buckets(state, 1024)
    names = {f"{prefix}.{expert}.{proj}_proj.weight": "original.safetensors"
             for expert in (0, 1) for proj in ("gate", "up")}
    save_file({name: torch.zeros(2, 3) for name in names}, str(tmp_path / "original.safetensors"))
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": names}), encoding="utf-8")
    path = Path(publisher._create(1))
    publisher._write(tensor.view(torch.uint8).flatten(), bucket, 1)
    assert publisher.changed_tensor in names
    weights = load_file(str(path / "model-00001.safetensors"))
    assert torch.equal(weights[f"{prefix}.1.up_proj.weight"], tensor[1, 2:])
    assert torch.equal(weights[f"{prefix}.0.gate_proj.weight"], tensor[0, :2])
    index.write_text('{"weight_map":{}}', encoding="utf-8")
    with pytest.raises(ValueError, match="differ"):
        publisher._finish(96)
    index.write_text(json.dumps({"weight_map": publisher.index}), encoding="utf-8")
    publisher._finish(96)
    publisher.commit()
    assert path.is_dir()
    index.write_text(json.dumps({"weight_map": names}), encoding="utf-8")
    publisher._create(2)
    same_bf16 = tensor.clone()
    same_bf16[1, 2, 2] += 1e-6
    publisher._write(same_bf16.view(torch.uint8).flatten(), bucket, 1)
    assert publisher.changed_tensor is None
    publisher.close()
    assert not path.exists()
    assert index.exists()
