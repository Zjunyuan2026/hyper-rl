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
"""Validate the checked-in single-node SGLang recipe without an NPU."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from hyper_rl.config.schema import uses_colocated_rollout, uses_colocated_vllm
from hyper_rl.config.validate import _validate_model_scope
from hyper_rl.rollout.registry import ROLLOUT_ENGINES


@pytest.fixture
def recipe(tmp_path):
    """Use a local expert-count descriptor in place of the full model."""
    root = Path(__file__).resolve().parents[3]
    path = root / "examples/gsm8k/configs/qwen3_30b_a3b_gsm8k_sglang_16npu.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["rollout"]["sglang"]["weight_sync"]["staging_dir"] = str(tmp_path)
    (tmp_path / "config.json").write_text('{"num_experts":128}', encoding="utf-8")
    return config, SimpleNamespace(family="qwen3_moe", weights_path=tmp_path)


def test_sglang_recipe(recipe):
    """Register both backends and share residency only."""
    config, model = recipe
    assert {"vllm", "sglang"}.issubset(ROLLOUT_ENGINES.names)
    assert uses_colocated_rollout(config)
    assert not uses_colocated_vllm(config)
    _validate_model_scope(config, model)


@pytest.mark.parametrize("key,value", [
    ("deployment", "disjoint"), ("data_parallel_size", 2), ("tensor_parallel_size", 1),
    ("enable_memory_saver", "false"), ("mem_fraction_static", 1.1), ("port", 65536),
])
def test_invalid_sglang_config(recipe, key, value):
    """Reject incompatible layouts before model allocation."""
    config, model = recipe
    config["rollout"]["sglang"][key] = value
    with pytest.raises(ValueError):
        _validate_model_scope(config, model)
