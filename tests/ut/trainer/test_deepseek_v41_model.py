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
"""CPU checks for the paired Flash export. No checkpoint or accelerator required."""
import json
from types import SimpleNamespace

import pytest
from safetensors.torch import load_file, save_file
import torch

from examples.gsm8k.scripts import prepare_deepseek_v41_model as builder


def test_offline_source():
    """The default source in a fresh clone contains the full text topology and tokenizer."""
    source = builder._source(builder._DEFAULT_SOURCE)
    assert source["text_config"]["candidate_source_layer_id"] == 20
    assert (builder._DEFAULT_SOURCE / "LICENSE").is_file()
    assert (builder._DEFAULT_SOURCE / "chat_template.jinja").is_file()


@pytest.mark.parametrize("divisor", [4, 8])
def test_native_config(divisor):
    """The text backbone keeps all attention roles, without MTP or quantized metadata."""
    ratios = [0] * 2 + [2] * 18 + [1] * 20
    roles = dict(kv_source_layer_ids=[2, 8, 14, 20], index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
                 candidate_source_layer_id=20, candidate_topk_blocks=2048, candidate_block_size=8,
                 engram_layer_ids=[1, 14])
    widths = dict(hidden_size=5120, moe_intermediate_size=2304, num_attention_heads=64,
                  q_lora_rank=1280, o_lora_rank=1024, index_n_heads=32, n_routed_experts=384)
    text = dict(**roles, **widths, engram_head_dim=256, compress_ratios=ratios + [0] * 3,
                num_nextn_predict_layers=3, dspark_block_size=5)
    source = dict(text_config=text, vision_config={"num_hidden_layers": 32}, quantization_config={"quant_method": "fp8"})
    config = SimpleNamespace(**{key: size // divisor for key, size in widths.items()},
                             **{"v41_" + key: val for key, val in roles.items()}, v41_compress_ratios=ratios)
    assets = dict(head_dim=256 // divisor, bucket_base=4096, num_embeddings=[123, 456], table_pad_multiple=16)
    native = builder._rollout_config(source, config, assets, divisor)
    out = native["text_config"]
    assert all(out[key] * divisor == size for key, size in widths.items())
    assert all(out[key] == val for key, val in roles.items())
    assert out["compress_ratios"] == ratios and out["num_nextn_predict_layers"] == 0
    assert "quantization_config" not in native and "dspark_block_size" not in out
    assert text["num_nextn_predict_layers"] == 3
    config.v41_candidate_topk_blocks = 128
    with pytest.raises(ValueError, match="candidate_topk_blocks"):
        builder._rollout_config(source, config, assets, divisor)


def test_paired_shards(tmp_path):
    """Normalize the legacy head key and check both indexes and frozen BF16 tables."""
    hf, rollout = tmp_path / "hf", tmp_path / "vllm"
    hf.mkdir()
    rollout.mkdir()
    (hf / "config.json").write_text(json.dumps({"architectures": ["DeepseekV41ForCausalLM"]}))
    head, table = "head.weight$", "model.layers.1.engram.embed.weight"
    index = {head: "one.safetensors", table: "two.safetensors"}
    value = torch.arange(6, dtype=torch.float32).view(2, 3)
    for key, name in index.items():
        save_file({key: value}, str(hf / name))
    filename = "model.safetensors.index.json"
    (hf / filename).write_text(json.dumps({"weight_map": index}))
    builder._normalize_head(hf)
    assert builder._convert(hf, rollout) == 2
    assert "head.weight" in json.loads((hf / filename).read_text())["weight_map"]
    mapping = json.loads((rollout / filename).read_text())["weight_map"]
    for key, expected in (("lm_head.weight", value), (table.removeprefix("model."), value.bfloat16())):
        actual = load_file(str(rollout / mapping[key]))[key]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    (hf / filename).write_text(json.dumps({"weight_map": index}))
    with pytest.raises(ValueError, match="HF index"):
        builder._convert(hf, rollout)
