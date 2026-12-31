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
"""CPU checks for native V4.1 checkpoint export and GRPO measurement boundaries."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import load_file, save_file
import torch
import yaml

from examples.gsm8k.scripts.prepare_ds41_native import configure_native_engram, prepare
from examples.gsm8k.scripts.report_ds41_native import check_log
from hyper_rl.algorithm.loss import build_algorithm
from hyper_rl.config.validate import validate_config


def _json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _source(root: Path, *, table_layer: int = 1) -> tuple[dict, Path, Path]:
    """Use four real grouped layer layouts with 192 experts but small matrix dimensions."""
    actor = root / "actor"
    actor.mkdir()
    settings = dict(num_hidden_layers=4, n_routed_experts=192, hidden_size=5, moe_intermediate_size=3,
                    num_attention_heads=2, vocab_size=64, num_experts_per_tok=6, num_kv_shared_layers=1,
                    v41_engram_layer_ids=[1], v41_engram_head_dim=2, engram_num_embeddings=[16],
                    engram_vocab_size=4, engram_n_heads=8, engram_max_ngram_size=2, v41_compress_ratios=[0, 0, 2, 2],
                    v41_kv_source_layer_ids=[2], v41_index_source_layer_ids=[2], v41_candidate_topk_blocks=0,
                    v41_candidate_source_layer_id=-1, head_dim=512, sliding_window=128, index_topk=512,
                    num_key_value_heads=1, scoring_func="sqrtsoftplus", index_n_heads=32, index_head_dim=128)
    _json(actor / "config.json", dict(settings, architectures=["DeepseekV41ForCausalLM"], model_type="deepseek_v4"))
    _json(actor / "recipe.json", {"config": settings})
    _json(actor / "engram_assets.json", dict(layer_ids=[1], num_embeddings=[16], bucket_base=4, table_pad_multiple=16))
    _json(actor / "tokenizer.json", {})
    _json(actor / "tokenizer_config.json", {})
    release = root / "release.json"
    text = {k: v for k, v in settings.items() if not k.startswith("v41_")}
    text.update(num_hidden_layers=40, n_routed_experts=384, quantization_config={"type": "test"})
    _json(release, dict(text_config=text, quantization_config={"type": "test"}))
    state = {f"model.norm_{i}.weight": torch.randn(2) for i in range(96)}
    state[f"model.layers.{table_layer}.engram.embed.weight"] = torch.randn(16, 2).bfloat16()
    state["model.layers.2.self_attn.q_a_proj.weight"] = torch.randn(2, 3).bfloat16()
    for index in range(4):
        prefix = f"model.layers.{index}.mlp.experts."
        state[prefix + "gate_up_proj"] = torch.randn(192, 6, 5).bfloat16()
        state[prefix + "down_proj"] = torch.randn(192, 5, 3).bfloat16()
    shard = "model.safetensors"
    save_file(state, actor / shard)
    _json(actor / "model.safetensors.index.json", dict(weight_map=dict.fromkeys(state, shard)))
    _json(actor / "checksums.json", {shard: hashlib.sha256((actor / shard).read_bytes()).hexdigest()})
    recipe = Path(__file__).resolve().parents[3] / "examples/gsm8k/configs/deepseek_v41_unified_8npu.yaml"
    cfg = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    cfg["model"].update(engram_storage="device", weights_path=str(actor), tokenizer_path=str(actor))
    cfg["train"]["offload_during_rollout"] = False
    cfg["rollout"]["vllm"]["max_num_batched_tokens"] = 129
    baseline = root / "baseline.yaml"
    baseline.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return state, baseline, release


def test_native_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check every grouped expert value and keep the frozen table for native startup."""
    state, baseline, release = _source(tmp_path)
    dest = tmp_path / "native"
    prepare(baseline, release, dest, write=False)
    assert not dest.exists()
    prepare(baseline, release, dest, write=True)
    actual = load_file(dest / "model.safetensors")
    assert len(actual) == 2402
    for layer in range(4):
        prefix = f"model.layers.{layer}.mlp.experts."
        for expert in range(192):
            gate, up = state[prefix + "gate_up_proj"][expert].chunk(2)
            for kind, expected in (("gate", gate), ("up", up), ("down", state[prefix + "down_proj"][expert])):
                tensor = actual[f"{prefix}{expert}.{kind}_proj.weight"]
                assert tensor.dtype == torch.bfloat16 and torch.equal(tensor, expected)
    table = "layers.1.engram.embed.weight"
    index = json.loads((dest / "model.safetensors.index.json").read_bytes())["weight_map"]
    assert index[table] == "model.safetensors" and index.keys() == actual.keys()
    assert "model." + table not in index
    assert actual[table].dtype == torch.bfloat16 and torch.equal(actual[table], state["model." + table])
    query = "model.layers.2.self_attn.q_a_proj.weight"
    assert torch.equal(actual["model.layers.2.self_attn.wq_a.weight"], state[query])
    cfg = json.loads((dest / "config.json").read_bytes())
    assert "quantization_config" not in cfg and "quantization_config" not in cfg["text_config"]
    assert cfg["text_config"]["n_routed_experts"] == 192
    run = yaml.safe_load((dest / "native.yaml").read_text(encoding="utf-8"))
    original = yaml.safe_load(baseline.read_text(encoding="utf-8"))
    assert "consistency" not in run and "engram_storage" not in run["model"]
    assert run["train"] == original["train"]
    assert run["rollout"]["vllm"]["model_implementation"] == "native"
    assert run["rollout"]["vllm"]["engram_config"] == {"cpu_offload": True, "dp_shared_memory": True}
    assert run["rollout"]["vllm"]["compilation_config"] == original["rollout"]["vllm"]["compilation_config"]
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: SimpleNamespace(type="npu"))
    run["data"]["train_path"] = str(tmp_path / "train.parquet")
    Path(run["data"]["train_path"]).touch()
    run["train"]["max_steps"] = 2
    validate_config(run, build_algorithm(run["algorithm"]))
    with pytest.raises(FileExistsError):
        prepare(baseline, release, dest, write=True)


@pytest.mark.parametrize("shared", [False, True])
def test_reuse_native_engram(tmp_path: Path, shared: bool) -> None:
    """Both legacy recipes must survive MRV2 enabling sharing without changing trainer offload."""
    _, baseline, release = _source(tmp_path)
    dest = tmp_path / "native"
    prepare(baseline, release, dest, write=True)
    run = yaml.safe_load((dest / "native.yaml").read_bytes())
    vllm = run["rollout"]["vllm"]
    vllm["engram_config"] = {"cpu_offload": False, "dp_shared_memory": shared}
    configure_native_engram(run)
    assert vllm["engram_config"] == {"cpu_offload": True, "dp_shared_memory": True}
    assert run["train"] == yaml.safe_load(baseline.read_bytes())["train"]
    run["train"]["fsdp_config"]["enable_offload"] = True
    with pytest.raises(ValueError, match="Training CPU offload"):
        configure_native_engram(run)


def test_native_preflight_rejects_wrong_engram_layer(tmp_path: Path) -> None:
    """A correct tensor count alone cannot guarantee that native can bind its table."""
    _, baseline, release = _source(tmp_path, table_layer=2)
    with pytest.raises(ValueError, match="Frozen Engram checkpoint keys"):
        prepare(baseline, release, tmp_path / "native", write=False)
    assert not (tmp_path / "native").exists()


def test_bad_source_never_publishes_native_index(tmp_path: Path) -> None:
    """Do not publish a launchable checkpoint if the input payload was corrupted."""
    _, baseline, release = _source(tmp_path)
    _json(tmp_path / "actor/checksums.json", {"model.safetensors": "0" * 64})
    dest = tmp_path / "native"
    with pytest.raises(ValueError, match="checksum mismatch"):
        prepare(baseline, release, dest, write=True)
    assert not (dest / "model.safetensors.index.json").exists()
    assert not (dest / "native.yaml").exists()


def test_native_report(tmp_path: Path) -> None:
    """Nonzero LogProb differences are measured. Missing versions or scores fail acceptance."""
    path = tmp_path / "train.log"
    text = ""
    for step in (1, 2):
        for pid in range(8):
            text += f"verified attention sinks=4 version={step} pid={pid} tp_rank=0 checked=8 refreshed=0\n"
        text += f"weight-sync publication complete: strategy=full_gather version={step} stats={{}}\n"
        text += (f"step={step} | policy/version={step}, system/world_size=8, perf/total_num_tokens=2000, "
                 f"timing_s/step=40, timing_s/gen=2, timing_s/update_actor=4, timing_s/old_log_prob=1, "
                 f"timing_s/weight_sync=30, train/optimizer_steps=1, train/gradient_norm=0, train/total_loss=0, "
                 f"reward/mean=0, rollout/generated_tokens=192, rollout/sequence_count=16, "
                 f"rollout/generation_seconds={3-step}, "
                 "training/log_probs_valid_tokens=192, training/rollout_probs_diff_valid=1, "
                 "training/rollout_log_probs_diff_mean=0.01, training/rollout_log_probs_diff_max=0.1, "
                 "weight_sync/streaming_bucket_count=20, weight_sync/streaming_acked_buckets=20, "
                 "weight_sync/streaming_released_buckets=20\n")
    path.write_text(text, encoding="utf-8")
    report = check_log(path, 2)
    assert report["generation_tokens_per_second"] == 192 and report["zero_gradient_steps"] == 2
    with pytest.raises(ValueError, match="reload evidence"):
        path.write_text(text.replace("pid=7", "pid=6"), encoding="utf-8")
        check_log(path, 2)
    for bad in ("full_gather version=2", "rollout_probs_diff_valid=1", "acked_buckets=20", "sequence_count=16"):
        path.write_text(text.replace(bad, bad.split("=")[0] + "=0"), encoding="utf-8")
        with pytest.raises(ValueError):
            check_log(path, 2)
