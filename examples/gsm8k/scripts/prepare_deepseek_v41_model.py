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
"""Build matched text-only DeepSeek V4.1 Flash checkpoints from local official metadata."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from hyper_parallel.models.deepseek_v41.adapter.validation.cropped_model import (
    build_cropped_deepseek_v41,
    build_deepseek_v41_validation_config,
)
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM
from hyper_parallel.models.deepseek_v41.tools.prepare_deepseek_v41_assets import prepare_deepseek_v41_assets

from hyper_rl.workers.engine.model import resolve_model, resolve_vllm_model


_SCALED = ("hidden_size", "moe_intermediate_size", "num_attention_heads", "q_lora_rank",
           "o_lora_rank", "index_n_heads", "n_routed_experts")
_ROLES = ("kv_source_layer_ids", "index_source_layer_ids", "engram_layer_ids", "candidate_source_layer_id",
          "candidate_topk_blocks", "candidate_block_size")
_TOKENIZER = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja")
_DEFAULT_SOURCE = Path(__file__).resolve().parents[1] / "assets" / "DeepSeek-V4.1-Flash"


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _source(directory):
    source = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    text = source["text_config"]
    if (source["model_type"] != "deepseek_v41" or text["num_hidden_layers"] != 40
            or text["n_routed_experts"] != 384 or text["hidden_size"] != 5120
            or text["compress_ratios"][:40] != [0] * 2 + [2] * 18 + [1] * 20):
        raise ValueError("Expected the original DeepSeek-V4.1-Flash config, not a previously cropped model")
    for name in _TOKENIZER[:2]:
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)
    return source


def _rollout_config(source, config, assets, divisor):
    # Keep the native nested vLLM schema. HP stores training extensions in a flat config.
    result = {k: v for k, v in source.items() if k != "quantization_config"}
    result["vision_config"] = dict(source["vision_config"], num_hidden_layers=0)
    text = {k: v for k, v in source["text_config"].items() if not k.startswith("dspark_")}
    result["text_config"] = text
    for key in _SCALED:
        value = getattr(config, key)
        if value * divisor != text[key]:
            raise ValueError(f"Unexpected scaling of {key}: {value} at divisor {divisor}")
        text[key] = value
    for key in _ROLES:
        if getattr(config, "v41_" + key) != text[key]:
            raise ValueError(f"HyperParallel changed {key}")
    text.update(compress_ratios=config.v41_compress_ratios, num_nextn_predict_layers=0, num_hash_layers=0,
                engram_head_dim=assets["head_dim"], engram_vocab_size=assets["bucket_base"],
                engram_num_embeddings=assets["num_embeddings"], v41_model_mode="validation_crop",
                v41_engram_bucket_base=assets["bucket_base"],
                v41_engram_table_pad_multiple=assets["table_pad_multiple"])
    if (text["compress_ratios"] != source["text_config"]["compress_ratios"][:40]
            or text["engram_head_dim"] * divisor != source["text_config"]["engram_head_dim"]):
        raise ValueError("Inconsistent attention or Engram layout")
    return result


def _plan(source, root, divisor, bucket, seed):
    official = _source(source)
    hf, rollout = root / "hf", root / "vllm"
    hf.mkdir()
    rollout.mkdir()
    assets = hf / "engram_assets.json"
    prepare_deepseek_v41_assets(source, assets, parameter_divisor=divisor, bucket_base=bucket)
    options = dict(config_path=str(source), engram_assets_path=str(assets),
                   text_parameter_divisor=divisor,
                   num_routed_experts=official["text_config"]["n_routed_experts"] // divisor,
                   enable_candidate_pool=True, exercise_post_training_indexer=False)
    config = build_deepseek_v41_validation_config(**options)
    native = _rollout_config(official, config, json.loads(assets.read_text(encoding="utf-8")), divisor)
    _write(rollout / "config.json", native)
    # The high-level builder materializes parameters even under torch.device("meta").
    with torch.device("meta"):
        skeleton = DeepseekV41ForCausalLM(config)
    count = sum(p.numel() for p in skeleton.parameters())
    report = dict(seed=seed, initialization="random", model_init_dtype="bfloat16", divisor=divisor, bucket_base=bucket,
                  parameters=count, layers=config.num_hidden_layers, experts=config.n_routed_experts,
                  tp_candidates=[n for n in (1, 2, 4, 8)
                                 if all(x % n == 0 for x in (config.num_attention_heads, config.index_n_heads,
                                                             config.o_groups))],
                  source_sha256={f: hashlib.sha256((source / f).read_bytes()).hexdigest()
                                 for f in ("config.json", *_TOKENIZER) if (source / f).is_file()})
    print(json.dumps(report, indent=2), flush=True)
    return options, report


def _normalize_head(hf):
    # Some Transformers releases leave the end-of-pattern marker in HP's reverse mapping.
    for shard in hf.glob("*.safetensors"):
        with safe_open(shard, framework="pt") as reader:
            if "head.weight$" not in reader.keys():
                continue
            tensors = {key: reader.get_tensor(key) for key in reader.keys()}
            metadata = reader.metadata()
        if "head.weight" in tensors:
            raise ValueError("Duplicate output head")
        tensors["head.weight"] = tensors.pop("head.weight$")
        temp = shard.with_suffix(".tmp")
        save_file(tensors, str(temp), metadata=metadata)
        del tensors
        temp.replace(shard)
        index = hf / "model.safetensors.index.json"
        if index.exists():
            data = json.loads(index.read_text(encoding="utf-8"))
            weights = data["weight_map"]
            weights["head.weight"] = weights.pop("head.weight$")
            _write(index, data)


def _convert(hf, rollout):
    model = resolve_model(dict(registry_name="deepseek_v41", name="deepseek_v41",
                               weights_path=str(hf), tokenizer_path=str(hf), trust_remote_code=False))
    mapping = resolve_vllm_model(model, "native")
    weight_map = {}
    hf_map = {}
    total = 0
    for shard in sorted(hf.glob("*.safetensors")):
        tensors = {}
        with safe_open(shard, framework="pt") as reader:
            for key in reader.keys():
                hf_map[key] = shard.name
                value = reader.get_tensor(key)
                name = mapping.actor_weight_name("lm_head.weight" if key == "head.weight" else key)
                if key.endswith(".engram.embed.weight"):
                    name = key.removeprefix("model.")
                    value = value.bfloat16()
                if not name or name in weight_map:
                    raise ValueError(f"Unmapped or duplicate tensor {key} -> {name}")
                tensors[name] = value
                weight_map[name] = shard.name
                total += value.nbytes
            save_file(tensors, str(rollout / shard.name), metadata={"format": "pt"})
            with safe_open(rollout / shard.name, framework="pt") as saved:
                for name, expected in tensors.items():
                    actual = saved.get_tensor(name)
                    if (expected.dtype != actual.dtype or not torch.equal(actual, expected)
                            or not actual.isfinite().all()):
                        raise ValueError(f"Invalid exported tensor {name}")
    index = hf / "model.safetensors.index.json"
    if index.exists() and json.loads(index.read_text(encoding="utf-8"))["weight_map"] != hf_map:
        raise ValueError("HF index does not match the exported shards")
    if "lm_head.weight" not in weight_map:
        raise ValueError("Missing output head")
    _write(rollout / "model.safetensors.index.json", dict(metadata={"total_size": total}, weight_map=weight_map))
    return len(weight_map)


def _build(source, root, output, options, report):
    hf, rollout = root / "hf", root / "vllm"
    torch.manual_seed(report["seed"])
    model = build_cropped_deepseek_v41(**options, torch_dtype="bfloat16", model_init_dtype=report["model_init_dtype"],
                                      load_base_model=False)
    if sum(p.numel() for p in model.parameters()) != report["parameters"]:
        raise ValueError("Materialized parameter count differs from plan")
    model.config.v41_engram_assets_path = str(output / "hf" / "engram_assets.json")
    model.save_pretrained(hf, safe_serialization=True, max_shard_size="1GB")
    del model
    _normalize_head(hf)
    for directory in (hf, rollout):
        for name in (*_TOKENIZER, "LICENSE"):
            if (source / name).is_file():
                shutil.copyfile(source / name, directory / name)
    report["verified_tensors"] = _convert(hf, rollout)
    _write(root / "manifest.json", report)


def main() -> None:
    """Plan or export one new pair without touching existing checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=_DEFAULT_SOURCE, help="Local Flash metadata (bundled by default)")
    parser.add_argument("--output", type=Path, help="Omit for a meta-device preflight only")
    parser.add_argument("--divisor", type=int, choices=(4, 8), default=4)
    parser.add_argument("--bucket-base", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = args.output.absolute() if args.output else None
    if output:
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent if output else None) as staging:
        root = Path(staging) / "pair"
        root.mkdir()
        options, report = _plan(args.source.resolve(), root, args.divisor, args.bucket_base, args.seed)
        if output:
            _build(args.source, root, output, options, report)
            root.rename(output)
            print(f"Verified {report['verified_tensors']} tensors in {output}")


if __name__ == "__main__":
    main()
