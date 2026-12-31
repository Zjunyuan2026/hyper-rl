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
"""Build a separate native vLLM checkpoint for a BF16 HP 4L192E crop, preserving payload bytes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
from typing import Any

from safetensors import safe_open
import yaml

from hyper_rl.config.deepseek_v41 import validate_deepseek_v41_parallel
from hyper_rl.config.loader import load_config
from hyper_rl.unified_execution.models.deepseek_v41.engram import is_engram_table
from hyper_rl.weight_sync.model_adapter import ModelWeightAdapter
from hyper_rl.workers.engine.model import resolve_model, resolve_vllm_model

_INDEX = "model.safetensors.index.json"
_BLOCK = 8 * 1024 * 1024


def _read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _write(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2)


def native_config(actor: Path, release: Path, dest: Path) -> dict:
    """Keep vendor RoPE and tokenizer metadata, replacing full-model dimensions with the crop's."""
    root = _read(release)
    text = root["text_config"]
    crop = _read(actor / "recipe.json")["config"]
    assets = _read(actor / "engram_assets.json")
    for key in ("vocab_size", "hidden_size", "moe_intermediate_size", "num_attention_heads", "num_experts_per_tok"):
        if text[key] != crop[key]:
            raise ValueError(f"Release and crop disagree on {key}")
    if (crop["num_hidden_layers"], crop["n_routed_experts"], crop["v41_engram_layer_ids"]) != (4, 192, [1]):
        raise ValueError("Expected the DS4.1 4L192E crop with Engram in layer 1")
    for key in ("num_hidden_layers", "n_routed_experts", "num_kv_shared_layers", "engram_num_embeddings",
                "engram_vocab_size", "num_local_experts", "layer_types", "mlp_layer_types"):
        if key in crop:
            text[key] = crop[key]
    for key in ("compress_ratios", "kv_source_layer_ids", "index_source_layer_ids", "engram_layer_ids",
                "engram_head_dim", "candidate_source_layer_id", "candidate_topk_blocks"):
        text[key] = crop["v41_" + key]
    if (assets["layer_ids"] != text["engram_layer_ids"] or assets["num_embeddings"] != text["engram_num_embeddings"]
            or assets["bucket_base"] != text["engram_vocab_size"]):
        raise ValueError("Engram assets do not match the crop")
    remove = ("quantization_config", "compression_config", "num_nextn_predict_layers")
    for section in (root, text):
        for key in list(section):
            if key.startswith("dspark_") or key in remove:
                del section[key]
        section.update(dtype="bfloat16", torch_dtype="bfloat16")
    text.update(expert_dtype="bf16", v41_engram_assets_path=str(dest / "engram_assets.json"),
                v41_engram_bucket_base=assets["bucket_base"],
                v41_engram_table_pad_multiple=assets["table_pad_multiple"])
    root.update(architectures=["DeepseekV41ForCausalLM"], model_type="deepseek_v41", vision_config={})
    return root


def _header(source: Path) -> tuple[bytes, dict]:
    with source.open("rb") as stream:
        prefix = stream.read(8)
        size, = struct.unpack("<Q", prefix)
        if not 0 < size < 16 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header size for {source}")
        header = stream.read(size)
    tensors = json.loads(header)
    tensors.pop("__metadata__", None)
    return prefix + header, tensors


def native_header(tensors: dict, registration: Any, adapter: ModelWeightAdapter) -> dict:
    """Reinterpret contiguous [expert, output, input] slices as complete native projections."""
    result = {}
    for key, info in tensors.items():
        # Ascend binds the frozen table directly by its unprefixed checkpoint key.
        name = key.removeprefix("model.") if is_engram_table(key) else registration.actor_weight_name(key)
        if not name or name in result or info["dtype"] not in ("BF16", "F32"):
            raise ValueError(f"Unexpected native mapping for {key}")
        entry, = adapter.packed_metadata([{"name": name, "shape": info["shape"]}])
        if "canonical_experts" not in entry:
            result[name] = info
            continue
        start, end = info["data_offsets"]
        _, rows, width = info["shape"]
        if info["dtype"] != "BF16":
            raise ValueError("Expected BF16 routed expert storage")
        cursor = start
        for item in entry["canonical_experts"]:
            expert, row, column = item["starts"]
            one, height, cols = item["shape"]
            if (one != 1 or column or width != cols or item["name"] in result
                    or cursor != start + (expert * rows + row) * width * 2):
                raise ValueError(f"Non-contiguous expert mapping for {key}")
            limit = cursor + height * width * 2
            result[item["name"]] = dict(dtype="BF16", shape=[height, cols], data_offsets=[cursor, limit])
            cursor = limit
        if cursor != end:
            raise ValueError(f"Expert mapping did not cover {key}")
    return result


def copy_shard(source: Path, target: Path, original: bytes, header: dict, checksum: str) -> str:
    """Stream the unchanged payload, verifying both the source and the file read back."""
    raw = json.dumps({"__metadata__": {"format": "pt"}, **header}, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    prefix = struct.pack("<Q", len(raw)) + raw
    source_hash, target_hash = hashlib.sha256(original), hashlib.sha256(prefix)
    with source.open("rb") as inp, target.open("xb") as out:
        if inp.read(len(original)) != original:
            raise ValueError(f"Changed header for {source}")
        out.write(prefix)
        while block := inp.read(_BLOCK):
            source_hash.update(block)
            target_hash.update(block)
            out.write(block)
    if source_hash.hexdigest() != checksum:
        raise ValueError(f"Input checksum mismatch for {source}")
    with target.open("rb") as check:
        if hashlib.file_digest(check, "sha256").digest() != target_hash.digest():
            raise ValueError(f"Output checksum mismatch for {target}")
    with safe_open(str(target), framework="pt", device="cpu") as reader:
        if set(reader.keys()) != header.keys():
            raise ValueError(f"Incorrect output keys for {target}")
    return target_hash.hexdigest()


def configure_native_engram(config: dict) -> None:
    """Match Ascend MRV2's shared host table requirement for the native DP8 rollout."""
    train, rollout = config["train"], config["rollout"]["vllm"]
    if any((train["fsdp_config"]["enable_offload"], train["reference_cpu_offload"], train["offload_during_rollout"])):
        raise ValueError("Training CPU offload must stay disabled")
    if rollout["model_implementation"] != "native" or rollout["data_parallel_size"] != 8:
        raise ValueError("Expected native DP8 rollout")
    # MRV2 sets dp_shared_memory during engine creation. API workers revalidate that same object.
    rollout["engram_config"] = {"cpu_offload": True, "dp_shared_memory": True}


def native_recipe(config: dict, dest: Path) -> dict:
    """Keep workload, graph, sampling and training options identical to the unified run."""
    config.pop("consistency")
    if config["model"].pop("engram_storage") != "device":
        raise ValueError("Expected the device Engram baseline")
    train, rollout = config["train"], config["rollout"]["vllm"]
    if (train["world_size"] != 8 or train["accelerator"]["ep_size"] != 8
            or rollout["data_parallel_size"] != 8 or not rollout["enable_expert_parallel"]
            or rollout["model_implementation"] != "unified" or rollout["enforce_eager"]
            or rollout["compilation_config"]["cudagraph_mode"] != "FULL_DECODE_ONLY"):
        raise ValueError("Expected the unified EP8 full-decode baseline")
    rollout.update(model_path=str(dest), model_implementation="native")
    configure_native_engram(config)
    return config


def prepare(baseline: Path, release: Path, dest: Path, *, write: bool) -> None:
    """Plan and optionally export a fresh native checkpoint. Publish its index last."""
    config = native_recipe(load_config(str(baseline), []), dest)
    actor = Path(config["model"]["weights_path"])
    native = native_config(actor, release, dest)
    registration = resolve_vllm_model(resolve_model(config["model"]), "native")
    adapter = ModelWeightAdapter(registration)
    index = _read(actor / _INDEX)["weight_map"]
    checksums = _read(actor / "checksums.json")
    if (actor / ".building").exists() or set(index.values()) != checksums.keys():
        raise ValueError("Incomplete HP checkpoint")
    plans, files = {}, {}
    total = 0
    for shard in sorted(checksums):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Unexpected shard path {shard}")
        path = actor / shard
        original, tensors = _header(path)
        if tensors.keys() != {key for key, item in index.items() if item == shard}:
            raise ValueError(f"Index mismatch in {shard}")
        header = native_header(tensors, registration, adapter)
        size = sum(math.prod(t["shape"]) * (2 if t["dtype"] == "BF16" else 4) for t in header.values())
        if size != path.stat().st_size - len(original) or files.keys() & header.keys():
            raise ValueError(f"Invalid payload size or duplicate names in {shard}")
        total += size
        files.update(dict.fromkeys(header, shard))
        plans[shard] = original, header
    expected_tables = {f"layers.{layer}.engram.embed.weight" for layer in native["text_config"]["engram_layer_ids"]}
    if {name for name in files if is_engram_table(name)} != expected_tables:
        raise ValueError("Frozen Engram checkpoint keys do not match the native layer IDs")
    if len(index) != 106 or len(files) != 2402:
        raise ValueError("Expected 106 HP tensors and 2402 native tensors")
    print(f"Native plan: {len(files)} tensors, {total / 2**30:.3f} GiB, {len(plans)} files", flush=True)
    if not write:
        return
    dest.mkdir()
    if shutil.disk_usage(dest).free < total + 256 * 2**20:
        raise OSError("Insufficient space for the native checkpoint")
    for name in ("tokenizer.json", "tokenizer_config.json", "engram_assets.json",
                 "chat_template.jinja", "special_tokens_map.json"):
        if (actor / name).is_file():
            shutil.copyfile(actor / name, dest / name)
    _write(dest / "config.json", native)
    validate_deepseek_v41_parallel(config, str(actor))
    outputs = {}
    for shard, (original, header) in plans.items():
        print("Writing", shard, flush=True)
        outputs[shard] = copy_shard(actor / shard, dest / shard, original, header, checksums[shard])
        print("Verified", shard, outputs[shard], flush=True)
    _write(dest / "checksums.json", outputs)
    _write(dest / _INDEX, dict(metadata={"total_size": total}, weight_map=files))
    with (dest / "native.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    print("PASS NATIVE CHECKPOINT", dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("release", type=Path, help="Original V4.1 release config.json")
    parser.add_argument("dest", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    prepare(args.baseline, args.release, args.dest.resolve(), write=args.write)
