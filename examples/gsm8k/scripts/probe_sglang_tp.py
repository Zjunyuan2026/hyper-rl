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
"""Run two real TP2 inference cycles on an explicitly allocated pair of Ascend devices."""

import argparse
import json
import logging
import os
from pathlib import Path
import time

from transformers import AutoTokenizer
import yaml

from hyper_rl.rollout.base import GenerationSettings
from hyper_rl.rollout.sglang_client import SGLangClient


def selected_devices(value: str) -> str:
    """Reject implicit device selection or duplicate physical devices."""
    ids = value.split(",")
    if (len(ids) != 2 or not all(item.isascii() and item.isdecimal() for item in ids)
            or int(ids[0]) == int(ids[1])):
        raise ValueError("Set ASCEND_RT_VISIBLE_DEVICES to exactly two distinct allocated NPU IDs")
    return ",".join(str(int(item)) for item in ids)


def main() -> None:
    """Use the real rollout protocol and never update or persist model weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=os.environ.get("GSM8K_MODEL", "/models/Qwen3-30B-A3B"))
    parser.add_argument("--memory-saver", action="store_true", help="Test release, resume and online HF reload")
    parser.add_argument("--port", type=int, default=30000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    devices = selected_devices(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""))
    model = args.model.resolve(strict=True)
    identity = json.loads((model / "config.json").read_text(encoding="utf-8"))
    if (identity["model_type"], identity["num_hidden_layers"], identity["num_experts"]) != ("qwen3_moe", 48, 128):
        raise ValueError("Expected a full Qwen3-30B-A3B checkpoint")
    recipe = Path(__file__).resolve().parents[1] / "configs/qwen3_30b_a3b_gsm8k_sglang_16npu.yaml"
    config = yaml.safe_load(recipe.read_text(encoding="utf-8"))["rollout"]["sglang"]
    config.update(port=args.port, enable_memory_saver=args.memory_saver)
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    prompts = [tokenizer.encode(f"Compute {i} + 2. Answer after ####", add_special_tokens=False) for i in range(4)]
    settings = GenerationSettings(
        max_new_tokens=16, temperature=1.0, top_p=1.0, top_k=-1, do_sample=True,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, collect_log_probs=True,
    )
    client = SGLangClient(config, str(model), 0, devices)
    observations = []
    try:
        for cycle in range(2):
            started = time.monotonic()
            if cycle == 0:
                client.start()
            elif args.memory_saver:
                client.release()
                client.resume()
                client.reload(str(model), 0)
            else:
                client.close()
                client.start()
            rows = client.generate(prompts, settings, None, 0)
            observations.append({
                "cycle": cycle, "elapsed_seconds": time.monotonic() - started,
                "output_lengths": [len(tokens) for tokens, _, _ in rows],
                "finish_reasons": [reason for _, _, reason in rows],
            })
    finally:
        client.close()
    print(json.dumps({"probe": "inference_only", "devices": devices, "observations": observations}))


if __name__ == "__main__":
    main()
