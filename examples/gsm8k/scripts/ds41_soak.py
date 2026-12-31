# Copyright 2027 Huawei Technologies Co., Ltd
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
"""Prepare a Native DS4.1 soak run and keep its console log bounded."""
import argparse
from pathlib import Path
import sys
from typing import BinaryIO

import yaml

from examples.gsm8k.scripts.benchmark_ds41 import _recipe


def prepare(root: Path, source: Path, steps: int, tokens: int) -> None:
    """Validate the colocated recipe and keep one continuous optimizer and sampler."""
    if not 0 < steps <= 2**31 - 1 or not 0 < tokens <= 128:
        raise ValueError("Expected positive steps <= 2147483647 and 1 to 128 response tokens")
    config = _recipe(source, "native")
    if "async_training" in config or "colocate_async" in config:
        raise ValueError("The soak monitor requires synchronous training")
    config["train"]["max_steps"] = steps
    config["train"]["checkpoint"]["output_dir"] = str(root / "ckpt")
    config["data"]["max_train_samples"] = 6400
    config["rollout"]["max_new_tokens"] = tokens
    config["logging"]["backends"] = ["console"]
    with (root / "run.yaml").open("x", encoding="utf-8") as output:
        yaml.safe_dump(config, output, sort_keys=False)
    print(f"Native DP8 EP8 steps={steps} response_tokens={tokens} checkpoints=disabled")


def rotate(stream: BinaryIO, path: Path, limit: int = 32 * 1024**2) -> None:
    """Keep the current console log and two backups, including partial progress lines."""
    if limit <= 0:
        raise ValueError("Expected a positive log size")
    previous = path.with_suffix(".log.1")
    while True:
        with path.open("xb", buffering=0) as output:
            remaining = limit
            while remaining:
                data = stream.read(min(remaining, 65536))
                if not data:
                    return
                written = output.write(data)
                if written != len(data):
                    raise OSError("Incomplete console log write")
                remaining -= written
        if previous.exists():
            previous.replace(path.with_suffix(".log.2"))
        path.replace(previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--steps", type=int, default=2**31 - 1)
    parser.add_argument("--tokens", type=int, default=12)
    options = parser.parse_args()
    if options.source:
        prepare(options.root, options.source, options.steps, options.tokens)
    else:
        rotate(getattr(sys.stdin.buffer, "raw", sys.stdin.buffer), options.root / "train.log")
