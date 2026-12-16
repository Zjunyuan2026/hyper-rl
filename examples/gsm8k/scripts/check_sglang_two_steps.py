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
"""Require two ordered SGLang rollouts, GRPO updates and acknowledged publications."""

import json
import math
from pathlib import Path
import re
import sys


def verify(log: Path) -> list[dict]:
    """Reject missing samples, stale versions and ineffective optimizer steps."""
    events = []
    snapshots = []
    changes = []
    evidence = []
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            ready = re.search(r"SGLANG_READY version=(\d+) verified=(\d+)", line)
            if ready:
                if int(ready[2]) != 8:
                    raise ValueError("Expected successful decode probes from eight services")
                events.append(("ready", int(ready[1])))
            sample = re.search(r"SGLANG_SAMPLE version=(\d+) rows=(\d+) logprobs=(\d+)", line)
            commit = re.search(
                r"SGLANG_COMMIT version=(\d+) replicas=(\d+) sha256=([a-f0-9]{64}) changed_bf16=(\S+)", line
            )
            metrics = re.search(r"step=(\d+) \| (.*train/global_step=.*)", line)
            if sample:
                version, rows, probs = map(int, sample.groups())
                if rows != 4 or probs != 1:
                    raise ValueError("Missing sampled tokens or probabilities")
                events.append(("sample", version))
            if commit:
                if int(commit[2]) != 8:
                    raise ValueError("Expected all eight TP services to acknowledge publication")
                if commit[4] == "none":
                    raise ValueError(f"No BF16 parameter changed at update {commit[1]}")
                changes.append(commit[4])
                snapshots.append(commit[3])
                events.append(("commit", int(commit[1])))
            if metrics:
                step = int(metrics[1])
                values = dict(item.split("=", 1) for item in metrics[2].split(", ") if "=" in item)
                keys = ("train/global_step", "policy/version", "train/gradient_norm", "train/total_loss",
                        "train/optimizer_steps", "train/valid_tokens", "reward/zero_std_groups",
                        "rollout/sequence_count")
                row = {key: float(values[key]) for key in keys}
                if (not all(math.isfinite(value) for value in row.values())
                        or row["train/global_step"] != step or row["policy/version"] != step
                        or row["train/gradient_norm"] <= 0 or row["train/optimizer_steps"] < 1
                        or row["train/valid_tokens"] <= 0 or row["rollout/sequence_count"] != 32
                        or not 0 <= row["reward/zero_std_groups"] < 8):
                    raise ValueError(f"Insufficient GRPO evidence at step {step}: {row}")
                evidence.append(row)
                events.append(("trained", step))
    expected = [("ready", 0)]
    for step in (1, 2):
        expected.extend([("sample", step - 1), ("ready", step), ("commit", step), ("trained", step)])
    if events != expected:
        raise ValueError(f"Expected {expected}, got {events}")
    if snapshots[0] == snapshots[1]:
        raise ValueError("Both GRPO updates published identical tensor contents")
    return [dict(row, sha256=digest, changed_bf16=changed)
            for row, digest, changed in zip(evidence, snapshots, changes)]


if __name__ == "__main__":
    source = Path(sys.argv[1])
    records = verify(source)
    source.with_name("two-step-evidence.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("SGLang two-step GRPO checks passed")
