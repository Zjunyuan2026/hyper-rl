# Copyright 2026-2027 Huawei Technologies Co., Ltd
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
"""Validate DS4.1 native GRPO step logs and separate weight publication from generation."""
import json
import math
from pathlib import Path
import re
import sys

_METRICS = (
    "policy/version", "system/world_size", "perf/total_num_tokens", "timing_s/step", "timing_s/gen",
    "timing_s/old_log_prob", "timing_s/update_actor", "timing_s/weight_sync", "train/optimizer_steps",
    "train/gradient_norm", "train/total_loss", "reward/mean", "rollout/generated_tokens", "rollout/sequence_count",
    "rollout/generation_seconds", "training/log_probs_valid_tokens", "training/rollout_probs_diff_valid",
    "training/rollout_log_probs_diff_mean", "training/rollout_log_probs_diff_max",
    "weight_sync/streaming_bucket_count", "weight_sync/streaming_acked_buckets",
    "weight_sync/streaming_released_buckets",
)


def read_steps(path: Path, steps: int, *, native: bool, expected_tokens: int,
               extra_metrics: tuple[str, ...] = ()) -> tuple[list[dict], dict, list[str]]:
    """Check complete publications, valid actions and finite metrics for an eight-worker run."""
    rows, versions = [], []
    verified = {i: set() for i in range(1, steps + 1)}
    fallback_hints = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            for check in re.finditer(r"verified attention sinks=4 version=(\d+) pid=(\d+) tp_rank=0 checked=(\d+)", line):
                if int(check[3]) >= 4:
                    verified[int(check[1])].add(check[2])
            if re.search(r"fall(?:ing)? back to eager|fallback to eager|graph capture failed", line, re.I):
                fallback_hints.append(line.strip()[:300])
            version = re.search(r"weight-sync publication complete: strategy=full_gather version=(\d+)", line)
            if version:
                versions.append(int(version[1]))
            match = re.search(r"\bstep=(\d+) \| (.*)", line)
            if not match or "timing_s/step=" not in line:
                continue
            values = dict(re.findall(r"([\w/]+)=([^,\s]+)", match[2]))
            row = {key: float(values[key]) for key in _METRICS + extra_metrics}
            step = int(match[1])
            if (not all(map(math.isfinite, row.values())) or step != len(rows) + 1 or row["policy/version"] != step
                    or row["system/world_size"] != 8 or row["train/optimizer_steps"] != 1
                    or row["training/rollout_probs_diff_valid"] != 1 or row["rollout/generation_seconds"] <= 0
                    or row["rollout/sequence_count"] != 16
                    or not row["rollout/generated_tokens"] == row["training/log_probs_valid_tokens"] == expected_tokens
                    or not row["weight_sync/streaming_bucket_count"] == row["weight_sync/streaming_acked_buckets"]
                    == row["weight_sync/streaming_released_buckets"] > 0):
                raise ValueError(f"Invalid DS4.1 metrics for step {step}: {row}")
            rows.append(row)
    if len(rows) != steps or versions != list(range(1, steps + 1)) or steps < 2:
        raise ValueError(f"Expected {steps} steps and publications, observed {len(rows)} steps and {versions}")
    counts = {step: len(pids) for step, pids in verified.items()}
    if native and any(n != 8 for n in counts.values()):
        raise ValueError(f"Missing native V4.1 reload evidence, verified workers by version: {counts}")
    return rows, counts, fallback_hints


def check_log(path: Path, steps: int) -> dict:
    """Validate the original native 12-token smoke test without imposing zero diff."""
    rows, counts, fallback_hints = read_steps(path, steps, native=True, expected_tokens=192)
    # Exclude the first step from these descriptive timings. A two-step run is only a smoke test.
    measured = rows[1:]
    tokens = sum(row["rollout/generated_tokens"] for row in measured)
    return dict(steps=rows, measured_steps=len(measured), generated_tokens=tokens,
                verified_workers=counts, graph_fallback_hints=fallback_hints[:5],
                generation_tokens_per_second=tokens / sum(row["rollout/generation_seconds"] for row in measured),
                end_to_end_generated_tokens_per_second=tokens / sum(row["timing_s/step"] for row in measured),
                zero_gradient_steps=sum(row["train/gradient_norm"] == 0 for row in rows))


if __name__ == "__main__":
    log = Path(sys.argv[1])
    report = check_log(log, int(sys.argv[2]))
    log.with_name("native-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PASS NATIVE GRPO", {key: value for key, value in report.items() if key != "steps"})
    if report["graph_fallback_hints"] or report["measured_steps"] == 1:
        print("Smoke test only. Check graph replay and repeat measurements before comparing throughput.")
