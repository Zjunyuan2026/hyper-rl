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
"""Prepare and score paired 4L192E Native and Unified runs launched by run_ds41_ab.sh."""
import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import re

import yaml

from examples.gsm8k.scripts.report_ds41_native import read_steps


_STEPS = 100
_WARMUP = 3
_LENGTH = 128
_ACTIONS = 16 * _LENGTH


def _recipe(path: Path, kind: str) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    train = config["train"]
    rollout = config["rollout"]
    engine = rollout["vllm"]
    if (engine["model_implementation"] != kind or engine["deployment"] != "colocated"
            or engine["data_parallel_size"] != 8 or engine["tensor_parallel_size"] != 1
            or not engine["enable_expert_parallel"] or engine["enforce_eager"]
            or engine["compilation_config"]["cudagraph_mode"] != "FULL_DECODE_ONLY"
            or engine["weight_sync"]["strategy"] != "full_gather" or engine["sleep_level"] != 2
            or engine["weight_sync"]["bucket_size_mb"] != 721 or engine["max_num_batched_tokens"] != 129):
        raise ValueError(f"Expected {kind} DP8, full decode, Level 2 and 721 MiB full gather in {path}")
    if (train["world_size"] != 8 or train["accelerator"]["cp_size"] != 4 or train["accelerator"]["ep_size"] != 8
            or train["prompt_batch_size"] != 1 or rollout["num_return_sequences"] != 8
            or not train["offload_during_rollout"] or train["fsdp_config"]["enable_offload"]
            or train["reference_cpu_offload"] or train["checkpoint"].get("load_path")
            or config["data"]["shuffle"] or config["evaluation"]["enabled"]):
        raise ValueError(f"Unexpected training or data settings in {path}")
    if kind == "native":
        if ("consistency" in config or not engine["engram_config"]["cpu_offload"]
                or not engine["engram_config"]["dp_shared_memory"]):
            raise ValueError("Expected native shared host Engram")
    elif config["model"]["engram_storage"] != "device" or config["consistency"]["mode"] != "batch_invariant":
        raise ValueError("Expected Unified device Engram and batch invariance")
    # The original 64-prompt smoke recipe would wrap the sampler after 32 steps.
    config["data"]["max_train_samples"] = 2 * _STEPS
    rollout.update(max_new_tokens=_LENGTH, ignore_eos=True)
    train["checkpoint"].update(output_dir="", save_final=False, save_steps=0)
    train["max_steps"] = _STEPS
    config["logging"].update(log_steps=1, log_samples=0)
    return config


def _common(config: dict) -> dict:
    common = copy.deepcopy(config)
    common.pop("consistency", None)
    common["model"].pop("engram_storage", None)
    for key in ("model_path", "engram_config", "model_implementation"):
        common["rollout"]["vllm"].pop(key, None)
    return common


def prepare_pair(root: Path, native: Path, unified: Path) -> None:
    """Reject accidental differences before allocating any devices."""
    configs = {"A": _recipe(native, "native"), "B": _recipe(unified, "unified")}
    left, right = map(_common, configs.values())
    if left != right:
        drift = sorted(key for key in left.keys() | right.keys() if left.get(key) != right.get(key))
        raise ValueError(f"A/B config mismatch in {drift}")
    for steps in (2, _STEPS):
        for name, config in configs.items():
            folder = root / f"{name}{steps}"
            folder.mkdir()
            config["train"]["max_steps"] = steps
            config["train"]["checkpoint"]["output_dir"] = str(folder / "ckpt")
            (folder / "run.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print("PASS paired configs, Native host Engram and Unified device Engram")


def _check_audit(path: Path) -> None:
    report = json.loads(path.read_text(encoding="utf-8"))
    if not (report["passed"] and report["audit_actions"] and report["completed_steps"] == len(report["checks"]) == 2):
        raise ValueError("Missing two-step action audit")
    for version, check in enumerate(report["checks"]):
        if not (check["step"] == version + 1 and check["sampled_version"] == version
                and check["audited_actions"] == check["log_probs_valid_tokens"] == _ACTIONS
                and check["bit_mismatches"] == 0):
            raise ValueError(f"Invalid Unified action audit: {check}")


def _observations(path: Path, steps: int, native: bool) -> tuple[list, list]:
    samples, times, retained = {}, [], set()
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if "UVA2 verified" in line:
                raise ValueError("Remove the per-wake UVA diagnostic overlay")
            retained.update(re.findall(r"retained Engram UVA pointer tables=[1-9]\d* pid=(\d+)", line))
            for rank, step, index in re.findall(r"rank=(\d+) step=(\d+) sample_index=(\d+)", line):
                key = (int(step), int(rank))
                if samples.setdefault(key, int(index)) != int(index):
                    raise ValueError(f"Conflicting sample index at {key}")
            if "timing_s/step=" in line and re.search(r"\bstep=\d+ \| ", line):
                stamp = re.search(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}", line)
                if stamp:
                    times.append(datetime.strptime(stamp[0], "%Y-%m-%d %H:%M:%S,%f"))
    if native and len(retained) != 8:
        raise ValueError(f"Expected eight Native workers retaining UVA tables, got {len(retained)}")
    if set(samples) != {(step, rank) for step in range(1, steps + 1) for rank in range(8)}:
        raise ValueError("Incomplete sample indices")
    if len(set(samples.values())) != 2 * steps:
        raise ValueError("Expected two distinct new GSM8K prompts per step")
    return [samples[key] for key in sorted(samples)], times


def _throughput(rows: list, times: list) -> dict:
    if len(times) != len(rows):
        raise ValueError("Missing completion timestamps")
    wall = (times[-1] - times[_WARMUP - 1]).total_seconds()
    measured = rows[_WARMUP:]
    tokens = len(measured) * _ACTIONS
    if wall <= 0 or any(row["timing_s/gen"] <= 0 for row in measured):
        raise ValueError("Invalid wall or generation time")
    averages = {key: sum(row[key] for row in measured) / len(measured)
                for key in measured[0] if key.startswith("timing_s/")}
    return dict(measured_steps=len(measured), actions=tokens, wall_s=wall, tokens_s=tokens / wall,
                rollout_tokens_s=_ACTIONS / averages["timing_s/gen"], mean_seconds=averages,
                engine_tokens_s=tokens / sum(row["rollout/generation_seconds"] for row in measured),
                zero_gradient_steps=sum(row["train/gradient_norm"] == 0 for row in measured))


def summarize(folder: Path) -> None:
    """Check both smoke and timed runs, publishing ratios only for a complete matched pair."""
    tag = folder.name
    native, steps = tag.startswith("A"), int(tag[1:])
    log = folder / "train.log"
    rows, _, fallback = read_steps(log, steps, native=native, expected_tokens=_ACTIONS,
                                   extra_metrics=("timing_s/restore_training_state",))
    if fallback:
        raise ValueError(f"Graph fallback: {fallback[:2]}")
    if not native:
        if steps == 2:
            _check_audit(folder / "report.json")
        for row in rows:
            if row["training/rollout_log_probs_diff_max"] != 0 or row["training/rollout_log_probs_diff_mean"] != 0:
                raise ValueError(f"Unified score drift at version {row['policy/version']}")
    samples, times = _observations(log, steps, native)
    inputs = dict(indices=samples, total_tokens=[row["perf/total_num_tokens"] for row in rows])
    result = _throughput(rows, times) if steps == _STEPS else {}
    if not native:
        previous = folder.parent / f"A{steps}" / "summary.json"
        baseline = json.loads(previous.read_text(encoding="utf-8"))
        if baseline["inputs"] != inputs:
            raise ValueError("Prompt selection or workload differs")
        if result:
            ratios = {key: 100 * result[key] / baseline["metrics"][key]
                      for key in ("tokens_s", "rollout_tokens_s", "engine_tokens_s")}
            pair = dict(native=baseline["metrics"], unified=result, retention_percent=ratios)
            (folder.parent / "comparison.json").write_text(json.dumps(pair, indent=2), encoding="utf-8")
            print("Unified / Native throughput (%)", ratios)
    (folder / "summary.json").write_text(json.dumps(dict(inputs=inputs, metrics=result), indent=2), encoding="utf-8")
    print("PASS", tag, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--prepare", nargs=2, type=Path, metavar=("NATIVE", "UNIFIED"))
    args = parser.parse_args()
    if args.prepare:
        prepare_pair(args.folder, *args.prepare)
    else:
        summarize(args.folder)
