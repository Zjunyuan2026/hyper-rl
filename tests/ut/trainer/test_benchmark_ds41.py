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
"""CPU coverage of fixed-work DS4.1 benchmark recipes and acceptance checks."""
import copy
from datetime import datetime, timedelta
import json
from pathlib import Path

import pytest
import yaml

from examples.gsm8k.scripts.benchmark_ds41 import prepare_pair, summarize


def _inputs(root: Path) -> tuple[Path, Path]:
    recipe = Path(__file__).resolve().parents[3] / "examples/gsm8k/configs/deepseek_v41_unified_8npu.yaml"
    config = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    config["model"]["engram_storage"] = "device"
    engine = config["rollout"]["vllm"]
    engine["weight_sync"]["bucket_size_mb"] = 721
    engine["max_num_batched_tokens"] = 129
    unified = root / "unified.yaml"
    unified.write_text(yaml.safe_dump(config), encoding="utf-8")
    config.pop("consistency")
    config["model"].pop("engram_storage")
    engine.update(model_implementation="native", model_path="/native",
                  engram_config={"cpu_offload": True, "dp_shared_memory": True})
    native = root / "native.yaml"
    native.write_text(yaml.safe_dump(config), encoding="utf-8")
    return native, unified


def _write_log(folder: Path) -> None:
    native = folder.name.startswith("A")
    n = int(folder.name[1:])
    rows = [f"retained Engram UVA pointer tables=1 pid={i}" for i in range(8)] if native else []
    for step in range(1, n + 1):
        for rank in range(8):
            rows.append(f"rank={rank} step={step} sample_index={2 * (step - 1) + rank // 4}")
            if native:
                rows.append(f"verified attention sinks=4 version={step} pid={rank} tp_rank=0 checked=8")
        rows.append(f"weight-sync publication complete: strategy=full_gather version={step} stats={{}}")
        elapsed = 60 * min(step, 3) + max(step - 3, 0) * (18 if native else 20)
        when = datetime(2027, 1, 1) + timedelta(seconds=elapsed)
        rows.append(f"{when},123 | INFO | step={step} | policy/version={step}, system/world_size=8, "
                    "perf/total_num_tokens=3000, timing_s/step=20, timing_s/gen=4, timing_s/restore_training_state=2, "
                    "timing_s/old_log_prob=1, timing_s/update_actor=5, timing_s/weight_sync=8, train/optimizer_steps=1, "
                    "train/gradient_norm=0, train/total_loss=0, reward/mean=0, rollout/generated_tokens=2048, "
                    "rollout/sequence_count=16, rollout/generation_seconds=3, training/log_probs_valid_tokens=2048, "
                    "training/rollout_probs_diff_valid=1, training/rollout_log_probs_diff_mean=0, "
                    "training/rollout_log_probs_diff_max=0, weight_sync/streaming_bucket_count=152, "
                    "weight_sync/streaming_acked_buckets=152, weight_sync/streaming_released_buckets=152")
    (folder / "train.log").write_text("\n".join(rows), encoding="utf-8")
    if folder.name == "B2":
        checks = [dict(step=i + 1, sampled_version=i, audited_actions=2048, log_probs_valid_tokens=2048,
                       bit_mismatches=0) for i in range(2)]
        report = dict(passed=True, audit_actions=True, completed_steps=2, checks=checks)
        (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")


def test_paired_benchmark(tmp_path: Path) -> None:
    """Smoke runs and three warmups must not dilute the measured throughput gap."""
    prepare_pair(tmp_path, *_inputs(tmp_path))
    for tag in ("A2", "B2", "A100", "B100"):
        folder = tmp_path / tag
        cfg = yaml.safe_load((folder / "run.yaml").read_text(encoding="utf-8"))
        assert cfg["train"]["max_steps"] == int(tag[1:])
        assert cfg["rollout"]["max_new_tokens"] == 128 and cfg["rollout"]["ignore_eos"]
        assert cfg["data"]["max_train_samples"] == 200
        _write_log(folder)
        summarize(folder)
    result = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert result["retention_percent"]["tokens_s"] == pytest.approx(90)
    assert result["unified"]["actions"] == 97 * 2048
    assert result["native"]["zero_gradient_steps"] == 97


def test_reject_mismatched_workload(tmp_path: Path) -> None:
    native, unified = _inputs(tmp_path)
    cfg = yaml.safe_load(native.read_text(encoding="utf-8"))
    cfg["rollout"]["seed"] += 1
    native.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="config mismatch"):
        prepare_pair(tmp_path, native, unified)
    assert not (tmp_path / "A2").exists()


def test_reject_invalid_audit_and_inputs(tmp_path: Path) -> None:
    prepare_pair(tmp_path, *_inputs(tmp_path))
    _write_log(tmp_path / "A2")
    summarize(tmp_path / "A2")
    folder = tmp_path / "B2"
    _write_log(folder)
    report = folder / "report.json"
    original = json.loads(report.read_text(encoding="utf-8"))
    for key, bad in (("sampled_version", 0), ("bit_mismatches", 1), ("audited_actions", 192)):
        changed = copy.deepcopy(original)
        changed["checks"][1][key] = bad
        report.write_text(json.dumps(changed), encoding="utf-8")
        with pytest.raises(ValueError, match="action audit"):
            summarize(folder)
    report.write_text(json.dumps(original), encoding="utf-8")
    log = folder / "train.log"
    text = log.read_text(encoding="utf-8")
    for old, new in (("sample_index=1", "sample_index=9"), ("diff_max=0", "diff_max=1"),
                     ("acked_buckets=152", "acked_buckets=151"), ("generated_tokens=2048", "generated_tokens=192")):
        log.write_text(text.replace(old, new), encoding="utf-8")
        with pytest.raises(ValueError):
            summarize(folder)
