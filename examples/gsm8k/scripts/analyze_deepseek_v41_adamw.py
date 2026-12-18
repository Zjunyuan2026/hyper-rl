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
"""Attribute one-step CP update errors offline using an existing Engram probe run."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import yaml


_CONFIG = Path(__file__).resolve().parents[1] / "configs/deepseek_v41_tiny_gsm8k_8npu.yaml"
_CASES = ("cp1", "cp2_replay", "cp4_replay")
_BINS = ("flip_small", "flip_large", "other_small", "other_large")


def _run_dir(path: Path) -> Path:
    required = ["engram_comparison.json"] + [
        f"{case}/{file}" for case in _CASES for file in ("parameters/comparison.json", "engram.pt", "summary.json")
    ]
    candidates = [path] if (path / "cp1").exists() else sorted(
        path.glob("cp_consistency_*"), key=lambda p: p.name.rsplit("_", 3)[-3:-1], reverse=True
    )
    for folder in candidates:
        if all((folder / file).is_file() for file in required):
            return folder
    raise ValueError(f"No complete CP_ENGRAM_PROBE run with CP1 and both replay cases under {path}")


def _load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _case(folder: Path, options: dict) -> dict:
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    params = json.loads((folder / "parameters/comparison.json").read_text(encoding="utf-8"))
    probe = _load(folder / "engram.pt")
    metrics = summary["metrics"]
    mode = "capture" if folder.name == "cp1" else "replay"
    if (params["phase"] != "updated" or metrics["optimizer_steps"] != 1
            or summary["routes"]["mode"] != mode or summary["cp"] != int(folder.name[2])):
        raise ValueError(f"Expected a completed single-step {mode} case in {folder}")
    norm = metrics["gradient_norm"]
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError(f"Invalid pre-clip norm in {folder}")
    limit = options["max_grad_norm"]
    clip = min(1.0, limit / (norm + 1e-6)) if limit > 0 else 1.0
    info, sample = summary["engram"], probe["sample"]
    if info["token_id"] != sample["token_id"] or info["hash"] != sample["hash"].tolist():
        raise ValueError(f"Engram sample disagrees with summary in {folder}")
    return dict(folder=folder / "parameters", rows=params["parameters"], clip=clip, summary=summary,
                target=info["target"], sample=sample, gradient=probe["gradient"])


def _step(initial, grad, clip, options):
    # Preserve FP32 rounding on the master weight before measuring the actual delta.
    beta1, beta2 = options["betas"]
    lr = options["lr"]
    grad = grad.float() * clip
    momentum = grad * (1 - beta1)
    variance = torch.zeros_like(grad).addcmul_(grad, grad, value=1 - beta2)
    denominator = variance.sqrt_().div_(math.sqrt(1 - beta2)).add_(options["eps"])
    weight = initial * (1 - lr * options["weight_decay"])
    return weight.addcdiv_(momentum, denominator, value=-lr / (1 - beta1)).sub_(initial)


def _ratio(num, den):
    return num / den if den else None


def _norm_error(actual, expected):
    return abs(actual - expected) / max(expected, 1e-12)


def _token_slice(base, case):
    ref, sample = base["sample"], case["sample"]
    if (base["target"] != case["target"] or sample["token_id"] != ref["token_id"]
            or not torch.equal(sample["hash"], ref["hash"])):
        raise ValueError("Engram target, token or hash differs from CP1")

    def contribution(record):
        # The probe has already divided key_grad by DP * CP.
        return torch.outer(record["key_grad"].float(), record["embedding"].float())

    change = contribution(sample) - contribution(ref)
    size, width = change.shape
    start = case["target"]["hc"] * size
    rows, cols = case["gradient"].shape
    if start < 0 or start + size > rows - size or width != cols or not change.isfinite().all():
        raise ValueError("Invalid HC slice or token contribution for WKV")
    return slice(start, start + size), change


def _energy(value):
    return float(value.double().square().sum())


def _replay(index, base, case, options, token):
    prefix = f"{index:04d}-"
    initial = _load(base["folder"] / (prefix + "initial.pt"))
    ref = _load(base["folder"] / (prefix + "gradient.pt"))
    measured = _load(base["folder"] / (prefix + "delta.pt"))
    grad = case["gradient"] if token else _load(case["folder"] / (prefix + "gradient.pt"))
    row = case["rows"][index]
    if token and not torch.equal(ref, base["gradient"]):
        raise ValueError("CP1 Engram gradient differs from its parameter snapshot")
    if (initial.dtype != torch.float32 or any(x.shape != initial.shape or not x.isfinite().all()
                                             for x in (initial, ref, grad, measured))):
        raise ValueError(f"Expected matching finite snapshots with FP32 master weights for {row['name']}")
    ref_delta = _step(initial, ref, base["clip"], options)
    delta = _step(initial, grad, case["clip"], options)
    diff = delta - measured
    stats = row["updated"]
    errors = {
        "cp1_delta": float((ref_delta - measured).norm()) / max(float(measured.norm()), 1e-12),
        "replay_norm": _norm_error(float(delta.norm()), stats["actual_norm"]),
        "difference_norm": _norm_error(float(diff.norm()), stats["difference_norm"]),
    }
    # Simulation fidelity only. Never substitute these checks for the original CP verdict.
    result = {"name": row["name"], "relative_reconstruction_errors": errors}
    if any(not math.isfinite(error) for error in errors.values()):
        raise ValueError(f"Non-finite AdamW reconstruction for {row['name']}")
    if max(errors.values()) > .005:
        return result
    bins = dict.fromkeys(_BINS, 0.)
    flips = 0
    for left, right, part in zip(*(x.flatten().split(1 << 20) for x in (ref, grad, diff))):
        flip = ((left < 0) & (right > 0)) | ((left > 0) & (right < 0))
        flips += int(flip.sum())
        small = left.abs() < 1e-5
        for key, mask in zip(_BINS, (flip & small, flip & ~small, ~flip & small, ~flip & ~small)):
            bins[key] += _energy(part[mask])
    if flips != row["gradient"]["sign_flips"]:
        raise ValueError(f"Saved gradient sign flips disagree with comparison for {row['name']}")
    result["bins"] = bins
    if token:
        selection, change = token
        corrected = _step(initial[selection], grad[selection].float() - change, case["clip"], options)
        result["token_removed"] = _energy(diff[selection]) - _energy(corrected - measured[selection])
    return result


def _compare(base, case, options, details):
    token = _token_slice(base, case)
    rows = case["rows"]
    if [row["name"] for row in rows] != [row["name"] for row in base["rows"]]:
        raise ValueError("Parameter names or ordering differ from CP1")
    for row, ref in zip(rows, base["rows"]):
        if (not row["initial"]["passed"] or row["initial"]["sha256"] != ref["initial"]["sha256"]
                or not row["gradient"]["finite"] or not row["updated"]["finite"]):
            raise ValueError(f"Initial weight mismatch or non-finite values for {row['name']}")
    energy = sum(row["updated"]["difference_norm"] ** 2 for row in rows)
    baseline = sum(row["updated"]["reference_norm"] ** 2 for row in rows)
    relative = math.sqrt(energy / baseline) if baseline else None
    if relative is None or not math.isclose(relative, case["summary"]["errors"]["updated_relative_l2"]):
        raise ValueError("Global update norm disagrees with summary")
    engram = sum(row["updated"]["difference_norm"] ** 2 for row in rows if ".engram." in row["name"])
    outside = sorted((row for row in rows if ".engram." not in row["name"]),
                     key=lambda row: row["updated"]["difference_norm"], reverse=True)
    measured = {
        "update_relative_l2": relative,
        "sign_flips": sum(row["gradient"]["sign_flips"] for row in rows),
        "flips_ref_ge_1e_5": sum(row["gradient"]["flips_ref_ge_1e_5"] for row in rows),
        "engram_error_fraction": _ratio(engram, energy),
        "relative_l2_excluding_engram_error": math.sqrt(max(0., energy - engram) / baseline),
        "largest_non_engram_error_fractions": {
            row["name"]: _ratio(row["updated"]["difference_norm"] ** 2, energy) for row in outside[:5]
        },
    }
    target = f"model.layers.{case['target']['layer']}.engram.wkv.weight"
    if sum(row["name"] == target for row in rows) != 1:
        raise ValueError(f"Expected exactly one {target}")
    covered = 0.
    bins = dict.fromkeys(_BINS, 0.)
    accepted, rejected, missing = [], [], []
    effect = None
    for index, row in enumerate(rows):
        is_target = row["name"] == target
        if not is_target and not (case["folder"] / f"{index:04d}-gradient.pt").is_file():
            if not row["gradient"]["passed"]:
                missing.append(row["name"])
            continue
        result = _replay(index, base, case, options, token if is_target else None)
        if "bins" not in result:
            rejected.append(result)
            continue
        accepted.append(result)
        covered += row["updated"]["difference_norm"] ** 2
        for key in bins:
            bins[key] += result["bins"][key]
        if is_target:
            removed = result["token_removed"]
            effect = {"removed_error_fraction": _ratio(removed, energy),
                      "residual_update_relative_l2": math.sqrt(max(0., energy - removed) / baseline)}
    estimates = {
        "verified_tensors": len(accepted), "total_tensors": len(rows),
        "measured_error_coverage": _ratio(covered, energy),
        "estimated_fraction_of_total_error": {key: _ratio(value, energy) for key, value in bins.items()}
        if accepted else None,
        "token": effect, "missing_failed_gradients": missing, "rejected": rejected,
    }
    if details:
        estimates["verified"] = accepted
    return {"measured": measured, "simulation": estimates}


def analyze(path: Path, config: Path = _CONFIG, *, details: bool = False) -> dict:
    """Analyze the latest complete probe under a log directory or an explicit run.

    Args:
        path: Run or parent log directory.
        config: GSM8K recipe used to launch the one-step probe.
        details: Include calibration errors and squared-error sums per verified tensor.

    Returns:
        Measured update errors and partial CPU estimates for both replay degrees.
    """
    folder = _run_dir(path)
    options = yaml.safe_load(config.read_text(encoding="utf-8"))["train"]["optimizer"]
    if (options["lr_decay_style"] != "constant" or options["lr_warmup_ratio"] or options["no_decay_params"]
            or not options["fp32_main_params"]):
        raise ValueError("Expected constant LR, no warmup, uniform decay and FP32 main parameters")
    base = _case(folder / "cp1", options)
    result = {"run": str(folder), "target": base["target"], "token_id": base["sample"]["token_id"]}
    for name in _CASES[1:]:
        result[name] = _compare(base, _case(folder / name, options), options, details)
    return result


def main() -> None:
    """Print the read-only CPU analysis as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Probe run or LOG_DIR")
    parser.add_argument("--config", type=Path, default=_CONFIG)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    try:
        report = analyze(args.path, args.config, details=args.details)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
