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
"""One deterministic GRPO update per DS4.1 mesh, without a rollout engine."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist

from hyper_rl.config.deepseek_v41 import checkpoint_text
from hyper_rl.config.loader import load_config
from hyper_rl.data.contracts import ExperienceBatch
from hyper_rl.trainer.build import _TrainerBuilder
from tests.st._context_parallel_gradients import ParameterGradientComparison, _errors


class _ActorOnly(_TrainerBuilder):
    """Keep the production mesh, model and optimizer construction, skipping sampling."""

    def _build_runtime(self):
        self._build_models_and_optimizers()


def _configure(config, cp):
    train = config["train"]
    mesh = train["accelerator"]
    world = mesh["dp_shard"]
    if (mesh["cp"] != 1 or mesh["tp"] != 1 or mesh["ep"] != 1 or cp not in (1, 2, 4)
            or world % cp or train["policy_update_epochs"] != 1 or config["rollout"]["num_return_sequences"] != 4):
        raise ValueError("Expected the CP1/TP1/EP1 four-response recipe with one update epoch")
    prompts = train["prompt_batch_size"] * world
    mesh.update(cp=cp, dp_shard=world // cp)
    train.update(prompt_batch_size=prompts // mesh["dp_shard"],
                 response_mini_batch_size=4 * prompts // mesh["dp_shard"])
    return prompts


def _fixture(prompts, length=385, *, uniform=False):
    """Generate four completions per shared prefix, including odd lengths and CP boundaries."""
    prefix = length - 256
    if prefix < 1:
        raise ValueError("CP_SEQUENCE_LENGTH must leave room for a prompt and 256 response tokens")
    gen = torch.Generator().manual_seed(517)
    ids = torch.randint(32, 4096, (prompts, 4, length), generator=gen)
    ids[:, :, :prefix] = ids[:, :1, :prefix].clone()
    ids = ids.flatten(0, 1)
    positions = torch.arange(ids.shape[1])
    lengths = torch.full((prompts * 4,), length)
    if not uniform:
        lengths -= torch.arange(prompts).repeat_interleave(4) % 7
    mask = positions < lengths[:, None]
    rewards = torch.arange(4, dtype=torch.float32).repeat(prompts)
    advantages = (rewards - 1.5) / torch.arange(4, dtype=torch.float32).std()
    return dict(sequences=ids.masked_fill(~mask, 0), attention_mask=mask.long(),
                action_mask=(mask & (positions >= prefix)).long(), rewards=rewards,
                advantages=advantages[:, None].expand(-1, length - 1).clone())


def _experience(data, dp, rank, device):
    count = len(data["rewards"]) // dp
    rows = slice(rank * count, (rank + 1) * count)
    fields = {name: value[rows].to(device) for name, value in data.items()}
    fields.setdefault("old_log_probs", None)
    return ExperienceBatch(trajectories=(), responses=("",) * count, generation_seconds=0., **fields)


def _gather(local, resources):
    """Reassemble global samples in DP order, retaining one copy per CP group."""
    dims = resources.parallel_dims
    if dims.dp_size == 1:
        return local.cpu()
    parts = [torch.empty_like(local) for _ in range(dims.dp_size)]
    dist.all_gather(parts, local.contiguous(), group=resources._dp_group_info.group)
    return torch.cat(parts).cpu()


def _fixed_batch(resources, prompts, folder, baseline, length=385, *, uniform=False):
    source = baseline / "experience.pt"
    first = folder == baseline
    data = (_fixture(prompts, length, uniform=uniform) if first
            else torch.load(source, map_location="cpu", weights_only=True))
    expected = data.pop("log_probs", None)
    dims = resources.parallel_dims
    batch = _experience(data, dims.dp_size, dims.dp_rank, resources.device)
    current = _gather(resources.actor.compute_log_probs(batch), resources)
    if first:
        expected = current
        # A small fixed offset avoids a trivially zero policy loss with centered advantages.
        data["old_log_probs"] = current - .03 * data["advantages"]
        data["reference_log_probs"] = current.clone()
        if dist.get_rank() == 0:
            torch.save(dict(data, log_probs=current), source)
        batch = _experience(data, dims.dp_size, dims.dp_rank, resources.device)
    valid = data["action_mask"][:, 1:].bool()
    delta = (current[valid] - expected[valid]).abs()
    forward = {"mae": delta.mean().item(), "max_abs": delta.max().item(), "tokens": int(valid.sum()),
               "passed": bool(delta.mean() <= .01 and delta.max() <= .2)}
    if dist.get_rank() == 0:
        torch.save(current, folder / "log_probs.pt")
    return batch, forward


class _Comparison(ParameterGradientComparison):
    """Record all differences before deciding whether the numerical checks passed."""

    def _compare_gradient(self, index, value, expected):
        result = super()._compare_gradient(index, value, expected)
        # Include passing tensors too. Bound scratch memory for large embeddings.
        flips = strong = 0
        for actual, ref in zip(value.flatten().split(1 << 20), expected.flatten().split(1 << 20)):
            changed = ((actual < 0) & (ref > 0)) | ((actual > 0) & (ref < 0))
            flips += int(changed.sum())
            strong += int((changed & (ref.abs() >= 1e-5)).sum())
        result.update(elements=value.numel(), sign_flips=flips, flips_ref_ge_1e_5=strong)
        return result

    def _check(self, phase):
        if phase == "initial":
            super()._check(phase)
        elif self.rank == 0:
            (self.output / "comparison.json").write_text(json.dumps({
                "phase": phase, "parameters": self.rows,
                "all_tensors_within_tolerance": all(row[p].get("passed", row[p]["finite"]) for row in self.rows
                                                    for p in ("initial", "gradient", "updated") if p in row),
            }, indent=2), encoding="utf-8")

    def _evaluate(self, index, phase, value):
        if phase != "updated":
            return super()._evaluate(index, phase, value)
        # Compare actual updates. Relative error on the final weights can hide a skipped step.
        base = self.reference or self.output
        initial = torch.load(base / f"{index:04d}-initial.pt", map_location="cpu", weights_only=True)
        delta = value.float() - initial.float()
        path = f"{index:04d}-delta.pt"
        if self.reference is None:
            torch.save(delta, self.output / path)
            return {"finite": bool(delta.isfinite().all()), "actual_norm": float(delta.norm())}
        expected = torch.load(base / path, map_location="cpu", weights_only=True)
        return _errors(delta, expected)

    def initial(self):
        """Compare FP32 master weights when available, preserving the existing clip hook."""
        self.parameters = [(name, getattr(param, "main_param", param)) for name, param in self.parameters]
        super().initial()


def _gradient_diagnostics(rows):
    """Separate scale changes from rotation using complete logical gradient norms."""
    groups = {}
    for row in rows:
        name = row["name"]
        module = next((key for key in ("indexer", "engram", "compressor", "mlp") if f".{key}." in name), "other")
        for group in ("all", module):
            groups.setdefault(group, []).append(row["gradient"])
    report = {}
    for group, parts in groups.items():
        ref, actual, diff = (math.hypot(*(part[key] for part in parts))
                             for key in ("reference_norm", "actual_norm", "difference_norm"))
        dot = (actual ** 2 + ref ** 2 - diff ** 2) / 2
        report[group] = {
            "reference_norm": ref, "actual_norm": actual, "difference_norm": diff,
            "norm_ratio": actual / ref if ref else None,
            "relative_l2": diff / ref if ref else None,
            "cosine": max(-1., min(1., dot / (actual * ref))) if actual and ref else None,
            "failed_tensors": sum(not part["passed"] for part in parts),
            **{key: sum(part[key] for part in parts) for key in ("elements", "sign_flips", "flips_ref_ge_1e_5")},
        }
    return report


def _report(metrics, forward, rows, reference):
    values = {key: getattr(metrics, key) for key in
              ("policy_loss", "kl_loss", "total_loss", "gradient_norm", "valid_tokens", "optimizer_steps")}
    update_norm = math.hypot(*(row["updated"]["actual_norm"] for row in rows))
    checks = {"forward": forward["passed"], "one_step": values["optimizer_steps"] == 1,
              "tokens": values["valid_tokens"] == forward["tokens"],
              "finite": all(math.isfinite(v) for v in values.values()) and math.isfinite(update_norm),
              "nonzero": values["gradient_norm"] > 0 and update_norm > 0}
    errors, worst = {}, {}
    if reference is not None:
        for key in ("total_loss", "policy_loss", "kl_loss", "gradient_norm"):
            errors[key] = abs(values[key] - reference["metrics"][key])
            checks[key] = math.isclose(values[key], reference["metrics"][key], rel_tol=.02,
                                       abs_tol=1e-7 if key == "gradient_norm" else 1e-4)
        for phase in ("gradient", "updated"):
            diff = math.hypot(*(row[phase]["difference_norm"] for row in rows))
            norm = math.hypot(*(row[phase]["reference_norm"] for row in rows))
            errors[phase + "_relative_l2"] = diff / max(norm, 1e-12)
            checks[phase] = diff <= .02 * norm + 1e-7
            worst[phase] = [row["name"] for row in sorted(
                rows, key=lambda row: row[phase]["difference_norm"], reverse=True
            ) if not row[phase]["passed"]][:5]
        checks["per_parameter_gradient"] = not worst["gradient"]
    return {"passed": all(checks.values()), "checks": checks, "metrics": values, "forward": forward,
            "gradient_diagnostics": _gradient_diagnostics(rows) if reference is not None else {},
            "update_norm": update_norm, "errors": errors, "largest_mismatches": worst}


def main() -> None:
    """Run a single mesh and let CP4 publish the aggregate verdict."""
    config_path, output, degree = sys.argv[1:]
    cp = int(degree)
    root = Path(output)
    folder, base = root / f"cp{cp}", root / "cp1"
    config = load_config(config_path, [])
    prompts = _configure(config, cp)
    length = int(os.environ.get("CP_SEQUENCE_LENGTH", "385"))
    uniform = os.environ.get("CP_NO_PADDING", "0")
    if uniform not in ("0", "1") or (uniform == "1" and length % 4):
        raise ValueError("CP_NO_PADDING must be 0 or 1 and requires a multiple of 4 when enabled")
    limit = checkpoint_text(config["model"]["weights_path"])["max_position_embeddings"]
    if not 257 <= length <= limit:
        raise ValueError(f"Expected 257 <= CP_SEQUENCE_LENGTH <= {limit}, got {length}")
    resources = _ActorOnly(config)
    try:
        comparison = _Comparison(resources.actor.actor_model, folder, None if cp == 1 else base, resources.device)
        comparison.initial()
        batch, forward = _fixed_batch(resources, prompts, folder, base, length, uniform=uniform == "1")
        with comparison.observe():
            metrics = resources.actor.update(batch)
        comparison.finish()
        if dist.get_rank() == 0:
            reference = None if cp == 1 else json.loads((base / "summary.json").read_text())
            report = _report(metrics, forward, comparison.rows, reference)
            report.update(cp=cp, dp=resources.parallel_dims.dp_size, sequence_length=length, no_padding=uniform == "1")
            (folder / "summary.json").write_text(json.dumps(report, indent=2))
            print(f"[CP consistency] {report}", flush=True)
        dist.barrier()
        if cp == 4:
            cases = [json.loads((root / f"cp{n}/summary.json").read_text()) for n in (1, 2, 4)]
            if dist.get_rank() == 0:
                (root / "summary.json").write_text(json.dumps(cases, indent=2))
            if not all(case["passed"] for case in cases):
                raise AssertionError(f"CP consistency failed. See {root}/summary.json")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
