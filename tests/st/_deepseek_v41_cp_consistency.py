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

from contextlib import ExitStack, nullcontext
from dataclasses import replace
from functools import partial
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
from tests.st._deepseek_v41_engram_probe import EngramProbe, ProbeTarget, probe_report
from tests.st._deepseek_v41_route_replay import TrainingRoutes, capture_cp1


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


def _pad_batch(batch, extra=4):
    """Append only masked positions, keeping all valid IDs and shifted targets fixed."""
    changes = {}
    for key in ("sequences", "attention_mask", "action_mask", "advantages", "old_log_probs", "reference_log_probs"):
        value = getattr(batch, key)
        if value is not None:
            changes[key] = torch.nn.functional.pad(value, (0, extra))
    return replace(batch, **changes)


def _traced_forward(resources, batch, length):
    """Record logical tokens from the actual Actor path, restoring CP then DP order."""
    actor = resources.actor
    model = actor.actor_model
    mesh = getattr(model, "unified_cp_mesh", None)
    recorded = {}

    def capture(module, inputs, output, *, name):
        if name.endswith(".hash"):
            value = inputs[0]
        elif name.endswith(".experts"):
            value = output[2]
        else:
            value = output[0] if isinstance(output, tuple) else output
        # HP's router flattens the batch and query dimensions. Micro-batch size is one.
        value = value.detach().reshape(1, value.shape[-2], -1)
        recorded[name].append(value.clone())

    with ExitStack() as stack:
        for i, layer in enumerate(model.model.layers):
            modules = {"attention": layer.self_attn, "experts": layer.mlp.gate, "mlp": layer.mlp}
            if hasattr(layer, "engram"):
                modules["hash"] = layer.engram.embed
            for key, module in modules.items():
                name = f"{i}.{key}"
                recorded[name] = []
                handle = module.register_forward_hook(partial(capture, name=name))
                stack.callback(handle.remove)
        current = _gather(actor.compute_log_probs(batch), resources)

    trace = {}
    for name, rows in recorded.items():
        if len(rows) != batch.sequences.shape[0]:
            raise RuntimeError(f"Missing single-document forward calls for {name}")
        local = torch.cat(rows)
        rows.clear()
        if mesh is not None:
            parts = [torch.empty_like(local) for _ in range(mesh.size())]
            dist.all_gather(parts, local.contiguous(), group=mesh.get_group())
            local = torch.cat(parts, dim=1)
        # CP1 already removed the tail. CP ranks must be joined before trimming.
        full = _gather(local[:, :length].contiguous(), resources)
        # Compare expert sets on CPU. Hash slot order, in contrast, is significant.
        trace[name] = full.sort(dim=-1).values if name.endswith(".experts") else full
    return current, trace


def _positions(delta, valid):
    """Report zero-based query and predicted-token positions for the worst valid value."""
    row, query = divmod(int(delta.masked_fill(~valid, -1).argmax()), delta.shape[1])
    values = delta[valid]
    return {"row": row, "query": query, "target": query + 1, "max_abs": float(values.max()),
            "mae": float(values.mean()), "over_0_2": int((values > .2).sum()),
            "passed": bool(values.mean() <= .01 and values.max() <= .2)}


def _compare_trace(actual, reference, worst):
    """Localize changed hidden rows, Engram lookups and TopK expert sets."""
    result = {}
    for name, expected in reference.items():
        value = actual[name]
        if value.shape != expected.shape:
            raise ValueError(f"Unexpected token layout for {name}: {value.shape} vs {expected.shape}")
        changed = (value != expected).any(dim=-1)
        row, query = worst["row"], worst["query"]
        stats = {"changed_tokens": int(changed.sum()), "changed_at_worst_query": bool(changed[row, query])}
        if changed.any():
            stats["first_row_query"] = changed.nonzero()[0].tolist()
        if value.is_floating_point():
            difference = (value.float() - expected.float()).abs()
            stats.update(max_abs=float(difference.max()), worst_query_abs=float(difference[row, query].max()))
        else:
            stats.update(actual_at_query=value[row, query].tolist(), reference_at_query=expected[row, query].tolist())
        result[name] = stats
    return result


def _fixed_batch(resources, prompts, folder, baseline, length=385, *, uniform=False, compare_padding=False,
                 routes=None):
    source = baseline / "experience.pt"
    first = folder == baseline
    data = (_fixture(prompts, length, uniform=uniform) if first
            else torch.load(source, map_location="cpu", weights_only=True))
    expected = data.pop("log_probs", None)
    dims = resources.parallel_dims
    batch = _experience(data, dims.dp_size, dims.dp_rank, resources.device)
    route_file = baseline / "routes.pt"
    if routes is not None and not first:
        ids = torch.load(route_file, map_location="cpu", weights_only=True)
        if ids.shape[:2] != data["sequences"].shape:
            raise ValueError("CP1 routes must match the global fixture")
        batch = routes.bind(batch, ids.chunk(dims.dp_size)[dims.dp_rank])
    if routes is not None and first:
        scores, local_ids = capture_cp1(resources.actor, batch)
        current = _gather(scores, resources)
        ids = _gather(local_ids, resources)
        if dist.get_rank() == 0:
            torch.save(ids, route_file)
    elif compare_padding:
        current, trace = _traced_forward(resources, batch, length)
        padded, padded_trace = _traced_forward(resources, _pad_batch(batch), length)
    else:
        current = _gather(resources.actor.compute_log_probs(batch), resources)
    if first:
        expected = current
        # A small fixed offset avoids a trivially zero policy loss with centered advantages.
        data["old_log_probs"] = current - .03 * data["advantages"]
        data["reference_log_probs"] = current.clone()
        if dist.get_rank() == 0:
            torch.save(dict(data, log_probs=current), source)
        batch = _experience(data, dims.dp_size, dims.dp_rank, resources.device)
        if routes is not None:
            batch = routes.bind(batch, local_ids.cpu())
    valid = data["action_mask"][:, 1:].bool()
    forward = _positions((current - expected).abs(), valid)
    forward["tokens"] = int(valid.sum())
    if dist.get_rank() == 0:
        torch.save(current, folder / "log_probs.pt")
        if compare_padding:
            tail = _positions((padded[:, :length - 1] - current).abs(), valid)
            details = {"padding": tail, "padded_vs_unpadded": _compare_trace(padded_trace, trace, tail)}
            if first:
                torch.save(trace, baseline / "trace.pt")
            else:
                base = torch.load(baseline / "trace.pt", map_location="cpu", weights_only=True)
                details["vs_cp1"] = _compare_trace(trace, base, forward)
            (folder / "padding.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
            torch.save(padded, folder / "padded_log_probs.pt")
            forward["padding"] = tail
    return batch, forward


class _Comparison(ParameterGradientComparison):
    """Record all differences before deciding whether the numerical checks passed."""

    probe_parameter = None
    probe_gradient = None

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
        if phase == "gradient" and self.parameters[index][0] == self.probe_parameter:
            self.probe_gradient = value.detach().cpu().clone()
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


def _route_summary(cases):
    """Keep the native verdict and the controlled replay verdict visible side by side."""
    result = {}
    for case in cases[1:]:
        key = f"cp{case['cp']}"
        label = "replay" if case.get("routes", {}).get("mode") == "replay" else "native"
        result.setdefault(key, {})[label] = {
            "passed": case["passed"], "mae": case["forward"]["mae"], "max_abs": case["forward"]["max_abs"],
            "gradient_relative_l2": case["errors"]["gradient_relative_l2"],
            "updated_relative_l2": case["errors"]["updated_relative_l2"],
            "failed_gradients": case["gradient_diagnostics"]["all"]["failed_tensors"],
        }
        if label == "replay":
            result[key][label]["overridden_sets"] = case["routes"]["forward"]["overridden_sets"]
    return result


def main() -> None:
    """Run a single mesh and publish the aggregate verdict after the last control."""
    config_path, output, run = sys.argv[1:]
    coordinates = os.environ.get("CP_ENGRAM_PROBE")
    target = ProbeTarget.parse(coordinates) if coordinates else None
    control = target is not None or os.environ.get("CP_ROUTE_REPLAY", "0") == "1"
    runs = ("1", "2", "4") + (("2_replay", "4_replay") if control else ())
    if target is not None:
        runs = ("1", "2_replay", "4_replay")
    if run not in runs:
        raise ValueError(f"Unexpected CP case {run}, expected one of {runs}")
    cp = int(run.split("_")[0])
    root = Path(output)
    folder, base = root / f"cp{run}", root / "cp1"
    config = load_config(config_path, [])
    prompts = _configure(config, cp)
    length = int(os.environ.get("CP_SEQUENCE_LENGTH", "385"))
    uniform = os.environ.get("CP_NO_PADDING", "0")
    if uniform not in ("0", "1") or (uniform == "1" and length % 4):
        raise ValueError("CP_NO_PADDING must be 0 or 1 and requires a multiple of 4 when enabled")
    paired = os.environ.get("CP_COMPARE_PADDING", "0")
    if paired not in ("0", "1"):
        raise ValueError("CP_COMPARE_PADDING must be 0 or 1")
    compare_padding = paired == "1"
    if control and (uniform != "1" or compare_padding or config["train"]["micro_batch_size"] != 1):
        raise ValueError("CP_ROUTE_REPLAY requires CP_NO_PADDING=1, CP_COMPARE_PADDING=0 and micro_batch_size=1")
    spec = checkpoint_text(config["model"]["weights_path"])
    if compare_padding and (uniform != "1" or spec["num_hidden_layers"] > 4 or length > 512):
        raise ValueError("CP_COMPARE_PADDING requires CP_NO_PADDING=1 and a short (<=512) model test (<=4 layers)")
    limit = spec["max_position_embeddings"] - (4 if compare_padding else 0)
    if not 257 <= length <= limit:
        raise ValueError(f"Expected 257 <= CP_SEQUENCE_LENGTH <= {limit}, got {length}")
    resources = _ActorOnly(config)
    routes = None
    try:
        if control and (cp == 1 or run.endswith("_replay")):
            routes = TrainingRoutes(resources.actor, cp)
        comparison = _Comparison(resources.actor.actor_model, folder, None if cp == 1 else base, resources.device)
        comparison.initial()
        batch, forward = _fixed_batch(resources, prompts, folder, base, length, uniform=uniform == "1",
                                      compare_padding=compare_padding, routes=routes)
        probe = EngramProbe(target, resources, batch, cp) if target is not None else None
        if probe is not None:
            comparison.probe_parameter = target.parameter
        with comparison.observe(), (probe.observe() if probe else nullcontext()):
            metrics = resources.actor.update(batch)
        comparison.finish()
        route_stats = routes.report(resources.device) if routes is not None else None
        sample = probe.collect() if probe is not None else None
        if dist.get_rank() == 0:
            reference = None if cp == 1 else json.loads((base / "summary.json").read_text())
            report = _report(metrics, forward, comparison.rows, reference)
            report.update(cp=cp, dp=resources.parallel_dims.dp_size, sequence_length=length, no_padding=uniform == "1")
            if control:
                report["routes"] = route_stats or {"mode": "native"}
            if probe is not None:
                if comparison.probe_gradient is None:
                    raise RuntimeError(f"Missing synchronized gradient for {target.parameter}")
                ref = None if cp == 1 else torch.load(base / "engram.pt", map_location="cpu", weights_only=True)
                report["engram"] = probe_report(target, sample, comparison.probe_gradient, ref,
                                                report["gradient_diagnostics"].get("all"))
                torch.save({"sample": sample, "gradient": comparison.probe_gradient}, folder / "engram.pt")
            (folder / "summary.json").write_text(json.dumps(report, indent=2))
            print(f"[CP consistency] {report}", flush=True)
        dist.barrier()
        if run == runs[-1]:
            cases = [json.loads((root / f"cp{n}/summary.json").read_text()) for n in runs]
            if dist.get_rank() == 0:
                (root / "summary.json").write_text(json.dumps(cases, indent=2))
                if target is not None:
                    summary = {f"cp{case['cp']}": case["engram"] for case in cases}
                    (root / "engram_comparison.json").write_text(json.dumps(summary, indent=2))
                    print(f"[CP Engram probe] {summary}", flush=True)
                elif control:
                    summary = _route_summary(cases)
                    (root / "route_comparison.json").write_text(json.dumps(summary, indent=2))
                    print(f"[CP route comparison] {summary}", flush=True)
            if not all(case["passed"] for case in cases):
                raise AssertionError(f"CP consistency failed. See {root}/summary.json")
    finally:
        if routes is not None:
            routes.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
