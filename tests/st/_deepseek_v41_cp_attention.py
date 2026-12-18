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
"""Trace the first uncompressed CSA2 layer on fixed, unpadded CP1/2/4 Actor inputs."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from functools import partial
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.overrides import TorchFunctionMode

from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressed_sparse_attention2 import (
    build_sliding_window_indices, reference_sparse_attention,
)
from hyper_rl.config.loader import load_config
from tests.st._deepseek_v41_cp_consistency import _ActorOnly, _Comparison, _configure, _experience, _fixture


_STAGES = ("position", "attention_input", "cos", "sin", "kv_proj", "kv_norm", "kv_rope",
           "q_a_proj", "q_a_norm", "q_b_proj", "q_rope", "kv_received", "sparse_attention",
           "inverse_rope", "o_a_proj", "attention_output")


class _Projection(TorchFunctionMode):
    """Observe the actual grouped projection operands, including functional o_a_proj."""

    def __init__(self, row):
        self.row = row

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if getattr(func, "__name__", None) == "bmm":
            self.row["inverse_rope"] = args[0].transpose(0, 1).flatten(1).detach().clone()
        return result


@contextmanager
def _observe(attention):
    """Scope hooks to one score pass, preserving HP computation and communication order."""
    if attention.compress_ratio:
        raise ValueError("The layer-0 attention probe requires an uncompressed sliding-window layer")
    rows = []
    raw = attention._project_raw_kv
    sparse = attention._run_sparse_attention
    project = attention._project_output

    def begin(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        rows.append({"attention_input": hidden[0].detach().clone(),
                     "position": kwargs["position_ids"].reshape(-1, 1).detach().clone()})

    def save(module, args, output, *, key):
        rows[-1][key] = output[0].detach().clone()

    def capture_raw(hidden, cos, sin):
        result = raw(hidden, cos, sin)
        rows[-1].update(cos=cos[0].detach().clone(), sin=sin[0].detach().clone(),
                        kv_rope=result[0, 0].detach().clone())
        return result

    def capture_sparse(*args, **kwargs):
        query, bank = args[:2]
        rows[-1].update(q_rope=query[0].transpose(0, 1).flatten(1).detach().clone(),
                        kv_received=bank[0, 0].detach().clone(), query_offset=int(args[4]),
                        global_length=int(args[5]), raw_offset=int(args[8]), window=int(attention.sliding_window),
                        fused=bool(attention.use_fused_ops), scale=float(attention.scaling),
                        sinks=attention.sinks.detach().clone())
        result = sparse(*args, **kwargs)
        rows[-1]["sparse_attention"] = result[0].flatten(1).detach().clone()
        return result

    def capture_project(*args, **kwargs):
        with _Projection(rows[-1]):
            return project(*args, **kwargs)

    def grouped(module, inputs):
        rows[-1]["o_a_proj"] = inputs[0][0].detach().clone()

    def finish(module, inputs, output):
        rows[-1]["attention_output"] = output[0][0].detach().clone()

    with ExitStack() as stack:
        stack.callback(attention.register_forward_pre_hook(begin, with_kwargs=True).remove)
        for name in ("q_a_proj", "q_a_norm", "q_b_proj", "kv_proj", "kv_norm"):
            stack.callback(getattr(attention, name).register_forward_hook(partial(save, key=name)).remove)
        stack.callback(attention.o_b_proj.register_forward_pre_hook(grouped).remove)
        stack.callback(attention.register_forward_hook(finish).remove)
        for name, hook in (("_project_raw_kv", capture_raw), ("_run_sparse_attention", capture_sparse),
                           ("_project_output", capture_project)):
            stack.enter_context(patch.object(attention, name, hook))
        yield rows


def _capture(actor, attention, batch):
    with _observe(attention) as rows:
        scores = actor.compute_log_probs(batch).detach().cpu()
    if len(rows) != len(batch.sequences):
        raise ValueError(f"Expected one layer-0 call per document, got {len(rows)} for {len(batch.sequences)}")
    for row in rows:
        missing = set(_STAGES) - row.keys()
        if missing:
            raise ValueError(f"Missing CSA2 observations {sorted(missing)}")
        for key in (*_STAGES, "sinks"):
            row[key] = row[key].cpu()
    return scores, rows


def _row_file(folder, row, rank):
    return folder / f"row-{row}-cp-rank-{rank}.pt"


def _worker(config_path, scratch, cp):
    config = load_config(str(config_path), [])
    prompts = _configure(config, cp)
    length = int(os.environ.get("CP_SEQUENCE_LENGTH", "384"))
    if not 257 <= length <= 512 or length % 4 or config["train"]["micro_batch_size"] != 1:
        raise ValueError("Use a length divisible by four in [257, 512] and micro_batch_size=1")
    resources = _ActorOnly(config)
    try:
        actor, dims = resources.actor, resources.parallel_dims
        model = actor.actor_model
        mesh = getattr(model, "unified_cp_mesh", None)
        if (mesh.size() if mesh is not None else 1) != cp:
            raise ValueError("Actor CP mesh does not match the requested probe")
        rank = mesh.get_local_rank() if mesh is not None else 0
        folder = scratch / f"cp{cp}"
        initial = _Comparison(model, folder, None if cp == 1 else scratch / "cp1", resources.device)
        initial.initial()
        batch = _experience(_fixture(prompts, length, uniform=True), dims.dp_size, dims.dp_rank, resources.device)
        attention = model.model.layers[0].self_attn
        native = actor.compute_log_probs(batch).detach().cpu()
        scores, rows = _capture(actor, attention, batch)
        repeated, again = _capture(actor, attention, batch)
        for local, (row, other) in enumerate(zip(rows, again)):
            row["repeat_changes"] = [key for key in _STAGES if not torch.equal(row[key], other[key])]
            row["scores_repeat"] = torch.equal(scores[local], repeated[local])
            row["scores_native"] = torch.equal(scores[local], native[local])
            row["tokens"] = batch.sequences[local].detach().cpu().clone()
            index = dims.dp_rank * len(rows) + local
            torch.save(row, _row_file(folder, index, rank))
        if dist.get_rank() == 0:
            (folder / "count").write_text(str(4 * prompts), encoding="ascii")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _record(stats, key, actual, expected, row, offset):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(f"{key} shape or dtype mismatch at row {row}, offset {offset}")
    if not actual.isfinite().all() or not expected.isfinite().all():
        raise ValueError(f"Non-finite {key} at row {row}, offset {offset}")
    part = stats.setdefault(key, {"changed": 0, "compared": 0, "max_abs": 0., "first": None, "worst": None})
    part["compared"] += len(actual)
    delta = (actual.float() - expected.float()).abs().flatten(1).amax(1)
    changed = delta != 0
    if changed.any():
        part["changed"] += int(changed.sum())
        first = [row, offset + int(changed.nonzero()[0, 0])]
        if part["first"] is None or first < part["first"]:
            part["first"] = first
        if float(delta.max()) > part["max_abs"]:
            part.update(max_abs=float(delta.max()), worst=[row, offset + int(delta.argmax())])
    return changed


def _read(folder, index, rank):
    return torch.load(_row_file(folder, index, rank), weights_only=True, map_location="cpu")


def _fp32(row, bank, indices):
    """Evaluate selected global queries against a full bank with the pinned HP reference."""
    ids = build_sliding_window_indices(1, len(bank), row["window"], bank.device)[:, indices]
    local = indices - row["query_offset"]
    query = row["q_rope"][local].reshape(1, len(local), -1, bank.shape[-1]).transpose(1, 2)
    result = reference_sparse_attention(query.float(), bank[None, None].float(), ids, row["sinks"].float(),
                                        row["scale"])
    return result[0].flatten(1)


def _spot_check(report, index, row, ref, sent, start, end):
    """Use the same positions for both FP32 evaluations, even when CP boundaries differ."""
    output = row["sparse_attention"]
    expected = ref["sparse_attention"][start:end]
    worst = int((output.float() - expected.float()).abs().amax(1).argmax())
    indices = torch.tensor(sorted({start, end - 1, start + worst}))
    current = _fp32(row, sent, indices)
    base = _fp32(ref, ref["kv_rope"], indices)
    checks = report.setdefault("fp32_samples", {})
    for key, delta in (("cp_vs_own_fp32", output[indices - start].float() - current),
                       ("cp1_vs_own_fp32", expected[indices - start].float() - base),
                       ("fp32_cp_vs_cp1", current - base)):
        if not delta.isfinite().all():
            raise ValueError(f"Non-finite {key} at row {index}")
        stats = checks.setdefault(key, dict(count=0, max_abs=0., worst=None))
        stats["count"] += len(indices)
        errors = delta.abs().amax(1)
        if float(errors.max()) > stats["max_abs"]:
            stats.update(max_abs=float(errors.max()), worst=[index, int(indices[errors.argmax()])])


def _check_row(report, index, ref, shards):
    """Match every received KV against both its actual sender and the CP1 reference."""
    length = len(ref["tokens"])
    size = length // len(shards)
    sent = torch.cat([item["kv_rope"] for item in shards])
    if len(sent) != length:
        raise ValueError("Incomplete sequence of projected KV rows")
    for rank, row in enumerate(shards):
        start = rank * size
        end = start + size
        raw = row["raw_offset"]
        stop = raw + len(row["kv_received"])
        if (row["query_offset"] != start or row["global_length"] != length or row["window"] != ref["window"]
                or not 0 <= raw <= max(0, start - row["window"] + 1) or not end <= stop <= length):
            raise ValueError(f"Invalid query or KV window at row {index}, rank {rank}, CP{len(shards)}")
        if not torch.equal(row["tokens"], ref["tokens"]):
            raise ValueError(f"Input tokens differ from CP1 at row {index}")
        if row["scale"] != ref["scale"] or not torch.equal(row["sinks"], ref["sinks"]):
            raise ValueError(f"Attention scale or sink logits differ from CP1 at row {index}")
        if row["repeat_changes"] or not row["scores_native"] or not row["scores_repeat"]:
            report["unstable"].append(dict(row=index, rank=rank, changes=row["repeat_changes"],
                                            native_equal=row["scores_native"], repeat_equal=row["scores_repeat"]))
        report["fused"] = row["fused"]
        _record(report, "transport", row["kv_received"], sent[raw:stop], index, raw)
        masks = {}
        for key in _STAGES:
            left, right = (raw, stop) if key == "kv_received" else (start, end)
            masks[key] = _record(report["stages"], key, row[key], ref[key][left:right], index, left)
        # A changed key affects all subsequent queries whose causal window includes it.
        prefix = torch.nn.functional.pad(masks["kv_received"].long().cumsum(0), (1, 0))
        ends = torch.arange(start + 1, end + 1)
        affected = prefix[ends - raw] != prefix[(ends - row["window"]).clamp_min(0) - raw]
        same = ~masks["q_rope"] & ~affected
        report["matched_q_kv"] += int(same.sum())
        report["sparse_changes_with_matched_q_kv"] += int((same & masks["sparse_attention"]).sum())
        _spot_check(report, index, row, ref, sent, start, end)


def _analyze(scratch, cp):
    folder = scratch / f"cp{cp}"
    base = scratch / "cp1"
    weights = json.loads((folder / "parameters/comparison.json").read_text(encoding="utf-8"))
    if weights["phase"] != "initial" or not weights["passed"]:
        raise ValueError(f"CP{cp} initial weight validation failed")
    count = int((base / "count").read_text())
    if count <= 0 or count != int((folder / "count").read_text()):
        raise ValueError(f"CP{cp} input counts differ")
    report = dict(stages={}, unstable=[], matched_q_kv=0, sparse_changes_with_matched_q_kv=0)
    for index in range(count):
        ref = _read(base, index, 0)
        shards = [ref] if cp == 1 else [_read(folder, index, rank) for rank in range(cp)]
        _check_row(report, index, ref, shards)
    report["first_difference"] = next((key for key in _STAGES if report["stages"][key]["changed"]), None)
    if report["unstable"]:
        verdict = "repeat_or_instrumentation_mismatch"
    elif report["transport"]["changed"]:
        verdict = "kv_transport_mismatch"
    else:
        verdict = report["first_difference"] or "exact"
    report["diagnosis"] = verdict
    return report


def _summarize(scratch, output):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    results = {}
    for cp in (1, 2, 4):
        report = _analyze(scratch, cp)
        results[f"cp{cp}"] = report
        print(f"[CP attention] CP{cp} diagnosis={report['diagnosis']} unstable={len(report['unstable'])} "
              f"KV_transport_changes={report['transport']['changed']} matched_Q_KV={report['matched_q_kv']} "
              f"sparse_changes_with_matched_Q_KV={report['sparse_changes_with_matched_q_kv']}", flush=True)
        print(f"[CP attention] CP{cp} fused={report['fused']} FP32 samples={report['fp32_samples']}", flush=True)
        for stage, values in report["stages"].items():
            if values["changed"]:
                print(f"[CP attention] CP{cp} {stage} {values}", flush=True)
    path = output / "attention_comparison.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[CP attention] report={path}", flush=True)
    if any(case["unstable"] or case["transport"]["changed"] for case in results.values()):
        raise AssertionError("Repeat, instrumentation or KV transport check failed. See attention_comparison.json")


if __name__ == "__main__":
    config, destination, run = sys.argv[1:]
    cache = Path(config).parent / "attention"
    if run == "report":
        _summarize(cache, Path(destination))
    else:
        _worker(Path(config), cache, int(run))
