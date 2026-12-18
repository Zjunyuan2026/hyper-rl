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
"""Observe one logical Engram position in the DS4.1 training route control."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

import torch
import torch.distributed as dist
from torch.overrides import TorchFunctionMode

from hyper_rl.weight_sync.sync import synchronized_call


@dataclass(frozen=True)
class ProbeTarget:
    """Zero-based decoder layer, HC stream, global batch row and input position."""

    layer: int
    hc: int
    row: int
    position: int

    @classmethod
    def parse(cls, value: str) -> "ProbeTarget":
        """Reject negative indices and partial coordinates before allocating the model."""
        fields = value.split(",")
        if len(fields) != 4 or not all(field.isdecimal() for field in fields):
            raise ValueError("CP_ENGRAM_PROBE expects layer,hc,row,position (zero-based)")
        return cls(*map(int, fields))

    @property
    def parameter(self) -> str:
        """Return the logical parameter name used by the gradient comparison."""
        return f"model.layers.{self.layer}.engram.wkv.weight"


def _capture(record, name, tensor, index):
    record[name] = tensor[index].detach().clone()
    if tensor.requires_grad:
        def save_gradient(grad):
            record[name + "_grad"] = grad[index].detach().clone()

        tensor.register_hook(save_gradient)


class _GateValues(TorchFunctionMode):
    """Read the operands of the pinned HP gate on-device, without evaluating a second gate."""

    def __init__(self, record, index):
        super().__init__()
        self.record = record
        self.index = index

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func.__name__ == "abs":
            _capture(self.record, "dot", args[0], self.index)
        elif func.__name__ == "sigmoid":
            _capture(self.record, "signed_root", args[0], self.index)
            _capture(self.record, "gate", result, self.index)
        return result


class EngramProbe:
    """Record the graph that actually backpropagates, including under checkpointing."""

    def __init__(self, target: ProbeTarget, resources: Any, batch: Any, cp: int):
        self.target = target
        dims = resources.parallel_dims
        model = resources.actor.actor_model
        mesh = getattr(model, "unified_cp_mesh", None)
        if (mesh.size() if mesh is not None else 1) != cp:
            raise ValueError("Engram probe requires the Actor CP mesh")
        self.cp_rank = mesh.get_local_rank() if mesh is not None else 0
        self.dp_rank = dims.dp_rank
        self.world = dims.dp_size * cp
        layers = model.model.layers
        self.module = getattr(layers[target.layer], "engram", None) if target.layer < len(layers) else None
        if self.module is None or target.hc >= self.module.hc_mult:
            raise ValueError("CP_ENGRAM_PROBE requires an active Engram layer and a valid HC stream")
        rows, length = batch.sequences.shape
        if target.row >= rows * dims.dp_size or target.position >= length or length % cp:
            raise ValueError("CP_ENGRAM_PROBE row or position is outside the aligned batch")
        dp_owner, row = divmod(target.row, rows)
        cp_owner, self.local = divmod(target.position, length // cp)
        self.owner = (self.dp_rank, self.cp_rank) == (dp_owner, cp_owner)
        self.tokens = batch.sequences.chunk(cp, dim=1)[cp_owner][row]
        self.records = []
        self.current = None
        self.mode = ExitStack()

    def _start(self, module, inputs):
        hidden, ids = inputs[:2]
        # Checkpointing may call the same layer twice. Match the entire local input
        # instead of counting forward calls or shifting by the next-token target.
        if not torch.equal(ids.reshape(-1), self.tokens):
            return
        self.current = {"hidden": hidden[0, self.local, self.target.hc].detach().clone()}
        self.records.append(self.current)

    def _hash(self, module, inputs, output):
        if self.current is not None:
            self.current["hash"] = inputs[0][0, self.local].detach().clone()

    def _projection(self, module, inputs, output):
        if self.current is None:
            return
        size = self.module.hidden_size
        start = self.target.hc * size
        self.current["embedding"] = inputs[0][0, self.local].detach().clone()
        _capture(self.current, "key", output, (0, self.local, slice(start, start + size)))
        self.mode.enter_context(_GateValues(self.current, (0, self.local, self.target.hc)))

    def _end(self, module, inputs, output):
        self.mode.close()
        self.current = None

    @contextmanager
    def observe(self) -> Iterator[None]:
        """Observe the selected rank only, restoring hooks even on early recompute exits."""
        with ExitStack() as stack:
            if self.owner:
                stack.callback(self.mode.close)
                stack.callback(self.module.register_forward_pre_hook(self._start).remove)
                stack.callback(self.module.embed.register_forward_hook(self._hash).remove)
                stack.callback(self.module.wkv.register_forward_hook(self._projection).remove)
                stack.callback(self.module.register_forward_hook(self._end, always_call=True).remove)
            yield

    def _local_sample(self):
        live = [record for record in self.records if "key_grad" in record]
        if len(live) != 1:
            raise RuntimeError(f"Expected one Engram backward for the selected position, got {len(live)}")
        sample = {name: value.cpu() for name, value in live[0].items()}
        for name in ("hidden", "key", "embedding", "hash", "dot", "signed_root", "gate", "key_grad",
                     "dot_grad", "gate_grad"):
            if name not in sample or not bool(torch.isfinite(sample[name]).all()):
                raise RuntimeError(f"Missing or non-finite Engram probe field {name}")
        # Actor scales local losses by DP*CP before HP averages replicated weights.
        for name in sample:
            if name.endswith("_grad"):
                sample[name] = sample[name].float() / self.world
        sample.update(token_id=int(self.tokens[self.local]), local_position=self.local,
                      cp_rank=self.cp_rank, dp_rank=self.dp_rank, clamp=float(self.module.clamp_value))
        return sample

    def collect(self) -> dict:
        """Send a small CPU sample or a coordinated failure to all ranks."""
        local = synchronized_call("Engram probe", lambda: self._local_sample() if self.owner else None)
        samples = [None] * self.world
        dist.all_gather_object(samples, local)
        found = [item for item in samples if item is not None]
        if len(found) != 1:
            raise RuntimeError(f"Expected exactly one Engram probe owner, got {len(found)}")
        return found[0]


def _token_gradient(sample):
    return torch.outer(sample["key_grad"].float(), sample["embedding"].float())


def _effect(energy, removed):
    return {"difference_norm": energy ** .5, "residual_norm": max(0., energy - removed) ** .5,
            "removed_energy_fraction": removed / energy if energy else None}


def probe_report(target: ProbeTarget, sample: dict, gradient: torch.Tensor, base: dict | None,
                 global_norms: dict | None = None) -> dict:
    """Compare the sampled gradient outer product to the synchronized pre-clip WKV gradient."""
    result = {"target": vars(target), "hash": sample["hash"].tolist(),
              **{key: sample[key] for key in ("token_id", "local_position", "cp_rank", "dp_rank", "clamp")},
              **{key: float(sample[key]) for key in ("dot", "signed_root", "gate", "gate_grad", "dot_grad")},
              "clamped": abs(float(sample["dot"])) < sample["clamp"],
              "key_grad_norm": float(sample["key_grad"].norm())}
    result["gate_slope"] = (result["dot_grad"] / result["gate_grad"] if result["gate_grad"] else None)
    if base is None:
        return result
    ref = base["sample"]
    if sample["token_id"] != ref["token_id"] or not torch.equal(sample["hash"], ref["hash"]):
        raise ValueError("Engram probe token or hash does not match CP1")
    for name in ("hidden", "key", "embedding", "key_grad"):
        diff = sample[name].float() - ref[name].float()
        result[name + "_max_abs"] = float(diff.abs().max())
    size = sample["key"].numel()
    start = target.hc * size
    delta = gradient.double() - base["gradient"].double()
    hc = delta[start:start + size]
    token_delta = (_token_gradient(sample) - _token_gradient(ref)).double()
    # Contributions need not be orthogonal. Subtract the actual outer-product
    # difference before measuring energy, retaining the signed cross term.
    energy = hc.square().sum().item()
    removed = energy - (hc - token_delta).square().sum().item()
    result["hc"] = _effect(energy, removed)
    result["key"] = _effect(delta[:-size].square().sum().item(), removed)
    result["wkv"] = _effect(delta.square().sum().item(), removed)
    if global_norms is not None:
        overall = _effect(global_norms["difference_norm"] ** 2, removed)
        overall["relative_l2"] = global_norms["relative_l2"]
        ref_norm = global_norms["reference_norm"]
        overall["residual_relative_l2"] = overall["residual_norm"] / ref_norm if ref_norm else None
        result["all_gradients"] = overall
    return result
