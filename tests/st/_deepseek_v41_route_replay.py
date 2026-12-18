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
"""Training-only DS4.1 control for the fixed, unpadded CP consistency fixture."""
from contextlib import ExitStack
from dataclasses import replace
from functools import partial

import torch
import torch.distributed as dist

from hyper_rl.data.contracts import RouterTrace
from hyper_rl.workers.adapters.router_replay import RouterReplay


def capture_cp1(actor, batch):
    """Keep HP's original slot order at every prompt and response input position."""
    layers = actor.actor_model.model.layers
    rows = [[] for _ in layers]

    def record(module, inputs, output, *, layer):
        rows[layer].append(output[2].detach().clone())

    with ExitStack() as stack:
        for index, block in enumerate(layers):
            handle = block.mlp.gate.register_forward_hook(partial(record, layer=index))
            stack.callback(handle.remove)
        current = actor.compute_log_probs(batch)
    if any(len(items) != len(batch.sequences) for items in rows):
        raise RuntimeError("Expected one CP1 router call per layer per document")
    ids = torch.stack([torch.stack(items) for items in rows], dim=2)
    if ids.ndim != 4 or ids.shape[:2] != batch.sequences.shape:
        raise ValueError("CP1 router IDs must cover every unshifted input token")
    return current, ids


def _replay_weights(gate, inputs, kwargs, logits, indices):
    # The optional DS4.1 backend requires the model-specific Transformers installation.
    from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import (  # pylint: disable=C0415
        _apply_router_training_state, _router_scores,
    )

    # Correction bias affects selection only. Keep the current graph through the
    # unbiased scores and attach HP's backward load counters to the replayed IDs.
    scores = _router_scores(logits, gate.scoring_func)
    weights = scores.gather(1, indices.long())
    if gate.top_k > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return _apply_router_training_state(
        gate, inputs[0], scores, weights * gate.routed_scaling_factor, indices,
        kwargs.get("image_mask"), kwargs.get("token_mask"), kwargs.get("sequence_partition_groups", ()),
        kwargs.get("sequence_ids"), kwargs.get("num_sequences"),
    )


class TrainingRoutes:
    """Verify CP1's native training routes or bind CP1 selections on another mesh."""

    def __init__(self, actor, cp):
        self.actor = actor
        self.gates = [layer.mlp.gate for layer in actor.actor_model.model.layers]
        gate = self.gates[0]
        self.controller = RouterReplay(tuple(range(len(self.gates))), gate.num_experts, gate.top_k)
        mesh = getattr(actor.actor_model, "unified_cp_mesh", None)
        if (mesh.size() if mesh is not None else 1) != cp:
            raise ValueError("Router replay requires the actual Actor CP mesh")
        self.cp = cp
        self.rank = mesh.get_local_rank() if mesh is not None else 0
        self.counts = {"forward": [], "training": []}
        self.calls = {phase: [0] * len(self.gates) for phase in self.counts}
        self.overrides = []

    def bind(self, batch, ids):
        """Bind DP-local rows in original sequence coordinates before Actor slicing."""
        if self.actor.router_replay is not None or not bool(batch.attention_mask.all()):
            raise ValueError("CP route control requires an unpadded Actor without rollout replay")
        if ids.shape[:2] != batch.sequences.shape or ids.shape[1] % self.cp:
            raise ValueError("Route rows must match the local DP batch and divide evenly over CP")
        mask = batch.attention_mask.cpu().bool()
        traces = tuple(RouterTrace(row, valid, self.controller.layer_ids) for row, valid in zip(ids, mask))
        self.rows = len(traces)
        self.actor.router_replay = self.controller
        for layer, gate in enumerate(self.gates):
            if self.cp > 1:
                self.controller.add_hook(gate.register_forward_hook(partial(self._force, layer), with_kwargs=True))
            self.controller.add_hook(gate.register_forward_hook(partial(self._audit, layer)))
        return replace(batch, router_traces=traces)

    def _local_ids(self, layer, native):
        targets = self.controller.layer_targets(layer)
        if targets is None:
            raise RuntimeError("DS4.1 route hook ran outside the Actor micro-batch scope")
        ids = targets[0].chunk(self.cp, dim=0)[self.rank]
        if ids.shape != native.shape:
            raise ValueError(f"Layer {layer} CP route shape {ids.shape} differs from gate shape {native.shape}")
        return ids.to(dtype=native.dtype).contiguous()

    def _force(self, layer, gate, inputs, kwargs, output):
        logits, native_weights, native_ids = output
        ids = self._local_ids(layer, native_ids)
        if not gate.training:
            # Count changed sets once in the score pass, without counting slot permutations.
            matches = (native_ids.unsqueeze(2) == ids.unsqueeze(1)).any(dim=2)
            self.overrides.append((~matches.all(dim=1)).sum())
        weights = _replay_weights(gate, inputs, kwargs, logits, ids)
        return logits, weights.to(native_weights.dtype), ids

    def _audit(self, layer, gate, inputs, output):
        # Inspect the actual gate output after the optional replay hook, including recomputations.
        actual = output[2]
        expected = self._local_ids(layer, actual)
        phase = "training" if gate.training else "forward"
        self.calls[phase][layer] += 1
        self.counts[phase].append((actual != expected).any(dim=-1).sum())

    def report(self, device):
        """Reject missing coverage or an effective dispatch different from CP1."""
        result = {"mode": "capture" if self.cp == 1 else "replay"}
        for phase in (("training",) if self.cp == 1 else ("forward", "training")):
            calls = self.calls[phase]
            missing = int(any(count < self.rows for count in calls))
            totals = torch.tensor([missing, sum(calls), 0], device=device, dtype=torch.int64)
            if self.counts[phase]:
                totals[2] = torch.stack(self.counts[phase]).sum()
            dist.all_reduce(totals)
            incomplete, calls_total, mismatches = totals.tolist()
            if incomplete or mismatches:
                raise RuntimeError(f"Invalid {phase} route control: incomplete ranks={incomplete}, "
                                   f"mismatched token-layer positions={mismatches}")
            result[phase] = {"gate_calls": calls_total, "mismatched_positions": mismatches}
        if self.cp > 1:
            changed = torch.stack(self.overrides).sum().reshape(1)
            dist.all_reduce(changed)
            result["forward"]["overridden_sets"] = int(changed.item())
        return result

    def close(self):
        """Restore the original Actor even when a distributed test fails."""
        self.controller.remove()
        if self.actor.router_replay is self.controller:
            self.actor.router_replay = None
