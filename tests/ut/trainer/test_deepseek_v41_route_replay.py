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
"""CPU checks for training-only CP route capture and replay on HP's DS4.1 gate."""
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41TopKRouter
from hyper_rl.algorithm import build_algorithm
from hyper_rl.workers.actor import Actor
from tests.st import _deepseek_v41_cp_consistency as check
from tests.st._deepseek_v41_route_replay import TrainingRoutes


def _gate(aux=0.):
    config = SimpleNamespace(hidden_size=4, num_local_experts=4, num_experts_per_tok=2,
                             scoring_func="sqrtsoftplus", routed_scaling_factor=1.5,
                             router_aux_loss_coef=aux)
    gate = DeepseekV41TopKRouter(config)
    with torch.no_grad():
        gate.weight.copy_(torch.eye(4))
        gate.bias.copy_(torch.tensor([.04, .03, .02, .01]))
    return gate


def _runtime(cp, rank, dp, row_rank, aux=0.):
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.gate = _gate(aux)
    model.model.layers = torch.nn.ModuleList([layer])
    if cp > 1:
        model.unified_cp_mesh = SimpleNamespace(size=lambda: cp, get_local_rank=lambda: rank)
    algorithm = build_algorithm({"name": "grpo", "loss_aggregation": "token-mean", "kl_type": "low_var_kl"})
    actor = Actor(model, algorithm, micro_batch_size=1,
                  optimizer=torch.optim.SGD(model.parameters(), lr=.001), device=torch.device("cpu"))
    dims = SimpleNamespace(dp_size=dp, dp_rank=row_rank)
    return SimpleNamespace(actor=actor, device="cpu", parallel_dims=dims), layer.mlp.gate


@pytest.mark.parametrize("cp", [2, 4])
def test_training_routes(tmp_path, monkeypatch, cp):
    """Reconstruct CP1 rows after DP regrouping and check every CP shard and checkpoint."""
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    base = tmp_path / "cp1"
    base.mkdir()
    runtime, gate = _runtime(1, 0, 1, 0)

    def hidden(tokens):
        return torch.nn.functional.one_hot(tokens % 4, 4).float()

    def native(tokens, mask, **kwargs):
        return gate(hidden(tokens))[1][:-1, 0].unsqueeze(0)

    runtime.actor.sequence_log_probs = native
    control = TrainingRoutes(runtime.actor, 1)
    batch, _ = check._fixed_batch(runtime, 1, base, base, 260, uniform=True, routes=control)
    ids = torch.load(base / "routes.pt", weights_only=True)
    assert ids.shape == (4, 260, 1, 2)
    for i, row in enumerate(batch.sequences):
        with runtime.actor._router_scope(batch, i, i + 1):
            assert torch.equal(gate(hidden(row[None]))[2], ids[i, :, 0])
    assert control.report("cpu")["training"]["gate_calls"] == 4
    control.close()
    assert not gate._forward_hooks and runtime.actor.router_replay is None

    def gather(local, resources):
        # Only the second DP shard is simulated. The first has identical scores.
        return torch.cat([batch.reference_log_probs[:2], local])

    monkeypatch.setattr(check, "_gather", gather)
    folder = tmp_path / "replay"
    folder.mkdir()
    for rank in range(cp):
        runtime, gate = _runtime(cp, rank, 2, 1)
        with torch.no_grad():
            gate.bias.copy_(torch.tensor([0., 0., 10., 10.]))
        shard = slice(rank * (260 // cp), (rank + 1) * (260 // cp))
        seen = []

        def replay(tokens, mask, **kwargs):
            seen.append(gate(hidden(tokens[:, shard]))[2])
            return torch.zeros((1, 259))

        runtime.actor.sequence_log_probs = replay
        control = TrainingRoutes(runtime.actor, cp)
        local, _ = check._fixed_batch(runtime, 1, folder, base, 260, uniform=True, routes=control)
        expected = ids[2:, shard, 0]
        assert torch.equal(torch.stack(seen), expected)
        for i, row in enumerate(local.sequences):
            state = hidden(row[None, shard]).requires_grad_()
            with runtime.actor._router_scope(local, i, i + 1):
                _, weights, actual = checkpoint(gate, state, use_reentrant=True)
                assert torch.equal(actual, expected[i])
                weights[:, 0].sum().backward()
        assert gate.weight.grad.abs().sum() > 0
        assert torch.equal(gate.tokens_per_expert[0], torch.bincount(expected.flatten(), minlength=4))
        report = control.report("cpu")
        assert report["training"]["gate_calls"] == 4
        assert report["forward"]["overridden_sets"] > 0
        assert report["forward"]["mismatched_positions"] == 0
        control.close()
        assert not gate._forward_hooks and runtime.actor.router_replay is None


@pytest.mark.parametrize("aux", [0., .001])
def test_replay_weight_parity(aux):
    """Unchanged IDs must preserve HP scores, load counts and gradients including auxiliary loss."""
    runtime, gate = _runtime(2, 0, 1, 0, aux)
    state = (torch.arange(520.).view(1, 130, 4) % 11).requires_grad_()
    mask = torch.ones((1, 130), dtype=torch.bool)
    _, native, ids = gate(state, token_mask=mask)
    native[:, 0].sum().backward()
    grad, weight_grad, counts = state.grad.clone(), gate.weight.grad.clone(), gate.tokens_per_expert.clone()
    gate.zero_grad()
    state.grad = None
    gate.tokens_per_expert.zero_()
    data = check._fixture(1, 260, uniform=True)
    batch = check._experience(data, 4, 0, "cpu")
    control = TrainingRoutes(runtime.actor, 2)
    choices = ids[None, :, None].repeat(1, 2, 1, 1)
    batch = control.bind(batch, choices)
    with runtime.actor._router_scope(batch, 0, 1):
        with pytest.raises(ValueError, match="CP route shape"):
            gate(state[:, :8])
    assert control.controller.current is None
    with runtime.actor._router_scope(batch, 0, 1):
        _, weights, actual = checkpoint(gate, state, token_mask=mask, use_reentrant=False)
        weights[:, 0].sum().backward()
    assert torch.equal(actual, ids)
    torch.testing.assert_close(weights, native)
    torch.testing.assert_close(state.grad, grad)
    torch.testing.assert_close(gate.weight.grad, weight_grad)
    assert torch.equal(gate.tokens_per_expert, counts)
    control.close()


def test_native_route_audit_rejects_missing_or_changed_routes(monkeypatch):
    """A bad CP1 baseline must not silently become the replay reference."""
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    runtime, gate = _runtime(1, 0, 1, 0)
    batch = check._experience(check._fixture(1, 260, uniform=True), 4, 0, "cpu")
    control = TrainingRoutes(runtime.actor, 1)
    ids = torch.tensor([2, 3]).expand(1, 260, 1, 2)
    batch = control.bind(batch, ids)
    with pytest.raises(RuntimeError, match="incomplete ranks=1"):
        control.report("cpu")
    with runtime.actor._router_scope(batch, 0, 1):
        gate(torch.zeros(1, 260, 4))
    with pytest.raises(RuntimeError, match="mismatched token-layer positions=260"):
        control.report("cpu")
    control.close()


def test_route_summary_keeps_native_failures():
    """Replay success cannot replace a failing native mesh."""
    cases = [{"cp": 1}]
    for mode in ("native", "replay"):
        for cp in (2, 4):
            cases.append({"cp": cp, "routes": {"mode": mode, "forward": {"overridden_sets": 8}},
                          "passed": mode == "replay",
                          "forward": {"mae": 0., "max_abs": .1},
                          "errors": {"gradient_relative_l2": .01, "updated_relative_l2": .02},
                          "gradient_diagnostics": {"all": {"failed_tensors": int(mode == "native")}}})
    summary = check._route_summary(cases)
    for key in ("cp2", "cp4"):
        assert not summary[key]["native"]["passed"] and summary[key]["replay"]["passed"]
        assert summary[key]["native"]["failed_gradients"] == 1
        assert summary[key]["replay"]["overridden_sets"] == 8
