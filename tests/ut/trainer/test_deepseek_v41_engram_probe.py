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
"""Check CP diagnostics against HP Engram forward and real autograd on CPU."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from hyper_parallel.components.modules.engram import EngramModule
from tests.st._deepseek_v41_engram_probe import EngramProbe, ProbeTarget, probe_report


def _fixture(cp=2, rank=1, dp_rank=1):
    def mapping(ids, *_):
        return ids.unsqueeze(-1)

    mapping.max_ngram_size = 2
    source = SimpleNamespace(hash_mapping=mapping, embed=nn.Embedding(32, 3),
                             wkv=nn.Linear(3, 12, bias=False), q_weight=nn.Parameter(torch.ones(2, 4)),
                             k_weight=nn.Parameter(torch.ones(2, 4)), layer_id=0, hidden_size=4, hc_mult=2,
                             eps=1.e-6, clamp_value=1.e-6, logical_num_embeddings=32, padded_num_embeddings=32,
                             training=True)
    block = EngramModule(module=source)
    mesh = SimpleNamespace(size=lambda: cp, get_local_rank=lambda: rank)
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(engram=block)]), unified_cp_mesh=mesh)
    resources = SimpleNamespace(actor=SimpleNamespace(actor_model=model),
                                parallel_dims=SimpleNamespace(dp_rank=dp_rank, dp_size=2))
    batch = SimpleNamespace(sequences=torch.arange(16).view(2, 8))
    return block, resources, batch


@pytest.mark.parametrize("cp,rank", [(1, 0), (2, 1), (4, 3)])
@pytest.mark.parametrize("reentrant", [False, True])
def test_live_gate_and_gradient(cp, rank, reentrant, monkeypatch):
    """A hook must preserve outputs, gradients, checkpoint semantics and CP ownership."""
    torch.manual_seed(5)
    block, resources, batch = _fixture(cp, rank)
    target = ProbeTarget.parse("0,1,3,6")
    probe = EngramProbe(target, resources, batch, cp)
    shard = batch.sequences.chunk(cp, dim=1)[rank]
    ids = shard[1:2]
    hidden = torch.randn(1, 8 // cp, 2, 4, requires_grad=True)
    expected = block(hidden, ids)
    expected[0, probe.local, 1].sum().backward()
    grad = block.wkv.weight.grad.clone()
    block.zero_grad()
    with probe.observe():
        block(hidden, shard[:1]).sum().backward()
        block.zero_grad()
        actual = checkpoint(block, hidden, ids, use_reentrant=reentrant)
        actual[0, probe.local, 1].sum().backward()
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    torch.testing.assert_close(block.wkv.weight.grad, grad, rtol=0, atol=0)
    monkeypatch.setattr(torch.distributed, "all_gather_object", lambda dest, item: dest.__setitem__(rank, item))
    sample = probe.collect()
    assert sample["token_id"] == 14 and sample["local_position"] == 6 % (8 // cp)
    assert sample["hash"].tolist() == [14]
    torch.testing.assert_close(sample["hidden"], hidden[0, probe.local, 1])
    torch.testing.assert_close(sample["gate"], sample["signed_root"].sigmoid())
    torch.testing.assert_close(sample["signed_root"], sample["dot"].sign() * sample["dot"].abs().sqrt())
    torch.testing.assert_close(torch.outer(sample["key_grad"], sample["embedding"]), grad[4:8] / (cp * 2))
    assert not block.wkv._forward_hooks and not block._forward_pre_hooks and not block._forward_hooks


@pytest.mark.parametrize("offset,clamped", [(2.5e-7, True), (-1.e-6, False)])
def test_observed_gate_at_clamp(offset, clamped):
    """Read the actual signed-root derivative on both sides of HP's clamp."""
    block, resources, batch = _fixture()
    with torch.no_grad():
        block.embed.weight.fill_(1.)
        block.wkv.weight.zero_()
        block.wkv.weight[4, 0] = 1.
        block.wkv.weight[8:, 0] = 1.
    hidden = torch.zeros(1, 4, 2, 4)
    hidden[..., 1] = 1.
    hidden[..., 0] = offset
    target = ProbeTarget(0, 1, 3, 6)
    probe = EngramProbe(target, resources, batch, 2)
    with probe.observe():
        block(hidden, batch.sequences[1:2, 4:])[0, 2, 1].sum().backward()
    sample = probe._local_sample()
    stats = probe_report(target, sample, block.wkv.weight.grad, None)
    assert stats["clamped"] is clamped
    if clamped:
        assert stats["gate_slope"] == 0.
        assert stats["key_grad_norm"] == 0.
    else:
        gate = stats["gate"]
        assert stats["dot"] < 0
        assert stats["gate_slope"] == pytest.approx(gate * (1. - gate) / (2 * abs(stats["dot"]) ** .5))
        assert stats["key_grad_norm"] > 0.


def test_probe_coordinates_and_cleanup():
    """Invalid or missing samples must not be silently treated as zero gradients."""
    for value in ("0,1,3", "0,-1,3,6", "a,b,c,d"):
        with pytest.raises(ValueError, match="CP_ENGRAM_PROBE"):
            ProbeTarget.parse(value)
    block, resources, batch = _fixture()
    for value in ("1,1,3,6", "0,2,3,6", "0,1,4,6", "0,1,3,8"):
        with pytest.raises(ValueError, match="CP_ENGRAM_PROBE"):
            EngramProbe(ProbeTarget.parse(value), resources, batch, 2)
    probe = EngramProbe(ProbeTarget(0, 1, 3, 6), resources, batch, 2)
    with pytest.raises(RuntimeError, match="Expected one Engram backward"):
        probe._local_sample()
    with pytest.raises(RuntimeError, match="deliberate"):
        with probe.observe():
            raise RuntimeError("deliberate")
    assert not block._forward_hooks and not block.wkv._forward_hooks
    assert not EngramProbe(ProbeTarget(0, 1, 2, 1), resources, batch, 2).owner
    assert not EngramProbe(ProbeTarget(0, 1, 1, 6), resources, batch, 2).owner


def test_token_attribution():
    """The signed change in squared error must account for cross terms."""
    target = ProbeTarget(0, 1, 3, 6)
    sample = dict(hash=torch.tensor([5]), token_id=14, local_position=2, cp_rank=1, dp_rank=1,
                  clamp=1.e-6, dot=1.e-7, signed_root=.001, gate=.50025, gate_grad=2., dot_grad=0.,
                  hidden=torch.ones(2), key=torch.ones(2), embedding=torch.tensor([1., 0.]),
                  key_grad=torch.tensor([3., 0.]))
    grad = torch.zeros(6, 2)
    grad[2, 0], grad[0, 1] = 3., 4.
    base = {"sample": dict(sample, key_grad=torch.zeros(2)), "gradient": torch.zeros_like(grad)}
    norms = {"difference_norm": 6., "reference_norm": 10., "relative_l2": .6}
    stats = probe_report(target, sample, grad, base, norms)
    assert stats["clamped"]
    assert stats["hc"]["removed_energy_fraction"] == 1
    assert stats["wkv"]["removed_energy_fraction"] == pytest.approx(.36)
    assert stats["all_gradients"]["removed_energy_fraction"] == pytest.approx(.25)
    assert stats["all_gradients"]["residual_relative_l2"] == pytest.approx(27 ** .5 / 10)
    grad[2, 0] = -3.
    assert probe_report(target, sample, grad, base)["hc"]["removed_energy_fraction"] == -3
    with pytest.raises(ValueError, match="token or hash"):
        probe_report(target, dict(sample, token_id=20), grad, base)
