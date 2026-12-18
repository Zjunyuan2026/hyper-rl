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
"""CPU regression for the fixed DS4.1 batch and comparison verdict."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from hyper_rl.algorithm import build_algorithm
from hyper_rl.workers.actor import Actor
from hyper_rl.workers.engine import optimizer
from tests.st import _deepseek_v41_cp_consistency as check


@pytest.mark.parametrize("cp", [1, 2, 4])
def test_global_rows(cp):
    """DP regrouping must leave all valid tokens and per-row targets unchanged."""
    config = {"train": {"accelerator": {"cp": 1, "tp": 1, "ep": 1, "dp_shard": 8},
                        "prompt_batch_size": 1, "policy_update_epochs": 1},
              "rollout": {"num_return_sequences": 4}}
    prompts = check._configure(config, cp)
    assert prompts == 8
    assert config["train"]["response_mini_batch_size"] == 4 * cp
    data = check._fixture(prompts)
    dp = config["train"]["accelerator"]["dp_shard"]
    batches = [check._experience(data, dp, rank, "cpu") for rank in range(dp)]
    for name, value in data.items():
        assert torch.equal(torch.cat([getattr(b, name) for b in batches]), value)
    assert data["action_mask"][:, 1:].sum() == 8108


def test_long_context_fixture():
    """Changing context length keeps the completions and valid-token counts aligned."""
    long = check._fixture(8, 4097)
    prefix = 4097 - 256
    assert long["advantages"].shape == (32, 4096)
    assert long["action_mask"].sum() == 8108
    assert not long["action_mask"][:, :prefix].any()
    assert torch.equal(long["sequences"][:4, :prefix], long["sequences"][:1, :prefix].expand(4, -1))
    with pytest.raises(ValueError, match="CP_SEQUENCE_LENGTH"):
        check._fixture(8, 256)
    aligned = check._fixture(8, 384, uniform=True)
    assert aligned["attention_mask"].all()
    assert aligned["action_mask"].sum() == 32 * 256


def test_diagnostics_include_passing_and_failing_tensors():
    """A coherent scale change and a sign inversion have different signatures."""
    comparison = object.__new__(check._Comparison)
    comparison.rows = [{"name": "a.indexer.weight"}, {"name": "b.engram.weight"}]
    for index, ratio in enumerate((2., -1.)):
        ref = torch.tensor([1., -1e-8, 0.])
        comparison.rows[index]["gradient"] = comparison._compare_gradient(index, ratio * ref, ref)
    result = check._gradient_diagnostics(comparison.rows)
    assert result["indexer"]["norm_ratio"] == 2
    assert result["indexer"]["cosine"] == 1
    assert result["engram"]["cosine"] == -1
    assert result["all"]["sign_flips"] == 2
    assert result["all"]["flips_ref_ge_1e_5"] == 1
    assert result["all"]["elements"] == 6


class _Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(8, 4096))

    def forward(self, input_ids, **kwargs):
        return {"logits": self.weight[input_ids % 8]}


def test_fixed_update(tmp_path, monkeypatch):
    """Use real Actor loss and backward, substituting only single-rank CPU operations."""
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda *args, **kwargs: None)
    monkeypatch.setattr(optimizer, "hsdp_sync_stream", lambda: None)
    monkeypatch.setattr(optimizer, "SkipDTensorDispatch", nullcontext)
    monkeypatch.setattr(optimizer, "clip_grad_norm_", torch.nn.utils.clip_grad_norm_)
    base = tmp_path / "cp1"
    reference = None
    for case in ("cp1", "same", "scaled", "skipped"):
        model = _Head()
        if case == "scaled":
            model.weight.register_hook(lambda grad: grad * .5)
        opt = torch.optim.SGD(model.parameters(), lr=0. if case == "skipped" else .01)
        actor = Actor(actor_model=model, micro_batch_size=1, optimizer=opt, response_mini_batch_size=4,
                      device=torch.device("cpu"), algorithm=build_algorithm({
                          "name": "grpo", "loss_aggregation": "token-mean", "kl_type": "low_var_kl",
                      }))
        runtime = SimpleNamespace(parallel_dims=SimpleNamespace(dp_size=1, dp_rank=0), actor=actor, device="cpu")
        folder = tmp_path / case
        comparison = check._Comparison(model, folder, base if reference else None, torch.device("cpu"))
        comparison.initial()
        batch, forward = check._fixed_batch(runtime, 1, folder, base)
        with comparison.observe():
            metrics = actor.update(batch)
        comparison.finish()
        report = check._report(metrics, forward, comparison.rows, reference)
        assert report["passed"] == (case in ("cp1", "same")), report
        if case == "cp1":
            reference = report
        elif case == "scaled":
            assert report["errors"]["gradient_relative_l2"] == pytest.approx(.5)
        elif case == "same":
            assert report["gradient_diagnostics"]["all"]["elements"] == model.weight.numel()
        elif case == "skipped":
            assert not report["checks"]["updated"]
