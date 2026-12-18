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
"""CPU tests using HP CSA2 projections and attention with a simulated left halo."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressed_sparse_attention2 import (
    CompressedSparseAttention2Module, SharedCompressedAttentionState, _apply_v41_rope,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressor import CSA2Compressor
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.cp_compressed_sparse_attention2 import (
    CPCompressedSparseAttention2,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.indexer import CSA2Indexer
from tests.st import _deepseek_v41_cp_attention as probe


def _module(ratio=0):
    block = nn.Module()
    block.config = SimpleNamespace(o_groups=2, qk_rope_head_dim=2, hidden_size=8, head_dim=4, rms_norm_eps=1e-6)
    block.layer_idx = 0
    block.compress_ratio = ratio
    block.num_heads = 2
    block.num_key_value_groups = 1
    block.head_dim = 4
    block.sliding_window = 6
    block.scaling = .5
    block.is_kv_source = block.is_index_source = False
    block.kv_source_layer_idx = block.index_source_layer_idx = block.candidate_source_layer_idx = None
    block.sinks = nn.Parameter(torch.zeros(2))
    block.kv_proj = nn.Linear(8, 4, bias=False)
    block.q_a_proj = nn.Linear(8, 4, bias=False)
    block.q_a_norm = nn.LayerNorm(4)
    block.q_b_proj = nn.Linear(4, 8, bias=False)
    block.kv_norm = nn.LayerNorm(4)
    block.o_a_proj = nn.Linear(4, 8, bias=False)
    block.o_b_proj = nn.Linear(8, 8, bias=False)
    if ratio:
        block.is_kv_source = block.is_index_source = True
        block.kv_source_layer_idx = block.index_source_layer_idx = 0
        block.compressor = CSA2Compressor(block.config, ratio, apply_rope=_apply_v41_rope)
        vars(block.config).update(index_n_heads=2, index_head_dim=4, index_topk=32,
                                  q_lora_rank=4, v41_kv_source_layer_ids=[0])
        block.indexer = CSA2Indexer(config=block.config, compress_ratio=ratio, apply_rope=_apply_v41_rope)
    return block.eval()


@torch.no_grad()
def _sample(module, cp, rank, prefix=False, length=16):
    block = (CompressedSparseAttention2Module if cp == 1 else CPCompressedSparseAttention2)(module)
    hidden = torch.arange(length * 8).float().cos().reshape(1, length, 8).to(module.kv_proj.weight.dtype)
    position = torch.arange(length).view(1, -1)
    angle = position.unsqueeze(-1).float()
    cos, sin = angle.cos(), angle.sin()
    # A full-length projection can round differently even on CPU. Use the actual
    # per-shard projections for the halo, just as the sending ranks would.
    bank = torch.cat([block._project_raw_kv(x, c, s)
                      for x, c, s in zip(hidden.chunk(cp, 1), cos.chunk(cp, 1), sin.chunk(cp, 1))], dim=2)
    size = length // cp
    local = slice(rank * size, (rank + 1) * size)

    def exchange(tensor, axis, route):
        result = bank[:, :, route.global_start:local.stop].clone()
        return SimpleNamespace(wait=lambda: result)

    if cp > 1:
        block.cp_context = SimpleNamespace(size=cp, rank=rank)
        block.exchange_raw = exchange

    if module.compress_ratio:
        chunks = list(zip(hidden.chunk(cp, 1), cos.chunk(cp, 1), sin.chunk(cp, 1)))
        compressed = [block.compressor(x, (c, s)) for x, c, s in chunks]
        main = torch.cat([rotated for _, rotated in compressed], dim=1)
        keys = torch.cat([block.indexer._project_index_key(latent, c, s, None, None)
                          for (latent, _), (_, c, s) in zip(compressed, chunks)], dim=1)
        if prefix:
            main = main[:, :local.stop // module.compress_ratio]
        block.main_kv_comm = "all_to_all_v" if prefix else "all_gather"
        block.exchange_main = lambda *args: SimpleNamespace(wait=lambda: main)
        block.launch_bank = lambda *args: SimpleNamespace(wait=lambda: main)
        if cp > 1:
            block.indexer.prepare_key = lambda *args, **kwargs: keys

    def forward(batch):
        state = SharedCompressedAttentionState()
        rope = cos[:, local], sin[:, local]
        return block(hidden[:, local], position_embeddings={"main": rope, "compress": rope},
                     position_ids=position[:, local], attention_mask=None, shared_attention_state=state)[0]

    expected = forward(None)
    before = block._run_sparse_attention
    actor = SimpleNamespace(compute_log_probs=forward)
    actual, rows = probe._capture(actor, block, SimpleNamespace(sequences=position))
    assert torch.equal(actual, expected)
    assert block._run_sparse_attention == before
    row = rows[0]
    row.update(tokens=position[0], repeat_changes=[], scores_native=True, scores_repeat=True)
    return row


@pytest.fixture
def archive(tmp_path, request):
    """Write traces for all meshes using an actual HP forward and a window larger than a shard."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2)
        ratio, prefix = getattr(request, "param", (0, False))
        module = _module(ratio)
    for cp in (1, 2, 4):
        folder = tmp_path / f"cp{cp}"
        (folder / "parameters").mkdir(parents=True)
        (folder / "count").write_text("1")
        (folder / "parameters/comparison.json").write_text(json.dumps(
            dict(phase="initial", passed=True)))
        for rank in range(cp):
            torch.save(_sample(module, cp, rank, prefix), probe._row_file(folder, 0, rank))
    return tmp_path


@pytest.mark.parametrize("archive", [(0, False), (1, False), (2, False), (1, True), (2, True)], indirect=True)
def test_report(archive):
    """Trace every token once per projection and count duplicate received halo keys separately."""
    probe._summarize(archive, archive)
    result = json.loads((archive / "attention_comparison.json").read_text())
    assert result["cp1"]["diagnosis"] == "exact"
    for cp in (2, 4):
        report = result[f"cp{cp}"]
        assert report["transport"]["changed"] == 0
        assert report["transport"]["compared"] > 16
        assert report["stages"]["q_rope"]["compared"] == 16
        assert report["stages"]["position"]["changed"] == 0
        assert report["stages"]["inverse_rope"]["compared"] == 16
        assert report["stages"]["attention_output"]["max_abs"] < 1e-5
        assert report["fp32_samples"]["cp_vs_own_fp32"]["max_abs"] < 1e-5
        assert report["fp32_samples"]["cp_vs_own_fp32"]["count"] >= 2 * cp
        if report["compress_ratio"]:
            assert report["stages"]["compressed_rope"]["compared"] == 16 // report["compress_ratio"]
            assert report["stages"]["topk"]["compared"] == 16
            assert report["compressed_transport"]["changed"] == 0


@pytest.mark.parametrize("ratio", [1, 2])
def test_bfloat16_compressed_fixture(ratio):
    """Exercise the 384-token probe, including the first incomplete compressed group."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        module = _module(ratio).bfloat16()
    module.sliding_window = 128
    module.indexer.index_topk = 512
    ref = _sample(module, 1, 0, length=384)
    for cp in (2, 4):
        shards = [_sample(module, cp, rank, prefix=True, length=384) for rank in range(cp)]
        report = dict(stages={}, unstable=[], matched_q_kv=0, sparse_changes_with_matched_q_kv=0)
        probe._check_row(report, 0, ref, shards)
        assert report["transport"]["changed"] == report["compressed_transport"]["changed"] == 0
        assert report["stages"]["topk"]["changed"] == 0
        assert report["fp32_samples"]["cp_vs_own_fp32"]["max_abs"] < .05


@pytest.mark.parametrize("archive", [(2, True)], indirect=True)
def test_corrupt_compressed_bank_and_topk(archive):
    """A corrupted received key and a changed selection have distinct diagnoses."""
    folder = archive / "cp2"
    row = probe._read(folder, 0, 1)
    row["compressed_received"][0, 0] += 1.
    torch.save(row, probe._row_file(folder, 0, 1))
    folder = archive / "cp4"
    row = probe._read(folder, 0, 1)
    row["topk"][0, 0] = -1
    torch.save(row, probe._row_file(folder, 0, 1))
    with pytest.raises(AssertionError, match="transport"):
        probe._summarize(archive, archive)
    result = json.loads((archive / "attention_comparison.json").read_text())
    assert result["cp2"]["diagnosis"] == "compressed_kv_transport_mismatch"
    assert result["cp2"]["compressed_transport"]["first"] == [0, 0]
    assert result["cp4"]["compressed_transport"]["changed"] == 0
    assert result["cp4"]["stages"]["topk"]["first"] == [0, 4]
    assert result["cp4"]["matched_q_kv"] < 16
    row["topk"][0, 0] = 2
    torch.save(row, probe._row_file(folder, 0, 1))
    with pytest.raises(ValueError, match="noncausal"):
        probe._analyze(archive, 4)


def test_corrupt_halo_and_repeat(archive):
    """Write the complete report before failing transport and repeat checks."""
    for cp in (2, 4):
        folder = archive / f"cp{cp}"
        item = probe._read(folder, 0, 1)
        if cp == 2:
            item["kv_received"][0, 0] += 1.
        else:
            item["repeat_changes"].append("q_b_proj")
        torch.save(item, probe._row_file(folder, 0, 1))
    with pytest.raises(AssertionError, match="transport"):
        probe._summarize(archive, archive)
    result = json.loads((archive / "attention_comparison.json").read_text())
    assert result["cp2"]["diagnosis"] == "kv_transport_mismatch"
    assert result["cp2"]["transport"]["first"] == [0, 3]
    assert result["cp4"]["diagnosis"] == "repeat_or_instrumentation_mismatch"


def test_matching_operands_and_invalid_offset(archive):
    """Localize a sparse difference and exclude all queries seeing a changed key."""
    folder = archive / "cp1"
    ref = probe._read(folder, 0, 0)
    other = deepcopy(ref)
    other["sparse_attention"][4, 0] += 1.
    other["sparse_attention"][9, 0] += 1.
    other["kv_received"][2, 0] += 1.
    report = dict(stages={}, matched_q_kv=0, sparse_changes_with_matched_q_kv=0)
    probe._check_row(report, 0, ref, [other])
    assert report["matched_q_kv"] == 10
    assert report["sparse_changes_with_matched_q_kv"] == 1
    other["query_offset"] = 1
    with pytest.raises(ValueError, match="Invalid query"):
        probe._check_row(report, 0, ref, [other])


def test_restore_on_exception():
    """A failed forward cannot leave any instrumentation attached to the model."""
    block = CompressedSparseAttention2Module(_module())
    before = block._project_output
    with pytest.raises(RuntimeError, match="abort"):
        with probe._observe(block):
            raise RuntimeError("abort")
    assert block._project_output == before
    assert not block._forward_pre_hooks and not block.o_b_proj._forward_pre_hooks


@torch.no_grad()
def test_worker_to_summary(tmp_path, monkeypatch):
    """Exercise production initial-weight reports, DP row mapping and repeated scoring end to end."""
    monkeypatch.setenv("CP_SEQUENCE_LENGTH", "260")
    config = dict(train=dict(accelerator=dict(cp=1, tp=1, ep=1, dp_shard=4), policy_update_epochs=1,
                             prompt_batch_size=1, micro_batch_size=1), rollout=dict(num_return_sequences=4))
    monkeypatch.setattr(probe, "load_config", lambda *args: deepcopy(config))
    monkeypatch.setattr(probe.dist, "get_rank", lambda: 0)
    for name in ("broadcast", "all_reduce", "barrier", "destroy_process_group"):
        monkeypatch.setattr(probe.dist, name, lambda *args, **kwargs: None)
    module = _module()

    def make_actor(cp, dp_rank, rank):
        layer = (CompressedSparseAttention2Module if cp == 1 else CPCompressedSparseAttention2)(deepcopy(module))
        sender = CompressedSparseAttention2Module(deepcopy(module))
        layer.cp_context = SimpleNamespace(size=cp, rank=rank)
        model = nn.Module()
        model.attention = layer
        model.model = SimpleNamespace(layers=[SimpleNamespace(self_attn=layer)])
        model.unified_cp_mesh = SimpleNamespace(size=lambda: cp, get_local_rank=lambda: rank)

        def score(batch):
            size = 260 // cp
            local = slice(rank * size, (rank + 1) * size)
            position = torch.arange(260).view(1, -1)
            angle = position.unsqueeze(-1).float()
            cos, sin = angle.cos(), angle.sin()
            hidden = (batch.sequences.unsqueeze(-1) + torch.arange(8)).float().sin()
            rows = []
            for sample in hidden.split(1):
                bank = torch.cat([sender._project_raw_kv(x, c, s) for x, c, s in
                                  zip(sample.chunk(cp, 1), cos.chunk(cp, 1), sin.chunk(cp, 1))], dim=2)
                layer.exchange_raw = partial_exchange(bank, local.stop)
                out, _ = layer(sample[:, local], position_embeddings={"main": (cos[:, local], sin[:, local])},
                               position_ids=position[:, local], attention_mask=None,
                               shared_attention_state=SharedCompressedAttentionState())
                rows.append(out)
            return torch.cat(rows)

        actor = SimpleNamespace(actor_model=model, compute_log_probs=score)
        return SimpleNamespace(actor=actor, parallel_dims=SimpleNamespace(dp_rank=dp_rank, dp_size=4 // cp),
                               device=torch.device("cpu"))

    def partial_exchange(bank, end):
        def exchange(tensor, axis, route):
            return SimpleNamespace(wait=lambda: bank[:, :, route.global_start:end])

        return exchange

    for degree in (1, 2, 4):
        for device in range(4):
            resources = make_actor(degree, *divmod(device, degree))
            monkeypatch.setattr(probe, "_ActorOnly", lambda cfg, instance=resources: instance)
            probe._worker("fixture", tmp_path, degree)
    probe._summarize(tmp_path, tmp_path)
    report = json.loads((tmp_path / "attention_comparison.json").read_text())
    for case in report.values():
        assert case["stages"]["attention_input"]["compared"] == 16 * 260
        assert case["transport"]["changed"] == 0
        assert not case["unstable"]
