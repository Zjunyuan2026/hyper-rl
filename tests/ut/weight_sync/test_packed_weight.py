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
"""CPU tests for packed full-gather buckets and DS4.1 expert fragments."""
# pylint: disable=missing-public-docstring

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import hyper_rl.weight_sync.packed_weight as packed_module
from hyper_rl.unified_execution.models.deepseek_v41.rollout import HyperParallelDeepseekV41ForCausalLM
from hyper_rl.unified_execution.ops.moe.routing import ExpertLayout
from hyper_rl.weight_sync.model_adapter import ModelWeightAdapter, expert_weight_slices
from hyper_rl.weight_sync.packed_weight import (
    build_packed_weight_buckets,
    materialize_packed_weight_bucket,
    unpack_packed_weights,
)
from hyper_rl.weight_sync.vllm_worker import _finish_custom_weight_update, _load_packed_weights

from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.core.dtensor.placement_types import Shard


def test_bucket_metadata_reads_local_tensor_without_dtensor_dispatch() -> None:
    """Global shape and local scalar metadata must not dispatch parallel ops."""
    class LocalMetadata:
        """Expose distributed shape metadata with a known local tensor."""
        shape = (8, 4)
        dtype = torch.float32

        @staticmethod
        def to_local() -> torch.Tensor:
            return torch.empty(4, 4)

        @staticmethod
        def element_size() -> int:
            raise AssertionError("element_size must be read from the local tensor")

        @staticmethod
        def is_floating_point() -> bool:
            raise AssertionError("is_floating_point must be read from the local tensor")

    buckets = build_packed_weight_buckets({"weight": LocalMetadata()}, 256)
    assert buckets[0].entries[0].shape == (8, 4)
    assert buckets[0].total_bytes == 128


def test_packed_plan_batches_small_weights_and_isolates_oversized_weight() -> None:
    """Verify bucket boundaries, oversized weights and tied-parameter deduplication."""
    state = {
        "a.weight": torch.arange(2, dtype=torch.float32),
        "b.weight": torch.arange(2, dtype=torch.float32),
        "large.weight": torch.arange(6, dtype=torch.float32),
        "lm_head.weight": torch.arange(2, dtype=torch.float32),
        "position_ids": torch.arange(2, dtype=torch.int64),
    }

    buckets = build_packed_weight_buckets(
        state,
        16,
        skip_names=frozenset(("lm_head.weight",)),
    )

    assert [[entry.name for entry in bucket.entries] for bucket in buckets] == [
        ["a.weight", "b.weight"],
        ["large.weight"],
    ]
    assert [bucket.total_bytes for bucket in buckets] == [16, 24]
    assert buckets[1].total_bytes > 16


def test_only_producer_packs_after_every_rank_materializes_full_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify collective materialization on all ranks and packing only on the producer."""
    calls = []

    class DistributedValue:
        """Record full-tensor materialization on each participating rank."""
        shape = (2,)
        dtype = torch.float32

        @staticmethod
        def element_size() -> int:
            return 4

        def __init__(self, name: str, values: list[float]) -> None:
            self.name = name
            self.values = values

        def to(self, *, device: torch.device, non_blocking: bool) -> "DistributedValue":
            """Accept the device-staging API used by the current gather implementation."""
            del device, non_blocking
            return self

        def full_tensor(self) -> torch.Tensor:
            calls.append(self.name)
            return torch.tensor(self.values)

    state = {
        "a.weight": DistributedValue("a", [1.0, 2.0]),
        "b.weight": DistributedValue("b", [3.0, 4.0]),
    }
    bucket = build_packed_weight_buckets(state, 32)[0]

    monkeypatch.setattr(packed_module.dist, "get_rank", lambda: 1)
    assert materialize_packed_weight_bucket(state, bucket, device=torch.device("cpu")) is None
    assert calls == ["a", "b"]

    calls.clear()
    monkeypatch.setattr(packed_module.dist, "get_rank", lambda: 0)
    packed = materialize_packed_weight_bucket(state, bucket, device=torch.device("cpu"))
    assert calls == ["a", "b"]
    assert packed is not None
    weights = unpack_packed_weights(packed, bucket.worker_metadata())
    assert [name for name, unused_tensor in weights] == ["a.weight", "b.weight"]
    torch.testing.assert_close(weights[0][1], torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(weights[1][1], torch.tensor([3.0, 4.0]))


def test_packed_metadata_rejects_out_of_bounds_parameter() -> None:
    packed = torch.zeros(8, dtype=torch.uint8)
    with pytest.raises(ValueError, match="exceeds its buffer"):
        unpack_packed_weights(
            packed,
            [{
                "name": "weight",
                "dtype_name": "float32",
                "shape": [2],
                "buffer_offset": 4,
                "num_bytes": 8,
            }],
        )


def test_device_staging_preserves_real_dtensor_source_and_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A device conversion changes only the temporary DTensor before gather."""
    monkeypatch.setattr(packed_module.dist, "get_rank", lambda: 0)
    mesh = DeviceMesh("cpu", [0, 1], mesh_dim_names=("dp",), _init_backend=False)
    layout = Layout.from_device_mesh(mesh)([Shard(0)])
    layout.placement_to_tensor_map(2)
    layout.set_tensor_meta((4, 2), (2, 1), torch.float32)
    local = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    source = DTensor.from_local_with_layout(local, layout, shape=(4, 2))
    original_pointer = local.data_ptr()
    original_placements = source.placements
    original_mesh = source.device_mesh
    observed = []

    def full_tensor(staged: DTensor) -> torch.Tensor:
        """Observe the actual converted wrapper without a process group."""
        assert staged is not source
        assert staged.to_local().device.type == "meta"
        assert staged.device_mesh is original_mesh
        assert staged.layout.mesh.device_type == original_mesh.device_type
        assert staged.layout.mesh.to_hash() == original_mesh.to_hash()
        assert staged.layout.mesh.get_coordinate() == original_mesh.get_coordinate()
        assert staged.placements == original_placements
        assert staged.layout is not source.layout
        assert staged.layout.tensor_shape == source.layout.tensor_shape
        observed.append(staged.shape)
        return torch.empty((4, 2), device="meta")

    monkeypatch.setattr(DTensor, "full_tensor", full_tensor)
    state = {"weight": source}
    bucket = build_packed_weight_buckets(state, 64)[0]

    packed = materialize_packed_weight_bucket(state, bucket, device=torch.device("meta"))

    assert observed == [torch.Size((4, 2))]
    assert packed.device.type == "meta"
    assert state["weight"] is source
    assert source.to_local() is local
    assert local.device.type == "cpu"
    assert local.data_ptr() == original_pointer
    assert source.layout is layout
    assert source.device_mesh is original_mesh
    assert source.placements == original_placements
    torch.testing.assert_close(local, torch.arange(4, dtype=torch.float32).reshape(2, 2))


def test_plain_parameter_publication_preserves_storage_and_requires_grad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replicated parameters retain model storage and are copied into the payload."""
    monkeypatch.setattr(packed_module.dist, "get_rank", lambda: 0)
    parameter = torch.nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3).T)
    pointer = parameter.data_ptr()
    state = {"weight": parameter}
    bucket = build_packed_weight_buckets(state, 64)[0]

    packed = materialize_packed_weight_bucket(state, bucket, device=torch.device("cpu"))

    restored = unpack_packed_weights(packed, bucket.worker_metadata())[0][1]
    torch.testing.assert_close(restored, parameter)
    assert parameter.requires_grad
    assert parameter.data_ptr() == pointer
    assert not packed.requires_grad
    restored.zero_()
    torch.testing.assert_close(parameter, torch.arange(6, dtype=torch.float32).reshape(2, 3).T)


_GATE = "model.layers.0.mlp.experts.gate_up_proj"
_DOWN = "model.layers.0.mlp.experts.down_proj"


def test_ds41_192_expert_budget() -> None:
    """Plan the 4L192E FP32 projections without allocating a full training weight."""
    adapter = ModelWeightAdapter(SimpleNamespace(family="deepseek_v41", implementation="unified"))
    state = {
        _GATE: torch.empty(192, 4608, 5120, device="meta", dtype=torch.float32),
        _DOWN: torch.empty(192, 5120, 2304, device="meta", dtype=torch.float32),
    }
    budget = 64 * 2**20
    allowed = adapter.chunkable_experts(state)
    buckets = build_packed_weight_buckets(state, budget, chunkable_experts=allowed)
    assert max(bucket.total_bytes for bucket in buckets) <= budget
    assert all(len(bucket.entries) == 1 for bucket in buckets)
    for name, weight in state.items():
        entries = [bucket.entries[0] for bucket in buckets if bucket.entries[0].name == name]
        assert sum(entry.num_bytes for entry in entries) == weight.numel() * 4
        assert entries[-1].expert_row_start + entries[-1].shape[1] == weight.size(1)
    with pytest.raises(ValueError, match="too small"):
        build_packed_weight_buckets(state, 1024, chunkable_experts=allowed)
    native = ModelWeightAdapter(SimpleNamespace(family="deepseek_v41", implementation="native"))
    assert not native.chunkable_experts(state)
    assert not adapter.native_experts(state)
    shards = {}
    for name, weight in state.items():
        local = weight[:24]
        shards[name] = SimpleNamespace(shape=weight.shape, dtype=weight.dtype, placements=[Shard(0)],
                                       to_local=lambda shard=local: shard)
    groups = build_packed_weight_buckets(shards, budget, native_experts=native.native_experts(shards))
    assert len(groups) == 48
    assert max(group.total_bytes for group in groups) == 720 * 2**20
    assert sum(group.total_bytes for group in groups) == sum(t.numel() * 4 for t in state.values())
    for name in state:
        ids = [i for group in groups for e in group.entries if e.name == name for i in e.native_expert_ids]
        assert sorted(ids) == list(range(192))


@pytest.mark.parametrize("name,rows,width", [(_GATE, 6, 5), (_DOWN, 5, 3)])
def test_native_expert_gather_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                  name: str, rows: int, width: int) -> None:
    """Reconstruct every canonical matrix with a short last block and a nonzero local shard."""
    config = dict(n_routed_experts=24, hidden_size=5, moe_intermediate_size=3)
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    registration = SimpleNamespace(family="deepseek_v41", implementation="native",
                                   model=SimpleNamespace(weights_path=tmp_path))
    adapter = ModelWeightAdapter(registration)
    mesh = DeviceMesh("cpu", list(range(8)), mesh_dim_names=("ep",), _init_backend=False)
    full = torch.arange(24 * rows * width, dtype=torch.float32).reshape(24, rows, width)
    local = full[15:18].clone()
    source = DTensor.from_local(local, mesh, [Shard(0)], shape=full.shape, stride=full.stride())
    state = {name: source}
    budget = 2 * 8 * rows * width * 4
    buckets = build_packed_weight_buckets(state, budget, native_experts=adapter.native_experts(state))
    assert len(buckets) == 2
    seen = {}

    def gather(staged: DTensor) -> torch.Tensor:
        assert staged.placements == source.placements
        assert torch.equal(staged.to_local(), local[start:stop])
        return torch.cat([part[start:stop] for part in full.chunk(8)])

    monkeypatch.setattr(DTensor, "full_tensor", gather)
    monkeypatch.setattr(packed_module.dist, "get_rank", lambda: 0)
    for bucket, (start, stop) in zip(buckets, [(0, 2), (2, 3)], strict=True):
        packed = materialize_packed_weight_bucket(state, bucket, device=torch.device("cpu"))
        metadata = adapter.packed_metadata(bucket.worker_metadata())
        for key, tensor in unpack_packed_weights(packed, metadata):
            assert key not in seen and tensor.dtype == torch.float32
            seen[key] = tensor.clone()
        packed.zero_()
    assert len(seen) == (48 if name == _GATE else 24)
    for i, matrix in enumerate(full):
        prefix = f"model.layers.0.mlp.experts.{i}."
        if name == _GATE:
            assert torch.equal(seen[prefix + "gate_proj.weight"], matrix[:3])
            assert torch.equal(seen[prefix + "up_proj.weight"], matrix[3:])
        else:
            assert torch.equal(seen[prefix + "down_proj.weight"], matrix)
    assert torch.equal(local, full[15:18])
    with pytest.raises(ValueError, match="shape changed"):
        materialize_packed_weight_bucket({name: full}, buckets[0], device=torch.device("cpu"))


@pytest.mark.parametrize("ids", [(0, 0), (2, 1), (-1, 0), (0, 4)])
def test_bad_native_expert_ids(ids: tuple[int, ...]) -> None:
    """Reject overlapping, reordered and out-of-range native projection destinations."""
    config = SimpleNamespace(num_experts=4, hidden_size=5, moe_intermediate_size=3)
    with pytest.raises(ValueError, match="Invalid native expert IDs"):
        expert_weight_slices(_GATE, (2, 6, 5), config, expert_ids=ids)


def test_ds41_dtensor_sliced_before_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both ranks gather only the current rows and retain the original HP layout."""
    mesh = DeviceMesh("cpu", [0, 1], mesh_dim_names=("dp",), _init_backend=False)
    full = torch.arange(60, dtype=torch.float32).reshape(4, 5, 3)
    local = full[:2].clone()
    source = DTensor.from_local(local, mesh, [Shard(0)], shape=full.shape, stride=full.stride())
    layout = source.layout
    state = {_GATE: source}
    buckets = build_packed_weight_buckets(state, 96, chunkable_experts=frozenset(state))
    assert [bucket.total_bytes for bucket in buckets] == [96, 96, 48]

    def gather(staged: DTensor) -> torch.Tensor:
        assert staged.layout is not layout
        assert staged.placements == source.placements
        assert staged.to_local().is_contiguous()
        assert torch.equal(staged.to_local(), expected[:2])
        assert staged.shape == expected.shape
        return expected.contiguous()

    monkeypatch.setattr(DTensor, "full_tensor", gather)
    for index, bucket in enumerate(buckets):
        expected = full[:, index * 2:index * 2 + 2]
        monkeypatch.setattr(packed_module.dist, "get_rank", lambda: 1)
        assert materialize_packed_weight_bucket(state, bucket, device=torch.device("cpu")) is None
        monkeypatch.setattr(packed_module.dist, "get_rank", lambda: 0)
        packed = materialize_packed_weight_bucket(state, bucket, device=torch.device("cpu"))
        restored = unpack_packed_weights(packed, bucket.worker_metadata())[0][1]
        assert torch.equal(restored, expected)
    assert source.layout is layout and source.shape == full.shape
    assert torch.equal(source.to_local(), full[:2])
    with pytest.raises(ValueError, match="shape changed"):
        materialize_packed_weight_bucket({_GATE: torch.empty(4, 6, 3)}, buckets[0], device=torch.device("cpu"))


def _expert_worker(rank: int) -> SimpleNamespace:
    """Build a minimal loaded EP8 replica with one mutable projection."""
    model = HyperParallelDeepseekV41ForCausalLM.__new__(HyperParallelDeepseekV41ForCausalLM)
    torch.nn.Module.__init__(model)
    model.hp = torch.nn.Module()
    model.hp.model = torch.nn.Module()
    layer = torch.nn.Module()
    model.hp.model.layers = torch.nn.ModuleList([layer])
    layer.mlp = torch.nn.Module()
    layer.mlp.experts = torch.nn.Module()
    layer.mlp.experts.down_proj = torch.nn.Parameter(torch.zeros(2, 5, 3, dtype=torch.bfloat16))
    model.ep = ExpertLayout(16, 2, 5, 3, 8, rank)
    model._pending = None
    model._closed = False
    model._loaded = True
    model.incremental = Mock()
    model.verify_numerical_policy = Mock()
    model._refresh = Mock()
    config = SimpleNamespace(architectures=[type(model).__name__])
    return SimpleNamespace(_check_weight_transfer_engine=Mock(), _rl_loaded_policy_version=0,
                           model_runner=SimpleNamespace(get_model=lambda: model),
                           model_config=SimpleNamespace(hf_config=config))


def test_ds41_ep8_chunk_publication(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each EP rank receives the same BF16 bits as whole-weight copy across two updates."""
    monkeypatch.setattr(packed_module.dist, "get_rank", lambda: 0)
    adapter = ModelWeightAdapter(SimpleNamespace(family="deepseek_v41", implementation="unified"))
    source = torch.arange(240, dtype=torch.float32).reshape(16, 5, 3) / 7
    state = {_DOWN: source}
    buckets = build_packed_weight_buckets(state, 384, chunkable_experts=adapter.chunkable_experts(state))
    workers = [_expert_worker(rank) for rank in range(8)]
    for worker in workers:
        model = worker.model_runner.get_model()
        target = model.hp.get_parameter(_DOWN)
        pointer = target.data_ptr()
        for version in (1, 2):
            state[_DOWN] = source * version
            model.begin_weight_update()
            worker._weight_update_active = True
            for index, bucket in enumerate(buckets):
                packed = materialize_packed_weight_bucket(state, bucket, device=torch.device("cpu"))
                metadata = adapter.packed_metadata(bucket.worker_metadata())
                _load_packed_weights(worker, packed, metadata)
                worker._rl_pending_policy_version = version
                if index == 0:
                    with pytest.raises(RuntimeError, match="Incomplete"):
                        _finish_custom_weight_update(worker)
                    assert worker._rl_loaded_policy_version == version - 1
                    assert worker._weight_update_active
                    with pytest.raises(ValueError, match="Out-of-order"):
                        _load_packed_weights(worker, packed, metadata)
                    with pytest.raises(ValueError, match="Out-of-order"):
                        _load_packed_weights(worker, packed, [dict(metadata[0], expert_row_start=3)])
                    with pytest.raises(RuntimeError, match="Incomplete"):
                        model.load_weights(state.items())
                    assert model._refresh.call_count == version - 1
                packed.zero_()
            with pytest.raises(ValueError, match="Unexpected"):
                _load_packed_weights(worker, packed, metadata)
            _finish_custom_weight_update(worker)
            assert worker._rl_loaded_policy_version == version
            assert not worker._weight_update_active
            assert model._refresh.call_count == version
            assert model.hp.get_parameter(_DOWN).data_ptr() == pointer
            expected = model.ep.shard(_DOWN, state[_DOWN]).bfloat16()
            assert torch.equal(target.detach().view(torch.int16), expected.view(torch.int16))


def test_ds41_invalid_fragments_do_not_advance_coverage() -> None:
    """Malformed intervals and dtype changes must not advance the receiver."""
    worker = _expert_worker(0)
    model = worker.model_runner.get_model()
    chunk = torch.ones(16, 2, 3)
    with pytest.raises(ValueError, match="Unexpected"):
        model.load_expert_chunk(_DOWN, chunk, 0)
    model.begin_weight_update()
    model.load_expert_chunk(_DOWN, chunk, 0)
    for invalid in (chunk.bfloat16(), chunk[:8], chunk[:, :0], chunk[:, :, :1], chunk.repeat(1, 2, 1)):
        with pytest.raises(ValueError):
            model.load_expert_chunk(_DOWN, invalid, 2)
    with pytest.raises(ValueError, match="Out-of-order"):
        model.load_expert_chunk(_GATE, chunk, 2)
    assert torch.count_nonzero(model.hp.get_parameter(_DOWN)[:, 2:]) == 0
    model.load_expert_chunk(_DOWN, torch.ones(16, 3, 3), 2)
    model.finish_weight_update()
