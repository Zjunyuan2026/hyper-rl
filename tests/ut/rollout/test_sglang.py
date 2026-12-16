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
"""CPU checks for colocated service transitions and the request owner."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hyper_rl.rollout import sglang
from hyper_rl.rollout.base import GenerationRequest, GenerationSettings
from hyper_rl.weight_sync.sync import PolicySnapshot


@pytest.fixture
def engine(monkeypatch):
    """Avoid a real process group and real weight files."""
    monkeypatch.setattr(sglang.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(sglang.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(sglang, "DiskPublisher", Mock())
    config = {"enable_memory_saver": True, "weight_sync": {}, "tensor_parallel_size": 1,
              "data_parallel_size": 1, "context_length": 8}
    result = sglang.SGLangGenerationEngine(config, SimpleNamespace(name="qwen3_moe", weights_path="/initial"))
    result.phase = "rollout"
    result.client = Mock(verified_version=1)
    return result


def test_rollout_padding(engine):
    """Keep the actual response mask even when pad and EOS coincide."""
    settings = GenerationSettings(3, 1.0, 1.0, -1, True, 2, 2, collect_log_probs=True)
    request = GenerationRequest(torch.tensor([[2, 8]]), torch.tensor([[0, 1]]), settings)
    engine.client.generate.return_value = [([1, 2], [-0.5, -1.0], "stop")]
    result = engine.generate(request)
    engine.client.generate.assert_called_once_with([[8]], settings, None, 0)
    assert result.sequences.tolist() == [[2, 8, 1, 2, 2]]
    assert result.response_mask.tolist() == [[True, True, False]]
    assert result.rollout_log_probs.tolist() == [[-0.5, -1.0, 0.0]]


@pytest.mark.parametrize("failure", [False, True])
def test_publication_version(engine, failure):
    """Stage while sleeping, commit only after acknowledgement."""
    engine.prepare_for_training()
    engine.publisher.stage.return_value = "/snapshot"
    engine.update_weights(PolicySnapshot(1, "qwen3_moe", {}))
    engine.client.release.assert_called_once()
    engine.client.resume.assert_not_called()
    assert engine.policy_version == 0
    if failure:
        engine.client.reload.side_effect = TimeoutError()
        with pytest.raises(TimeoutError):
            engine.prepare_for_rollout()
        engine.publisher.commit.assert_not_called()
        assert engine.policy_version == 0
        with pytest.raises(RuntimeError):
            engine.generate(None)
    else:
        engine.prepare_for_rollout()
        engine.client.reload.assert_called_once_with("/snapshot", 1)
        assert engine.policy_version == 1
        engine.prepare_for_training()
        with pytest.raises(ValueError):
            engine.update_weights(PolicySnapshot(1, "qwen3_moe", {}))


def test_tp_sibling_does_not_sample(engine, monkeypatch):
    """Only TP rank zero may issue an HTTP request."""
    engine.tp_size = 2
    engine.configure_trainer_tensor_parallel(group=object(), tp_rank=1, tp_size=2, request_rank=0, request_size=1)
    monkeypatch.setattr(engine, "_siblings", lambda value: [value, value])
    settings = GenerationSettings(3, 1.0, 1.0, -1, True, 0, 2)
    request = GenerationRequest(torch.tensor([[8]]), torch.tensor([[1]]), settings)
    assert engine._sample(request) is None
    engine.client.generate.assert_not_called()


def test_restart_mode_keeps_acknowledged_checkpoint(engine):
    """Restart from the previous publication on checkpoint-only training pauses."""
    engine.config["enable_memory_saver"] = False
    engine.prepare_for_training()
    engine.client.close.assert_called_once()
    engine.client.release.assert_not_called()
    engine.publisher.stage.return_value = "/snapshot-1"
    engine.update_weights(PolicySnapshot(1, "qwen3_moe", {}))
    engine.prepare_for_rollout()
    engine.client.start.assert_called_once_with("/snapshot-1", 1)
    engine.client.reload.assert_not_called()
    engine.client.start.reset_mock()
    engine.prepare_for_training()
    engine.prepare_for_rollout()
    engine.client.start.assert_called_once_with("/snapshot-1", 1)
    assert engine.policy_version == 1


def test_stale_replica_prevents_commit(engine):
    """Do not trust the configured DP count as evidence of successful reloading."""
    engine.client.verified_version = 0
    engine.prepare_for_training()
    engine.publisher.stage.return_value = "/snapshot-1"
    engine.update_weights(PolicySnapshot(1, "qwen3_moe", {}))
    with pytest.raises(RuntimeError, match="stale SGLang"):
        engine.prepare_for_rollout()
    engine.publisher.commit.assert_not_called()
    assert engine.policy_version == 0


def test_failed_restart_prevents_publication(engine):
    """Do not advance a policy after startup or decode failure."""
    engine.config["enable_memory_saver"] = False
    engine.prepare_for_training()
    engine.publisher.stage.return_value = "/snapshot-1"
    engine.update_weights(PolicySnapshot(1, "qwen3_moe", {}))
    engine.client.start.side_effect = RuntimeError("probe failed")
    with pytest.raises(RuntimeError, match="probe failed"):
        engine.prepare_for_rollout()
    engine.publisher.commit.assert_not_called()
    assert engine.policy_version == 0
    assert engine.phase != "rollout"
