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
"""SGLang token and control protocol tests without a server."""

from unittest.mock import Mock

import pytest

from hyper_rl.rollout.base import GenerationSettings
from hyper_rl.rollout.sglang_client import SGLangClient, completion_record


def _settings():
    return GenerationSettings(3, 1.0, 1.0, -1, True, 0, 2, collect_log_probs=True)


def _row():
    return {"output_ids": [7, 2], "meta_info": {
        "weight_version": "3", "finish_reason": {"type": "stop"},
        "output_token_logprobs": [[-0.1, 7, None], [-0.2, 2, None]],
    }}


def _client():
    client = SGLangClient({"port": 30000, "server_hccl_if_base_port": 62000, "tensor_parallel_size": 2,
                           "enable_memory_saver": False}, "/model", 0, "0,1")
    client._request = Mock(return_value=[_row()])
    return client


def test_token_generation():
    """Use ID inputs and retain the sampled EOS and its probability."""
    client = _client()
    assert client.generate([[8, 5]], _settings(), (11,), 3) == [([7, 2], [-0.1, -0.2], "stop")]
    route, body = client._request.call_args.args
    assert route == "generate"
    assert body["input_ids"] == [[8, 5]]
    assert body["sampling_params"][0]["sampling_seed"] == 11
    assert body["sampling_params"][0]["no_stop_trim"]


@pytest.mark.parametrize("field,value", [
    ("weight_version", "2"), ("finish_reason", {"type": "abort"}),
    ("output_token_logprobs", [[False, 7], [-1, 2]]),
    ("output_token_logprobs", [[], [-1, 2]]),
    ("output_token_logprobs", [[None, 7], [-1, 2]]),
    ("output_token_logprobs", None), ("output_token_logprobs", [[-0.1, 7]]),
    ("output_token_logprobs", [[-0.1, 2], [-0.2, 7]]),
    ("output_token_logprobs", [[float("nan"), 7], [-0.2, 2]]),
])
def test_reject_invalid_completions(field, value):
    """Never admit stale, aborted or misaligned results."""
    row = _row()
    row["meta_info"][field] = value
    with pytest.raises((RuntimeError, ValueError)):
        completion_record(row, _settings(), 3)


def test_reload_requires_positive_acknowledgement():
    """A successful HTTP status alone cannot commit a version."""
    client = _client()
    client._request.return_value = {"success": False}
    with pytest.raises(RuntimeError):
        client.reload("/tmp/policy", 3)
    assert client._request.call_args.args[1]["flush_cache"] is True


def test_stale_server_info_rejects_reload():
    """Check the actual server version independently of the update response."""
    client = _client()
    client._request.side_effect = [{"success": True}, {"weight_version": "2"}]
    with pytest.raises(RuntimeError, match="did not confirm"):
        client.reload("/tmp/policy", 3)


def test_decode_probe_rejects_short_response():
    """An HTTP health check cannot substitute for a decode."""
    client = _client()
    client._probe(3)
    client.generate = Mock(return_value=[([1], [-0.1], "stop")])
    with pytest.raises(RuntimeError, match="prefill/decode"):
        client._probe(3)


def test_request_timeout_identifies_replica():
    """Keep the transport error and point to the failing server."""
    client = SGLangClient({"port": 30000, "server_hccl_if_base_port": 62000, "request_timeout": 5},
                          "/model", 1, "2,3")
    client.process = Mock()
    client.process.poll.return_value = None
    client.http = Mock()
    client.http.open.side_effect = TimeoutError("timeout")
    with pytest.raises(RuntimeError, match="replica 1 devices=2,3 port=30100 route=generate") as error:
        client._request("generate")
    assert isinstance(error.value.__cause__, TimeoutError)
