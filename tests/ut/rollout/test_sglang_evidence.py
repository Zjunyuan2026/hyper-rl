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
"""Negative and positive fixtures for the two-step log verifier."""

import pytest

from examples.gsm8k.scripts.check_sglang_two_steps import verify


def _fixture_log():
    lines = ["SGLANG_READY version=0 verified=8"]
    for step in (1, 2):
        lines.extend([
            f"SGLANG_SAMPLE version={step - 1} rows=4 logprobs=1",
            f"SGLANG_READY version={step} verified=8",
            f"SGLANG_COMMIT version={step} replicas=8 sha256={str(step) * 64} changed_bf16=lm_head.weight",
            f"step={step} | policy/version={step}, reward/zero_std_groups=3, rollout/sequence_count=32, "
            f"train/global_step={step}, train/gradient_norm=0.2, train/optimizer_steps=1, train/total_loss=0.1, "
            "train/valid_tokens=160",
        ])
    return "\n".join(lines)


def test_two_step_parser(tmp_path):
    """Parse the console format without generating a runtime acceptance artifact."""
    path = tmp_path / "fixture.log"
    path.write_text(_fixture_log(), encoding="utf-8")
    assert [record["policy/version"] for record in verify(path)] == [1, 2]


@pytest.mark.parametrize("before,after", [
    ("version=1 rows=4", "version=0 rows=4"),
    ("version=2 verified=8", "version=2 verified=7"),
    ("logprobs=1", "logprobs=0"),
    ("gradient_norm=0.2", "gradient_norm=nan"),
    ("optimizer_steps=1", "optimizer_steps=0"),
    ("zero_std_groups=3", "zero_std_groups=8"),
    ("changed_bf16=lm_head.weight", "changed_bf16=none"),
    ("2" * 64, "1" * 64),
])
def test_two_step_rejects_incomplete_evidence(tmp_path, before, after):
    """Every variant invalidates a different part of the claimed training loop."""
    path = tmp_path / "fixture.log"
    path.write_text(_fixture_log().replace(before, after), encoding="utf-8")
    with pytest.raises(ValueError):
        verify(path)
