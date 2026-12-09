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
"""Validate the shipped DeepSeek recipe against real configuration boundaries."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from hyper_rl.config.validate import _validate_log_prob_source, _validate_model_scope, _validate_vllm_limits
from hyper_rl.workers.engine.model import resolve_model


class TestDeepseekConfig(unittest.TestCase):
    """Keep the runnable recipe and the supported scope in agreement."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        model_dir = Path(self.temporary.name)
        (model_dir / "config.json").write_text(json.dumps({
            "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v4",
            "n_routed_experts": 4,
        }))
        root = Path(__file__).resolve().parents[3]
        self.config = yaml.safe_load((root / "examples/gsm8k/configs/deepseek_v41_tiny_grpo.yaml").read_text())
        self.config["model"].update(weights_path=str(model_dir), tokenizer_path=str(model_dir))
        self.registration = resolve_model(self.config["model"])

    def test_recipe_limits_and_model_scope(self):
        _validate_vllm_limits(self.config["rollout"]["vllm"])
        _validate_model_scope(self.config, self.registration)
        self.assertIs(self.config["rollout"]["collect_log_probs"], False)
        self.assertNotIn("collect_log_probs", self.config["rollout"]["vllm"])
        _validate_log_prob_source(self.config, self.config["train"], self.config["rollout"], self.config["agentic"])

    def test_unsupported_modes_fail_before_allocation(self):
        cases = [
            (("algorithm", "name"), "ppo"),
            (("rollout", "vllm", "deployment"), "disjoint"),
            (("rollout", "vllm", "model_implementation"), "unified"),
            (("rollout", "vllm", "enforce_eager"), False),
            (("train", "mixed_precision", "cast_forward_inputs"), True),
            (("train", "accelerator", "tp"), 2),
        ]
        for keys, value in cases:
            with self.subTest(keys=keys):
                config = deepcopy(self.config)
                section = config
                for key in keys[:-1]:
                    section = section[key]
                section[keys[-1]] = value
                with self.assertRaises(ValueError):
                    _validate_model_scope(config, self.registration)
