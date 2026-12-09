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
"""CPU regression tests with explicit mocks at HyperParallel/vLLM boundaries."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch


ROOT = Path(__file__).resolve().parents[3]
LAYOUT_MODULE = (
    "hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout"
)


def _module(**attributes):
    result = ModuleType("boundary_mock")
    result.__dict__.update(attributes)
    return result


def _load(relative, name, dependencies):
    """Load unchanged production modules with only external boundaries mocked."""
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: module, **dependencies}):
        spec.loader.exec_module(module)
    return module


class _PackedModel(torch.nn.Module):
    def __init__(self, *, fail=False, object_output=False):
        super().__init__()
        self.config = SimpleNamespace(model_type="deepseek_v4", architectures=["DeepseekV41ForCausalLM"])
        self.fail = fail
        self.object_output = object_output
        self.scale = torch.nn.Parameter(torch.tensor(2.0))
        self.rl_packed_seq_params = None
        self.seen = None

    def forward(self, input_ids=None, **kwargs):
        self.seen = (input_ids.clone(), kwargs.get("packed_seq_params"), kwargs)
        if self.fail:
            raise RuntimeError("forward failed")
        logits = input_ids.float().unsqueeze(-1) * self.scale
        return SimpleNamespace(logits=logits) if self.object_output else {"logits": logits}


class TestDeepseekDenseAdapter(unittest.TestCase):
    """Exercise shape restoration, gradients, and temporary packed state."""

    @classmethod
    def setUpClass(cls):
        cls.adapter = _load(
            "hyper_rl/workers/adapters/deepseek_v41.py", "_test_ds_adapter",
            {LAYOUT_MODULE: _module(SharedCompressedPackedSequence=SimpleNamespace)},
        )

    def test_dense_restoration_and_gradient(self):
        for mask in ([[1, 1, 0], [1, 0, 0]], [[0, 1, 1], [0, 0, 1]], [[1, 1, 1], [1, 1, 1]]):
            with self.subTest(mask=mask):
                model = self.adapter.bind_dense_batch_forward(_PackedModel())
                ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
                mask = torch.tensor(mask)
                logits = model(input_ids=ids, attention_mask=mask)["logits"]
                self.assertEqual(tuple(logits.shape), (2, 3, 1))
                torch.testing.assert_close(logits[..., 0], ids.float() * mask * 2)
                logits.sum().backward()
                self.assertEqual(model.scale.grad.item(), (ids * mask).sum().item())
                lengths = mask.sum(-1)
                self.assertEqual(model.seen[1].cu_seq_lens.tolist(), [0, lengths[0], lengths.sum()])
                self.assertIsNone(model.rl_packed_seq_params)

    def test_single_padded_row_and_attribute_output(self):
        model = self.adapter.bind_dense_batch_forward(_PackedModel(object_output=True))
        output = model(input_ids=torch.tensor([[1, 2, 0]]), attention_mask=torch.tensor([[1, 1, 0]]))
        self.assertEqual(tuple(output.logits.shape), (1, 3, 1))

    def test_compression_padding_preserves_real_tokens_and_gradients(self):
        model = _PackedModel()
        model.config.v41_compress_ratios = [2, 2, 2, 2]
        model.config.pad_token_id = 9
        self.adapter.bind_dense_batch_forward(model)
        ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
        mask = torch.tensor([[1, 1, 1], [0, 1, 0]])
        output = model(input_ids=ids, attention_mask=mask)["logits"]
        self.assertEqual(model.seen[0].tolist(), [[1, 2, 3, 9, 5, 9]])
        self.assertEqual(model.seen[1].cu_seq_lens.tolist(), [0, 4, 6])
        torch.testing.assert_close(output[..., 0], ids.float() * mask * 2)
        output.sum().backward()
        self.assertEqual(model.scale.grad.item(), 11)

    def test_document_alignment_uses_all_compression_ratios(self):
        model = _PackedModel()
        model.config.v41_compress_ratios = [2, 3]
        self.adapter.bind_dense_batch_forward(model)
        model(input_ids=torch.tensor([[1, 2, 3], [4, 5, 6]]), attention_mask=torch.ones(2, 3))
        self.assertEqual(model.seen[1].cu_seq_lens.tolist(), [0, 6, 12])

    def test_invalid_compression_ratio_is_rejected(self):
        for ratios in ([0], [-2], [True], [2.5], []):
            with self.subTest(ratios=ratios):
                model = _PackedModel()
                model.config.v41_compress_ratios = ratios
                with self.assertRaisesRegex(ValueError, "compression ratios"):
                    self.adapter.bind_dense_batch_forward(model)

    def test_forward_failure_restores_previous_state(self):
        model = self.adapter.bind_dense_batch_forward(_PackedModel(fail=True))
        previous = object()
        model.rl_packed_seq_params = previous
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            model(input_ids=torch.ones(1, 2, dtype=torch.long), attention_mask=torch.ones(1, 2))
        self.assertIs(model.rl_packed_seq_params, previous)

    def test_empty_row_rejected(self):
        model = self.adapter.bind_dense_batch_forward(_PackedModel())
        with self.assertRaisesRegex(ValueError, "at least one token"):
            model(input_ids=torch.ones(2, 3, dtype=torch.long), attention_mask=torch.zeros(2, 3))

    def test_binding_is_idempotent_and_cache_is_rejected(self):
        model = self.adapter.bind_dense_batch_forward(_PackedModel())
        forward = model.forward
        self.assertIs(self.adapter.bind_dense_batch_forward(model).forward, forward)
        with self.assertRaisesRegex(ValueError, "KV cache"):
            model(use_cache=True)

    def test_packed_calls_pass_through(self):
        model = self.adapter.bind_dense_batch_forward(_PackedModel())
        ids = torch.tensor([[1, 2]])
        result = model(input_ids=ids, attention_mask=None)
        self.assertEqual(tuple(result["logits"].shape), (1, 2, 1))
        self.assertIsNone(model.seen[1])

    def test_mismatched_mask_is_rejected(self):
        model = self.adapter.bind_dense_batch_forward(_PackedModel())
        with self.assertRaisesRegex(ValueError, "matching"):
            model(input_ids=torch.ones(2, 3, dtype=torch.long), attention_mask=torch.ones(1, 3))


class TestDeepseekPublication(unittest.TestCase):
    """Exercise real mapping and receiver functions with fake backend loaders."""

    @classmethod
    def setUpClass(cls):
        cls.model_module = _load("hyper_rl/workers/engine/model.py", "_test_ds_model", {
            "hyper_parallel": _module(HSDPModule=torch.nn.Module),
            "transformers": _module(AutoTokenizer=Mock()),
            "hyper_rl.workers.adapters.moe_rotary": _module(rebuild_qwen3_moe_rotary_state=Mock()),
        })
        cls.worker_module = _load("hyper_rl/weight_sync/vllm_worker.py", "_test_ds_worker", {
            "hyper_rl.workers.engine.model": cls.model_module,
            "hyper_rl.weight_sync.model_adapter": _module(rollout_tensor_descriptions=Mock()),
            "hyper_rl.weight_sync.packed_weight": _module(unpack_packed_weights=Mock()),
            "hyper_rl.weight_sync.vllm_client": _module(KEEP_SCHEDULER_PAUSED_TAG="keep_paused"),
        })

    def _registration(self, **changes):
        fields = {"name": "deepseek_v41", "builder_model_name": "deepseek_v41", "weights_path": "model",
                  "tokenizer_path": "model", "hf_architecture": "DeepseekV41ForCausalLM",
                  "model_type": "deepseek_v4", "text_model_type": "deepseek_v4", "tie_word_embeddings": False}
        fields.update(changes)
        return self.model_module.ModelRegistration(**fields)

    def test_identity_and_native_registration(self):
        registration = self._registration()
        self.assertEqual(registration.family, "deepseek_v41")
        rollout = self.model_module.resolve_vllm_model(registration, "native")
        self.assertEqual(rollout.architecture, "DeepseekV41ForCausalLM")
        with self.assertRaises(ValueError):
            self.model_module.resolve_vllm_model(registration, "unified")
        with self.assertRaises(ValueError):
            _ = self._registration(model_type="qwen3").family

    def test_existing_qwen_mapping_is_preserved(self):
        registration = self._registration(
            hf_architecture="Qwen3ForCausalLM", model_type="qwen3", text_model_type="qwen3",
        )
        for implementation in ("native", "unified"):
            rollout = self.model_module.resolve_vllm_model(registration, implementation)
            self.assertEqual(rollout.family, "qwen3")
            self.assertEqual(rollout.actor_weight_name("model.layers.0.self_attn.q_proj.weight"),
                             "model.layers.0.self_attn.q_proj.weight")

    def test_role_freezes_only_the_unpublished_engram_table(self):
        model = _PackedModel()
        model.model = torch.nn.Module()
        layer = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([layer])
        layer.engram = torch.nn.Module()
        embedding = torch.nn.Embedding(3, 2)
        layer.engram.embed = embedding
        layer.engram.q = torch.nn.Linear(2, 2)
        before = torch.clone(embedding.weight)
        bind = Mock()
        with patch.dict(sys.modules, {
            "hyper_rl.workers.adapters.deepseek_v41": _module(bind_dense_batch_forward=bind),
        }):
            self.model_module._adapt_deepseek_role(model)
        bind.assert_called_once_with(model)
        self.assertFalse(layer.engram.embed.weight.requires_grad)
        self.assertTrue(layer.engram.q.weight.requires_grad)
        self.assertTrue(model.scale.requires_grad)
        torch.testing.assert_close(before, layer.engram.embed.weight)

    def test_actor_name_mapping_and_frozen_table_exclusion(self):
        rollout = self.model_module.resolve_vllm_model(self._registration(), "native")
        cases = {
            "self_attn.q_a_proj.weight": "self_attn.wq_a.weight",
            "self_attn.indexer.q_b_proj.weight": "self_attn.indexer.wq_b.weight",
            "attn_hc.fn": "hc_attn_fn",
            "ffn_hc.scale": "hc_ffn_scale",
            "mlp.experts.0.w1.weight": "mlp.experts.0.gate_proj.weight",
            "mlp.experts.0.w3.weight": "mlp.experts.0.up_proj.weight",
            "mlp.experts.0.w2.weight": "mlp.experts.0.down_proj.weight",
        }
        for source, target in cases.items():
            with self.subTest(source=source):
                self.assertEqual(rollout.actor_weight_name("model.layers.0." + source), "model.layers.0." + target)
        self.assertIsNone(rollout.actor_weight_name("model.layers.0.engram.embed.weight"))
        self.assertEqual(rollout.actor_weight_name("head.weight"), "lm_head.weight")

    def _worker(self, *, nested=False):
        names = ["language_model.model.layers.0.mlp.experts.w13_weight",
                 "language_model.model.layers.0.mlp.experts.w2_weight",
                 "language_model.model.layers.0.engram.embed.weight",
                 "language_model.model.layers.0.mlp.shared_experts.gate_up_proj.weight",
                 "language_model.model.layers.0.mlp.gate.weight_fp32",
                 "language_model.model.layers.0.mlp.gate.e_score_correction_bias"]
        model = SimpleNamespace(named_parameters=lambda: [(name, None) for name in names],
                                load_weights=Mock(side_effect=lambda values: {values[0][0]}))
        config = SimpleNamespace(n_routed_experts=2)
        if nested:
            config = SimpleNamespace(text_config=config)
        return SimpleNamespace(model_config=SimpleNamespace(hf_config=config), device="cpu",
                               model_runner=SimpleNamespace(get_model=lambda: model)), model

    def test_expected_weights_expand_fused_experts(self):
        for nested in (False, True):
            worker, model = self._worker(nested=nested)
            names = self.worker_module._deepseek_v41_expected_checkpoint_names(worker, model)
            self.assertEqual(len(names), 10)
            self.assertIn("model.layers.0.mlp.experts.1.down_proj.weight", names)
            self.assertIn("model.layers.0.mlp.gate.bias", names)
            self.assertIn("model.layers.0.mlp.gate.weight", names)
            self.assertFalse(any("engram.embed" in name or "w13_weight" in name for name in names))

    def test_loader_owns_received_storage_and_rejects_duplicates(self):
        worker, model = self._worker()
        backend = _module(initialize_layerwise_reload=Mock())
        name = "model.layers.0.mlp.experts.0.gate_proj.weight"
        value = torch.ones(2, 2)
        with patch.dict(sys.modules, {"vllm.model_executor.model_loader.reload": backend}):
            self.worker_module._load_deepseek_v41_checkpoint_weights(worker, model, [(name, value)])
            received = model.load_weights.call_args.args[0][0][1]
            self.assertNotEqual(received.data_ptr(), value.data_ptr())
            torch.testing.assert_close(received, value)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                self.worker_module._load_deepseek_v41_checkpoint_weights(worker, model, [(name, value)])
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                self.worker_module._load_deepseek_v41_checkpoint_weights(worker, model, [("bad", value)])

    def test_missing_weights_prevent_finalization(self):
        worker, _ = self._worker()
        worker._rl_expected_weights = {"needed"}
        worker._rl_received_weights = set()
        finalize = Mock()
        backend = _module(finalize_layerwise_reload=finalize)
        with patch.dict(sys.modules, {"vllm.model_executor.model_loader.reload": backend}):
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                self.worker_module._finalize_moe_checkpoint_reload(worker)
        finalize.assert_not_called()

    def test_disjoint_weight_sync_is_rejected(self):
        config = _load("hyper_rl/weight_sync/config.py", "_test_ds_sync_config", {})
        with self.assertRaisesRegex(ValueError, "colocated"):
            config.resolve_weight_sync_config(None, deployment="disjoint", model_family="deepseek_v41", rollout_tp=2)

    def test_trainable_engram_table_is_rejected(self):
        adapter_module = _load("hyper_rl/weight_sync/model_adapter.py", "_test_ds_weight_adapter", {
            "hyper_parallel.components.checkpoint.conversion_ops": _module(ConcatenateWithSections=type),
        })
        rollout = self.model_module.resolve_vllm_model(self._registration(), "native")
        adapter = adapter_module.ModelWeightAdapter(rollout)
        value = torch.nn.Parameter(torch.ones(2, 2))
        payload = SimpleNamespace(named_parameters=lambda: [("model.layers.0.engram.embed.weight", value)])
        with self.assertRaisesRegex(ValueError, "must be frozen"):
            adapter.bind_source(payload)
        value.requires_grad_(False)
        adapter.bind_source(payload)

    def test_receiver_does_not_acknowledge_rejected_tensor(self):
        worker, model = self._worker()
        model.load_weights.side_effect = None
        model.load_weights.return_value = set()
        backend = _module(initialize_layerwise_reload=Mock())
        name = "model.layers.0.mlp.experts.0.gate_proj.weight"
        with patch.dict(sys.modules, {"vllm.model_executor.model_loader.reload": backend}):
            with self.assertRaisesRegex(RuntimeError, "did not accept"):
                self.worker_module._load_deepseek_v41_checkpoint_weights(worker, model, [(name, torch.ones(2, 2))])
        self.assertNotIn(name, worker._rl_received_weights)
