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
"""Dense-batch adaptation for the packed DeepSeek-V4.1 training model.

Hyper-RL actors move densely padded ``[batch, sequence]`` rows with an
attention mask, while DeepSeek-V4.1 expects one packed stream with compact
``cu_seq_lens`` boundaries. This adapter converts dense batches on the fly
and repacks logits back into the caller's coordinates. It must wrap the
finalized model before FSDP discovers its modules so that HSDP roots, weight
sync state-dict names, and engram host state keep working unchanged.
"""

from __future__ import annotations

from functools import partial, wraps
from typing import Any

import torch


def bind_context_parallel(model: torch.nn.Module, mesh: Any) -> None:
    """Use the CP mesh already bound by HyperParallel to every CSA2 layer."""
    from hyper_parallel.models.deepseek_v41.adapter.data.runtime import DeepseekV41Runtime  # pylint: disable=C0415

    contexts = [getattr(layer.self_attn, "cp_context", None) for layer in model.model.layers]
    cp_mesh = getattr(contexts[0], "mesh", None) if contexts else None
    if (cp_mesh is None or cp_mesh.size() != mesh.cp_size
            or any(getattr(ctx, "mesh", None) is not cp_mesh for ctx in contexts)):
        raise ValueError("DeepSeek-V4.1 requires all CSA2 layers to share the configured CP mesh")
    model.unified_cp_mesh = cp_mesh
    model.unified_sequence_multiple = mesh.cp_size * (mesh.tp_size if mesh.sequence_parallel else 1)
    model.rl_prepare_cp_batch = partial(_prepare_cp_batch, DeepseekV41Runtime(include_image_sequence_start=False))


def _prepare_cp_batch(runtime: Any, batch: dict[str, torch.Tensor], mask: torch.Tensor,
                      context: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Preserve the dense Actor's query coordinates through HP's single-document runtime."""
    from hyper_parallel.data.parallel.batch_parallel import CPBatchSharder  # pylint: disable=C0415

    if mask.shape[0] != 1 or not mask.shape[1]:
        raise ValueError("DeepSeek-V4.1 CP requires one global document per forward")
    valid = mask.bool()
    has_gap = (valid[:, 1:] & ~valid[:, :-1]).any()
    if not bool(valid[0, 0] & ~has_gap):
        raise ValueError("DeepSeek-V4.1 CP requires a nonempty right-padded sequence")
    # Keep the causal tail so even padding-only ranks enter all collectives.
    # HP requires boundaries covering the entire aligned stream. Router and
    # Actor loss masks exclude the tail without shifting any target coordinates.
    batch["router_token_mask"] = valid
    batch["cu_seq_lens"] = torch.tensor([0, mask.shape[1]], dtype=torch.long, device="cpu")
    fields = frozenset(("input_ids", "labels", "router_token_mask"))
    local = CPBatchSharder(context, token_fields=fields).shard(batch)
    inputs = runtime.build(batch=local, parallel_context=context)
    inputs["router_token_mask"] = local["router_token_mask"]
    return local, inputs


def _dense_rows_to_packed(sequences: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten left-aligned dense rows into one stream with cu_seq_lens."""
    lengths = attention_mask.sum(dim=-1)
    if bool((lengths == 0).any()):
        raise ValueError("DeepSeek-V4.1 packed rows must contain at least one token")
    keep = attention_mask.to(dtype=torch.bool)
    packed_ids = sequences[keep].unsqueeze(0)
    cu_seq_lens = torch.zeros(int(lengths.numel()) + 1, dtype=torch.long, device=sequences.device)
    torch.cumsum(lengths.to(dtype=torch.long), dim=0, out=cu_seq_lens[1:])
    return packed_ids, cu_seq_lens


def _scatter_packed_logits(logits: torch.Tensor, sequences: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Restore packed ``[1, total, vocab]`` logits to the dense batch layout."""
    batch_size, padded_length = sequences.shape
    keep = attention_mask.to(dtype=torch.bool)
    result = logits.new_zeros(batch_size, padded_length, logits.shape[-1])
    result[keep] = logits[0]
    return result


def bind_dense_batch_forward(model: torch.nn.Module) -> torch.nn.Module:
    """Accept dense ``[batch, sequence]`` inputs on the packed V4.1 forward.

    Rows are flattened into one stream (right padding dropped) and the stream
    is treated as a single document. Callers must keep one document per
    forward (``micro_batch_size=1``) to preserve per-document semantics.
    """
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    architectures = tuple(getattr(getattr(model, "config", None), "architectures", ()) or ())
    if model_type not in ("deepseek_v41", "deepseek_v4") or (
            "DeepseekV41ForCausalLM" not in architectures and "DeepseekV4ForCausalLM" not in architectures):
        raise ValueError("Dense batch adaptation requires the DeepSeek-V4(.1) training model")
    if getattr(model, "rl_dense_batch_forward", False):
        return model
    if getattr(model, "model", None) is None:
        raise ValueError("Dense batch adaptation requires a causal-LM backbone")
    original_forward = model.forward

    @wraps(original_forward)
    def dense_forward(
        input_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        use_cache: bool = None,
        **kwargs: Any,
    ):
        if use_cache:
            raise ValueError("RL DeepSeek-V4.1 batches do not use a KV cache")
        if (input_ids is None or attention_mask is None
                or input_ids.dim() != 2 or input_ids.shape != attention_mask.shape):
            # Config-shaped or already packed calls pass through unchanged.
            return original_forward(
                input_ids=input_ids if input_ids is not None else kwargs.get("input_ids"),
                attention_mask=None if (
                    isinstance(attention_mask, torch.Tensor) and attention_mask.dim() != 2
                ) else attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )
        packed_ids, _ = _dense_rows_to_packed(input_ids, attention_mask)
        outputs = original_forward(
            input_ids=packed_ids,
            attention_mask=None,
            position_ids=position_ids,
            use_cache=False,
            **kwargs,
        )
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
        if logits.shape[0] == 1 and logits.shape[1] != input_ids.shape[1]:
            outputs["logits"] = _scatter_packed_logits(
                logits, input_ids, attention_mask,
            )
        return outputs

    model.forward = dense_forward
    model.rl_dense_batch_forward = True
    return model


__all__ = ["bind_context_parallel", "bind_dense_batch_forward"]
