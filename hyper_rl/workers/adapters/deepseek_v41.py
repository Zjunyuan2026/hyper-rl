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
and repacks logits back into the caller's coordinates. The wrapper preserves
module ownership and state-dict names. HSDP input casting must remain disabled
so its dataclass walker does not try to reconstruct packed-sequence caches.
"""

from __future__ import annotations

from functools import wraps
from math import lcm
from typing import Any

import torch

from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    SharedCompressedPackedSequence,
)


def _dense_rows_to_packed(
    sequences: torch.Tensor, attention_mask: torch.Tensor, alignment: int, pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack real tokens and right-pad each document to its compression boundary."""
    lengths = attention_mask.sum(dim=-1)
    if bool((lengths == 0).any()):
        raise ValueError("DeepSeek-V4.1 packed rows must contain at least one token")
    keep = attention_mask.to(dtype=torch.bool)
    lengths = lengths.to(dtype=torch.long)
    aligned_lengths = ((lengths + alignment - 1) // alignment) * alignment
    cu_seq_lens = torch.zeros(int(lengths.numel()) + 1, dtype=torch.long, device=sequences.device)
    torch.cumsum(aligned_lengths, dim=0, out=cu_seq_lens[1:])
    original_starts = lengths.cumsum(0) - lengths
    offsets = torch.repeat_interleave(cu_seq_lens[:-1] - original_starts, lengths)
    token_indices = torch.arange(offsets.numel(), device=sequences.device) + offsets
    packed_ids = sequences.new_full((int(cu_seq_lens[-1]),), pad_token_id)
    packed_ids[token_indices] = sequences[keep]
    return packed_ids.unsqueeze(0), cu_seq_lens, token_indices


def _scatter_packed_logits(
    logits: torch.Tensor, sequences: torch.Tensor, attention_mask: torch.Tensor, token_indices: torch.Tensor,
) -> torch.Tensor:
    """Restore packed ``[1, total, vocab]`` logits to the dense batch layout."""
    batch_size, padded_length = sequences.shape
    keep = attention_mask.to(dtype=torch.bool)
    result = logits.new_zeros(batch_size, padded_length, logits.shape[-1])
    result[keep] = logits[0, token_indices]
    return result


def bind_dense_batch_forward(model: torch.nn.Module) -> torch.nn.Module:
    """Accept dense ``[batch, sequence]`` inputs on the packed V4.1 forward.

    The wrapper rebuilds ``packed_seq_params`` per call; the packed sequence
    caches its derived geometry per (device, ratio), so layer execution is
    unchanged once boundaries exist. Padding is removed according to the mask
    while preserving row boundaries.
    """
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    architectures = tuple(getattr(getattr(model, "config", None), "architectures", ()) or ())
    if model_type not in ("deepseek_v41", "deepseek_v4") or (
            "DeepseekV41ForCausalLM" not in architectures and "DeepseekV4ForCausalLM" not in architectures):
        raise ValueError("Dense batch adaptation requires the DeepSeek-V4(.1) training model")
    if getattr(model, "rl_dense_batch_forward", False):
        return model
    ratios = getattr(model.config, "v41_compress_ratios", getattr(model.config, "compress_ratios", (1,)))
    if not ratios or any(isinstance(ratio, bool) or not isinstance(ratio, int) or ratio <= 0 for ratio in ratios):
        raise ValueError("DeepSeek compression ratios must be positive integers")
    alignment = lcm(*ratios)
    pad_token_id = getattr(model.config, "pad_token_id", None)
    pad_token_id = 0 if pad_token_id is None else pad_token_id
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
        if input_ids is None or attention_mask is None:
            return original_forward(
                input_ids=input_ids, attention_mask=attention_mask,
                position_ids=position_ids, use_cache=use_cache, **kwargs,
            )
        if input_ids.dim() != 2 or input_ids.shape != attention_mask.shape:
            raise ValueError("DeepSeek dense inputs require matching [batch, sequence] IDs and attention mask")
        # Causal right-padding completes compressed candidate pools without
        # changing earlier token positions; synthetic logits are excluded below.
        packed_ids, cu_seq_lens, token_indices = _dense_rows_to_packed(
            input_ids, attention_mask, alignment, pad_token_id,
        )
        packed_sequence = SharedCompressedPackedSequence(
            cu_seq_lens=cu_seq_lens,
            local_query_start=0,
            local_query_length=packed_ids.shape[1],
            global_sequence_length=packed_ids.shape[1],
        )
        passthrough = {name: value for name, value in kwargs.items() if name != "packed_seq_params"}
        outputs = original_forward(
            input_ids=packed_ids,
            attention_mask=None,
            position_ids=None,
            use_cache=False,
            packed_seq_params=packed_sequence,
            **passthrough,
        )
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
        dense_logits = _scatter_packed_logits(logits, input_ids, attention_mask, token_indices)
        if isinstance(outputs, dict):
            outputs["logits"] = dense_logits
        else:
            outputs.logits = dense_logits
        return outputs

    model.forward = dense_forward
    model.rl_dense_batch_forward = True
    return model


__all__ = ["bind_dense_batch_forward"]
