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
"""Synchronous colocated Qwen3 MoE rollout using one SGLang service per DP replica."""

import logging
import os
import time
from typing import Any, Mapping, Optional

import torch
import torch.distributed as dist

from hyper_rl.rollout.base import GenerationRequest, GenerationResult
from hyper_rl.rollout.sglang_client import SGLangClient
from hyper_rl.weight_sync.sglang import DiskPublisher
from hyper_rl.weight_sync.sync import PolicySnapshot, coordinator_call, synchronized_call, synchronize_error
from hyper_rl.workers.engine.model import ModelRegistration


logger = logging.getLogger(__name__)


class SGLangGenerationEngine:
    """Coordinate local TP request ownership and global policy admission."""

    name = "sglang"
    synchronize_error = staticmethod(synchronize_error)

    def __init__(self, config: Mapping[str, Any], model: ModelRegistration):
        self.config = config
        self.model = model
        self.publisher = DiskPublisher(config["weight_sync"], model)
        self.policy_version = 0
        self.phase = "initial"
        self.pending = None
        self.active_path = model.weights_path
        self.group = None
        self.tp_size = config["tensor_parallel_size"]
        self.is_request_owner = self.tp_size == 1
        self.replica = dist.get_rank()
        self.client = None
        self.weight_sync_configured_strategy = "full_gather"
        self.weight_sync_last_strategy = None

    def configure_trainer_tensor_parallel(
        self, *, group: Any, tp_rank: int, tp_size: int, request_rank: int, request_size: int,
    ) -> None:
        """Use the request owner and rank ordering of the actual trainer mesh."""
        if group is None or tp_size != self.tp_size or request_size != self.config["data_parallel_size"]:
            raise ValueError("SGLang topology does not match trainer groups")
        self.group = group
        self.replica = request_rank
        self.is_request_owner = tp_rank == 0

    def _siblings(self, value: Any) -> list:
        if self.tp_size == 1:
            return [value]
        if self.group is None:
            raise RuntimeError("SGLang TP group not configured")
        gathered = [None] * self.tp_size
        dist.all_gather_object(gathered, value, group=self.group)
        return gathered

    def synchronize_agent_payload(self, payload: Any) -> Any:
        """Share the owner environment transitions and sampled records with TP siblings."""
        values = self._siblings(payload)
        if values[0] is None or any(value is not None for value in values[1:]):
            raise RuntimeError("Expected exactly one SGLang TP request owner at rank zero")
        return values[0]

    def _start(self) -> None:
        world = dist.get_world_size()
        ranks = self._siblings(int(os.environ["LOCAL_RANK"]))
        if int(os.environ["LOCAL_WORLD_SIZE"]) != world:
            raise ValueError("SGLang currently supports a single training node")
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ",".join(map(str, range(world)))).split(",")
        if len(visible) != world or len(set(visible)) != world:
            raise ValueError("Expected one visible NPU per local trainer rank")
        if self.is_request_owner:
            devices = ",".join(visible[rank] for rank in ranks)
            self.client = SGLangClient(self.config, self.model.weights_path, self.replica, devices)
            self.client.start()

    def _confirm_replicas(self, version: int) -> None:
        """Collect observed worker versions before sampling or publishing a staged policy."""
        ack = (self.replica, self.client.verified_version) if self.is_request_owner else None
        reports = [ack]
        if dist.get_world_size() > 1:
            reports = [None] * dist.get_world_size()
            dist.all_gather_object(reports, ack)
        owners = [report for report in reports if report is not None]
        expected = {(replica, version) for replica in range(self.config["data_parallel_size"])}
        if len(owners) != len(expected) or set(owners) != expected:
            raise RuntimeError(f"Missing, duplicate or stale SGLang replicas: {owners}")
        if dist.get_rank() == 0:
            logger.info("SGLANG_READY version=%d verified=%d", version, len(owners))

    def _ensure_started(self) -> None:
        if self.phase == "initial":
            synchronized_call("SGLang startup", self._start)
            self._confirm_replicas(self.policy_version)
            self.phase = "rollout"

    def _sample(self, request: GenerationRequest) -> Optional[list]:
        settings = request.settings
        contract = (request.input_ids.tolist(), request.attention_mask.tolist(), settings, request.row_seeds)
        if any(other != contract for other in self._siblings(contract)):
            raise RuntimeError("Mismatched SGLang TP request")
        if settings.collect_router_trace:
            raise ValueError("SGLang router replay is unsupported")
        if not self.is_request_owner:
            return None
        rows, masks = contract[:2]
        prompts = [[token for token, keep in zip(row, mask) if keep] for row, mask in zip(rows, masks)]
        if any(not row or len(row) + settings.max_new_tokens > self.config["context_length"] for row in prompts):
            raise ValueError("Invalid SGLang prompt length or generation budget")
        return self.client.generate(prompts, settings, request.row_seeds, self.policy_version)

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Return the sampled token IDs without decoding and re-tokenizing text."""
        self._ensure_started()
        if self.phase != "rollout":
            raise RuntimeError(f"SGLang cannot sample in phase {self.phase}")
        started = time.monotonic()
        local = synchronized_call("SGLang generation", lambda: self._sample(request))
        records = synchronized_call("SGLang TP results", lambda: self.synchronize_agent_payload(local))
        result = synchronized_call("SGLang output conversion", lambda: self._result(request, records, started))
        if dist.get_rank() == 0 and records:
            logger.info("SGLANG_SAMPLE version=%d rows=%d logprobs=%d", self.policy_version, len(records),
                        int(result.rollout_log_probs is not None))
        return result

    def _result(self, request: GenerationRequest, records: list, started: float) -> GenerationResult:
        settings = request.settings
        ids = request.input_ids
        response = ids.new_full((len(records), settings.max_new_tokens), settings.pad_token_id)
        mask = torch.zeros_like(response, dtype=torch.bool)
        probs = torch.zeros_like(response, dtype=torch.float32) if settings.collect_log_probs else None
        for row, (tokens, values, _) in enumerate(records):
            response[row, :len(tokens)] = ids.new_tensor(tokens)
            mask[row, :len(tokens)] = True
            if probs is not None:
                probs[row, :len(tokens)] = probs.new_tensor(values)
        return GenerationResult(
            sequences=torch.cat((ids, response), dim=-1), response_mask=mask, rollout_log_probs=probs,
            worker_policy_version=self.policy_version, generation_seconds=time.monotonic() - started,
            finish_reasons=tuple(row[2] for row in records),
        )

    def prepare_for_training(self) -> None:
        """Release every replica before restoring trainer state."""
        self._ensure_started()
        if self.phase != "rollout":
            raise RuntimeError(f"Unexpected SGLang release in {self.phase}")
        self.phase = "releasing"
        synchronized_call("SGLang release", self._release)
        self.phase = "training"

    def _release(self) -> None:
        if self.is_request_owner:
            if self.config["enable_memory_saver"]:
                self.client.release()
            else:
                self.client.close()

    def update_weights(self, snapshot: PolicySnapshot) -> None:
        """Stage while Actor shards are still resident, without waking SGLang."""
        if (self.phase != "training" or snapshot.version <= self.policy_version
                or snapshot.model_name != self.model.name):
            raise ValueError("Invalid SGLang publication phase, model or policy version")
        self.phase = "staging"
        self.pending = (self.publisher.stage(snapshot), snapshot.version)
        self.phase = "staged"

    def _restore(self) -> None:
        if not self.is_request_owner:
            return
        if not self.config["enable_memory_saver"]:
            # Checkpoint-only pauses must reload the current snapshot, not the initial model.
            path, version = self.pending or (self.active_path, self.policy_version)
            self.client.start(path, version)
            return
        self.client.resume()
        if self.pending is not None:
            self.client.reload(*self.pending)

    def prepare_for_rollout(self) -> None:
        """Admit the next version only after every replica acknowledges the reload."""
        if self.phase not in ("training", "staged"):
            raise RuntimeError(f"Unexpected SGLang restore in {self.phase}")
        self.phase = "restoring"
        synchronized_call("SGLang resume and reload", self._restore)
        self._confirm_replicas(self.pending[1] if self.pending is not None else self.policy_version)
        if self.pending is not None:
            coordinator_call("SGLang commit", self.publisher.commit)
            self.active_path, self.policy_version = self.pending
            self.weight_sync_last_strategy = "full_gather"
            if dist.get_rank() == 0:
                logger.info("SGLANG_COMMIT version=%d replicas=%d sha256=%s changed_bf16=%s",
                            self.policy_version, self.config["data_parallel_size"], self.publisher.fingerprint(),
                            self.publisher.changed_tensor or "none")
            self.pending = None
        self.phase = "rollout"

    def close(self) -> None:
        """Close local resources without requiring a collective on the error path."""
        self.phase = "closed"
        if self.client is not None:
            self.client.close()
        self.publisher.close()
