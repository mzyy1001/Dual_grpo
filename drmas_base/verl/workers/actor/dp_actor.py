# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Single Process Actor
"""

import itertools
import logging
import os
from typing import Tuple

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss, kl_penalty
from verl.utils.debug import GPUMemoryLogger
from verl.utils.device import get_device_name, get_torch_device, is_cuda_available, is_npu_available
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad_and_slice_inputs, ulysses_pad
from verl.workers.actor import BasePPOActor

if is_cuda_available:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import index_first_axis, pad_input, rearrange, unpad_input


__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DataParallelPPOActor(BasePPOActor):
    def __init__(self, config, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        print(f"Actor use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        print(f"Actor use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.compute_entropy_from_logits = (
            torch.compile(verl_F.entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  #  use torch compile by default
            else verl_F.entropy_from_logits
        )
        self.device_name = get_device_name()

        # [SoftTokenBridge / Phase B / Expr 3B] Optionally load the bridge config.
        # The bridge is OFF by default; enable via launch flags
        # `+actor_rollout_ref.actor.bridge.enable=true`.
        # Hard-token GRPO is the main objective; the bridge is auxiliary.
        bridge_cfg_dict = self.config.get("bridge", None)
        if bridge_cfg_dict is not None and bool(bridge_cfg_dict.get("enable", False)):
            from verl.workers.bridge import SoftTokenBridgeConfig
            self.bridge_cfg = SoftTokenBridgeConfig(
                enable=True,
                num_hops=int(bridge_cfg_dict.get("num_hops", 2)),
                lambda_bridge=float(bridge_cfg_dict.get("lambda_bridge", 0.01)),
                top_k=int(bridge_cfg_dict.get("top_k", 16)),
                tau=float(bridge_cfg_dict.get("tau", 1.0)),
                alpha_solver=float(bridge_cfg_dict.get("alpha_solver", 1.0)),
                alpha_verifier=float(bridge_cfg_dict.get("alpha_verifier", 1.0)),
                max_soft_attempt_tokens=int(bridge_cfg_dict.get("max_soft_attempt_tokens", 16)),
                max_soft_critique_tokens=int(bridge_cfg_dict.get("max_soft_critique_tokens", 16)),
                truncation_strategy=str(bridge_cfg_dict.get("truncation_strategy", "back")),
                bridge_warmup_step=int(bridge_cfg_dict.get("bridge_warmup_step", 0)),
                solver_adapter_name=str(bridge_cfg_dict.get("solver_adapter_name", "Solver Agent")),
                verifier_adapter_name=str(bridge_cfg_dict.get("verifier_adapter_name", "Verifier Agent")),
            )
            print(f"[SoftTokenBridge] enabled: {self.bridge_cfg}")
        else:
            self.bridge_cfg = None

    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0)

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 3, seqlen) -> (3, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices).transpose(0, 1).unsqueeze(1)  # (3, bsz, seqlen) -> (3, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = "multi_modal_inputs" in micro_batch
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outpus_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outpus_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)

            return entropy, log_probs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_micro_batches = data.batch.batch_size[0] // micro_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
        elif use_dynamic_bsz:
            # split using dynamic bsz
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(micro_batch, temperature=temperature, calculate_entropy=calculate_entropy)
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]

        return log_probs, entropys

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        wg_id = data.non_tensor_batch['wg_id'][0]

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        multi_turn = data.meta_info.get("multi_turn", False)

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
        if multi_turn:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if self.config.use_adaptive_ppo_mini_batch_size:
            self.config.ppo_mini_batch_size = data.meta_info.get(f"{wg_id}/ppo_mini_batch_size", self.config.ppo_mini_batch_size)

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        metrics = {}
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, data in enumerate(dataloader):
                # split batch into micro_batches
                mini_batch = data
                if has_multi_modal_inputs:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    # split batch into micro_batches
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for data in micro_batches:
                    # Support all hardwares
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(get_torch_device().current_device()), **data.non_tensor_batch}
                    else:
                        data = data.to(get_torch_device().current_device())  # actor device is cpu when using offload
                    responses = data["responses"]
                    response_length = responses.size(1)
                    attention_mask = data["attention_mask"]
                    if multi_turn:
                        response_mask = data["loss_mask"][:, -response_length:]
                    else:
                        response_mask = attention_mask[:, -response_length:]

                    old_log_prob = data["old_log_probs"]
                    advantages = data["advantages"]

                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    # all return: (bsz, response_length)
                    calculate_entropy = False
                    if entropy_coeff != 0:
                        calculate_entropy = True
                    entropy, log_prob = self._forward_micro_batch(micro_batch=data, temperature=temperature, calculate_entropy=calculate_entropy)

                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = compute_policy_loss(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        cliprange=clip_ratio,
                        cliprange_low=clip_ratio_low,
                        cliprange_high=clip_ratio_high,
                        clip_ratio_c=clip_ratio_c,
                        loss_agg_mode=loss_agg_mode,
                    )

                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        # compute policy loss
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = data["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics[f"actor/{wg_id}/kl_loss"] = kl_loss.detach().item()
                        metrics[f"actor/{wg_id}/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    loss.backward()

                    data = {
                        f"actor/{wg_id}/pg_loss": pg_loss.detach().item(),
                        f"actor/{wg_id}/pg_clipfrac": pg_clipfrac.detach().item(),
                        f"actor/{wg_id}/ppo_kl": ppo_kl.detach().item(),
                        f"actor/{wg_id}/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                    }
                    append_to_dict(metrics, data)

                grad_norm = self._optimizer_step()
                data = {f"actor/{wg_id}/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, data)
        self.actor_optimizer.zero_grad()
        return metrics

    # ------------------------------------------------------------------ #
    # [SoftTokenBridge / Phase B / Expr 3B]                              #
    # Auxiliary loss step. Hard-token GRPO is the main objective; this    #
    # method runs ONCE per global step on the worker that owns both       #
    # solver and verifier LoRA adapters (model_sharing=True).             #
    # ------------------------------------------------------------------ #
    def bridge_step(self, data, global_step: int):
        """Run the soft-token 2-hop bridge auxiliary loss + optimizer step.

        Returns a dict of detached scalar metrics (or empty if disabled).
        Expects `data` to be a DataProto whose .batch holds per-trajectory
        padded tensors with these keys:
            problem_ids, problem_mask,
            attempt_1_ids, attempt_1_mask,
            verifier_instr_ids, verifier_instr_mask,
            critique_1_ids, critique_1_mask,
            solver_2_instr_ids, solver_2_instr_mask,
            attempt_2_ids, attempt_2_mask,
            advantages_traj  (B,) per-trajectory scalar advantage.
        """
        if getattr(self, "bridge_cfg", None) is None or not self.bridge_cfg.enable:
            return {}
        if int(global_step) < int(self.bridge_cfg.bridge_warmup_step):
            return {"bridge/lambda": 0.0, "bridge/skipped_warmup": 1.0,
                    "bridge/global_step": int(global_step)}

        from verl.workers.bridge import compute_bridge_2hop_loss

        self.actor_module.train()

        # Per-step probe: snapshot one lora_A AND one lora_B param per
        # adapter, so post-step delta can show LoRA's zero-B init dynamics
        # (lora_A delta=0 at step 1, becomes nonzero once lora_B != 0).
        # Fires for the first 5 steps only.
        _probe_pre_snapshot = {}  # (adapter_name, tag) -> (param_name, cloned_tensor)
        _probe_count = getattr(self, "_bridge_probe_count", 0)
        _probe_first_n = 5
        if _probe_count < _probe_first_n:
            for tgt_adapter in (self.bridge_cfg.solver_adapter_name, self.bridge_cfg.verifier_adapter_name):
                for tag in ("lora_A", "lora_B"):
                    for n_, p_ in self.actor_module.named_parameters():
                        if tag in n_ and tgt_adapter in n_:
                            _probe_pre_snapshot[(tgt_adapter, tag)] = (n_, p_.detach().clone())
                            break
            print(f"[SoftTokenBridge] PROBE-snapshot step={global_step}: sampled "
                  f"{[f'{a}/{t}' for (a, t) in _probe_pre_snapshot.keys()]}")

        # Gradient checkpointing's recomputed forward verifies dtype/shape
        # against the saved forward; with inputs_embeds + adapter switching
        # this consistency check trips a CheckpointError. Disable for the
        # bridge step and restore at the end. Bridge replays are short
        # (top_k * max_soft_tokens budget), so no-checkpoint memory is fine.
        gc_was_enabled = False
        _gc_target = self.actor_module
        _inner = getattr(self.actor_module, "_fsdp_wrapped_module", self.actor_module)
        _inner = getattr(_inner, "module", _inner)
        if hasattr(_inner, "is_gradient_checkpointing") and _inner.is_gradient_checkpointing:
            gc_was_enabled = True
            _inner.gradient_checkpointing_disable()

        # Reach the underlying PEFT model (FSDP / FSDP2 wrapper).
        peft_model = getattr(self.actor_module, "_fsdp_wrapped_module", self.actor_module)
        peft_model = getattr(peft_model, "module", peft_model)  # in case of an extra wrapper
        if not hasattr(peft_model, "set_adapter"):
            print("[SoftTokenBridge] WARNING: model has no set_adapter; bridge skipped.")
            return {"bridge/lambda": 0.0, "bridge/skipped_no_adapter": 1.0}

        device = next(self.actor_module.parameters()).device

        # Enumerate available peft adapters. Dr.MAS+LoRA with model_sharing=True
        # currently registers only one adapter ("default"); honor that and skip
        # set_adapter() switching - both forwards use the same shared adapter.
        # Both agents will then share the same LoRA parameters; the bridge
        # gradient still flows correctly. (TODO: register two named adapters
        # in fsdp_workers.py for the dual-adapter version of Phase B.)
        available_adapters = set()
        if hasattr(peft_model, "peft_config") and isinstance(peft_model.peft_config, dict):
            available_adapters = set(peft_model.peft_config.keys())

        def _enable_all_lora_grads():
            for n, p in self.actor_module.named_parameters():
                if "lora_" in n:
                    p.requires_grad = True

        def _forward_with_adapter(adapter_name):
            def _fwd(input_ids=None, inputs_embeds=None, attention_mask=None):
                if adapter_name in available_adapters:
                    peft_model.set_adapter(adapter_name)
                # else: fall back to whichever adapter is active.
                _enable_all_lora_grads()
                kwargs = {"attention_mask": attention_mask, "use_cache": False}
                if input_ids is not None:
                    kwargs["input_ids"] = input_ids
                if inputs_embeds is not None:
                    kwargs["inputs_embeds"] = inputs_embeds
                with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
                    out = self.actor_module(**kwargs)
                return out.logits if hasattr(out, "logits") else out
            return _fwd

        if (self.bridge_cfg.solver_adapter_name not in available_adapters
                or self.bridge_cfg.verifier_adapter_name not in available_adapters):
            print(f"[SoftTokenBridge] step={global_step} WARN: named adapters "
                  f"{self.bridge_cfg.solver_adapter_name!r}/{self.bridge_cfg.verifier_adapter_name!r} "
                  f"not in {sorted(available_adapters)} - falling back to single-adapter mode "
                  f"(both forwards use the active adapter; bridge math still valid).")

        # Shared input embedding (solver and verifier share it under model_sharing=True).
        # Under FSDP2 the parameter is a DTensor; materialize to a full local
        # tensor so the bridge's indexing ops (embed_matrix[topk_idx]) work
        # without mixing DTensor/Tensor in distributed operators.
        embed_param = peft_model.get_input_embeddings().weight
        if hasattr(embed_param, "full_tensor"):
            embed_matrix = embed_param.full_tensor()
        else:
            embed_matrix = embed_param

        # Move all bridge tensors to device.
        b = data.batch
        keys = [
            "problem_ids", "problem_mask",
            "attempt_1_ids", "attempt_1_mask",
            "verifier_instr_ids", "verifier_instr_mask",
            "critique_1_ids", "critique_1_mask",
            "solver_2_instr_ids", "solver_2_instr_mask",
            "attempt_2_ids", "attempt_2_mask",
            "advantages_traj",
        ]
        on_dev = {k: b[k].to(device) for k in keys}

        self.actor_optimizer.zero_grad()
        loss, metrics = compute_bridge_2hop_loss(
            cfg=self.bridge_cfg,
            forward_solver=_forward_with_adapter(self.bridge_cfg.solver_adapter_name),
            forward_verifier=_forward_with_adapter(self.bridge_cfg.verifier_adapter_name),
            embed_matrix=embed_matrix,
            problem_ids=on_dev["problem_ids"],
            problem_mask=on_dev["problem_mask"],
            attempt_1_ids=on_dev["attempt_1_ids"],
            attempt_1_mask=on_dev["attempt_1_mask"],
            verifier_instr_ids=on_dev["verifier_instr_ids"],
            verifier_instr_mask=on_dev["verifier_instr_mask"],
            critique_1_ids=on_dev["critique_1_ids"],
            critique_1_mask=on_dev["critique_1_mask"],
            solver_2_instr_ids=on_dev["solver_2_instr_ids"],
            solver_2_instr_mask=on_dev["solver_2_instr_mask"],
            attempt_2_ids=on_dev["attempt_2_ids"],
            attempt_2_mask=on_dev["attempt_2_mask"],
            advantages_traj=on_dev["advantages_traj"],
        )
        loss.backward()

        # ------- Per-adapter grad norm + nonzero-fraction diagnostics -------
        # peft names params like ...lora_A.<adapter>.weight, but the <adapter>
        # token in the path may differ from the original adapter name (peft can
        # normalize). Try multiple variants per adapter and on first call, dump
        # one sample LoRA param name to surface the actual format.
        def _name_variants(s):
            return {s, s.replace(" ", ""), s.replace(" ", "_"), s.lower(), s.lower().replace(" ", "_")}
        solver_variants = _name_variants(self.bridge_cfg.solver_adapter_name)
        verifier_variants = _name_variants(self.bridge_cfg.verifier_adapter_name)
        solver_sq = 0.0
        verifier_sq = 0.0
        unmatched_sq = 0.0
        nonzero_count = 0
        lora_param_count = 0
        sample_lora_name = None
        for n, p in self.actor_module.named_parameters():
            if "lora_" not in n:
                continue
            lora_param_count += 1
            if sample_lora_name is None:
                sample_lora_name = n
            if p.grad is None:
                continue
            g_sq = float((p.grad.detach() ** 2).sum())
            if g_sq > 0.0:
                nonzero_count += 1
            matched = False
            for v in solver_variants:
                if v in n:
                    solver_sq += g_sq
                    matched = True
                    break
            if not matched:
                for v in verifier_variants:
                    if v in n:
                        verifier_sq += g_sq
                        matched = True
                        break
            if not matched:
                unmatched_sq += g_sq
        if not getattr(self, "_bridge_logged_sample", False) and sample_lora_name is not None:
            print(f"[SoftTokenBridge] sample LoRA param name: {sample_lora_name!r}")
            # Dump per-adapter param accounting on the first bridge call. We
            # want to know: does named_parameters() actually yield distinct
            # entries for each adapter, or did FSDP collapse them?
            from collections import Counter
            adapter_hits = Counter()
            unmatched_names = []
            grad_none_count = 0
            grad_nonzero_count = 0
            for n_, p_ in self.actor_module.named_parameters():
                if "lora_" not in n_:
                    continue
                hit = None
                for a in (peft_model.peft_config.keys() if hasattr(peft_model, "peft_config") else []):
                    if a in n_:
                        hit = a; break
                if hit is None:
                    unmatched_names.append(n_)
                else:
                    adapter_hits[hit] += 1
                if p_.grad is None:
                    grad_none_count += 1
                elif float((p_.grad.detach() ** 2).sum()) > 0:
                    grad_nonzero_count += 1
            print(f"[SoftTokenBridge] PROBE: adapter-name hits in named_parameters(): {dict(adapter_hits)}")
            if unmatched_names:
                print(f"[SoftTokenBridge] PROBE: {len(unmatched_names)} unmatched LoRA names; first 3:")
                for u in unmatched_names[:3]:
                    print(f"  - {u}")
            print(f"[SoftTokenBridge] PROBE: grad-None count={grad_none_count}, grad-nonzero count={grad_nonzero_count}")
            # Deeper probe: peft_config keys + module-tree inspection.
            try:
                pc_keys = list(peft_model.peft_config.keys()) if hasattr(peft_model, "peft_config") else []
                print(f"[SoftTokenBridge] PROBE: peft_config.keys() = {pc_keys}")
            except Exception as _e:
                print(f"[SoftTokenBridge] PROBE: peft_config dump failed: {_e}")
            # Walk the underlying peft model and look for the Verifier adapter.
            verifier_modules_found = 0
            for n_, m_ in self.actor_module.named_modules():
                if "Verifier Agent" in n_:
                    verifier_modules_found += 1
            print(f"[SoftTokenBridge] PROBE: named_modules() entries containing 'Verifier Agent' = {verifier_modules_found}")
            # Try walking inside the FSDP wrapper (under-FSDP module tree).
            inner_for_probe = getattr(self.actor_module, "_fsdp_wrapped_module", self.actor_module)
            inner_for_probe = getattr(inner_for_probe, "module", inner_for_probe)
            verif_under_inner = 0
            for n_, m_ in inner_for_probe.named_modules():
                if "Verifier Agent" in n_:
                    verif_under_inner += 1
            print(f"[SoftTokenBridge] PROBE: inside-FSDP named_modules() entries with 'Verifier Agent' = {verif_under_inner}")
            # Total LoRA-pattern named-param count and bytes (including non-Solver):
            total_lora_named = sum(1 for n_, _ in self.actor_module.named_parameters() if "lora_" in n_)
            print(f"[SoftTokenBridge] PROBE: total LoRA-named params in named_parameters() = {total_lora_named}")
            # Sanity: list any params with 'Verifier' anywhere in path.
            verif_named_params = [n_ for n_, _ in self.actor_module.named_parameters() if "Verifier" in n_]
            print(f"[SoftTokenBridge] PROBE: named_parameters() with 'Verifier' in path = {len(verif_named_params)}")
            for u in verif_named_params[:3]:
                print(f"  - {u}")
            # Optimizer composition: which params is it actually tracking?
            # We compare params in the optimizer to all model params and
            # specifically check verifier param presence.
            try:
                opt_param_set = set()
                for g in self.actor_optimizer.param_groups:
                    for p_ in g["params"]:
                        opt_param_set.add(id(p_))
                model_params_total = 0
                opt_params_total = 0
                solver_in_opt = 0
                verifier_in_opt = 0
                solver_total = 0
                verifier_total = 0
                solver_grad_present = 0
                verifier_grad_present = 0
                for n_, p_ in self.actor_module.named_parameters():
                    model_params_total += 1
                    in_opt = id(p_) in opt_param_set
                    if in_opt:
                        opt_params_total += 1
                    if "Solver Agent" in n_:
                        solver_total += 1
                        if in_opt:
                            solver_in_opt += 1
                        if p_.grad is not None and float((p_.grad.detach() ** 2).sum()) > 0:
                            solver_grad_present += 1
                    if "Verifier Agent" in n_:
                        verifier_total += 1
                        if in_opt:
                            verifier_in_opt += 1
                        if p_.grad is not None and float((p_.grad.detach() ** 2).sum()) > 0:
                            verifier_grad_present += 1
                print(f"[SoftTokenBridge] PROBE: model_params_total={model_params_total} optimizer_param_count={opt_params_total}")
                print(f"[SoftTokenBridge] PROBE: solver -- params={solver_total} in_optimizer={solver_in_opt} have_grad>0={solver_grad_present}")
                print(f"[SoftTokenBridge] PROBE: verifier -- params={verifier_total} in_optimizer={verifier_in_opt} have_grad>0={verifier_grad_present}")
            except Exception as _e:
                print(f"[SoftTokenBridge] PROBE: optimizer dump failed: {_e}")
            self._bridge_logged_sample = True
        metrics["bridge/grad_norm_solver_lora"] = solver_sq ** 0.5
        metrics["bridge/grad_norm_verifier_lora"] = verifier_sq ** 0.5
        metrics["bridge/grad_norm_unattributed_lora"] = unmatched_sq ** 0.5
        metrics["bridge/pct_nonzero_lora_grads"] = (nonzero_count / max(1, lora_param_count))
        metrics["bridge/lora_param_count"] = lora_param_count

        grad_norm = self._optimizer_step()
        metrics["bridge/grad_norm"] = float(grad_norm.detach())
        metrics["bridge/global_step"] = int(global_step)

        # Post-step parameter delta probe: compare sampled params against
        # their pre-step snapshot. Authoritative test for "did this adapter
        # actually get an update" - independent of grad-attribution by name.
        if _probe_pre_snapshot:
            current = dict(self.actor_module.named_parameters())
            for (tgt_adapter, tag), (n_pre, t_pre) in _probe_pre_snapshot.items():
                if n_pre in current:
                    delta = float((current[n_pre].detach() - t_pre.to(current[n_pre].device)).norm().item())
                    print(f"[SoftTokenBridge] PROBE-delta step={global_step} adapter={tgt_adapter!r} tag={tag} delta_norm={delta:.6e}")
                else:
                    print(f"[SoftTokenBridge] PROBE-delta step={global_step} adapter={tgt_adapter!r} tag={tag} VANISHED")
            self._bridge_probe_count = _probe_count + 1
        # restore the solver adapter (or the only one) as the active adapter
        # for any subsequent forward.
        if self.bridge_cfg.solver_adapter_name in available_adapters:
            peft_model.set_adapter(self.bridge_cfg.solver_adapter_name)
        # Restore gradient checkpointing if we disabled it.
        if gc_was_enabled and hasattr(_inner, "gradient_checkpointing_enable"):
            _inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.actor_optimizer.zero_grad()
        return metrics
