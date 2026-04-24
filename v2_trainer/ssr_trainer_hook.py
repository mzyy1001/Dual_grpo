"""SSR Training Hook for Dr.MAS Ray Trainer.

This module provides the hook that injects SSR gradient highway into
the Dr.MAS training loop. It sits between advantage computation and
actor update, extracting hidden states from each agent's forward pass
and prepending SSR tokens to the other agent's input.

Design principle: MINIMAL MODIFICATION to Dr.MAS codebase.
We only add a pre-processing step before actor update, and a small
modification to the forward pass to support inputs_embeds + hidden state
extraction.

Architecture during training:
    1. Standard rollout (text-only, unchanged)
    2. Advantage computation (Dr.MAS agent-wise normalization, unchanged)
    3. [NEW] SSR extraction pass: forward each agent → extract hidden states
    4. [NEW] SSR injection: prepend SSR tokens to other agent's inputs_embeds
    5. Actor update with SSR-augmented inputs (gradient flows through SSR)
"""

import torch
import torch.nn as nn
import logging
import os
from typing import Dict, Optional, List
from verl import DataProto

from src.ssr_module import build_ssr_encoder, SSRBase
from src.dual_grpo_integration import extract_hidden_state_for_ssr

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class SSRTrainingHook:
    """Manages SSR encoding/injection during the training update phase.

    Usage in ray_trainer.py:
        # After splitting batch by wg_id:
        multiagent_batch = split_batch_by_wg_ids(batch, unique_wg_ids)
        # SSR hook: extract hidden states and inject SSR tokens
        if ssr_hook is not None:
            multiagent_batch = ssr_hook.inject_ssr(multiagent_batch, actor_rollout_wg)
        # Then proceed with normal actor update
    """

    def __init__(
        self,
        wg_ids: List[str],
        hidden_size: int,
        embed_layer_accessor,  # function: wg_id -> embedding layer
        ssr_strategy: str = "mlp",
        ssr_dim: int = 64,
        n_ssr_tokens: int = 2,
        ssr_loss_weight: float = 0.0,  # weight for auxiliary SSR loss (VQ, autoencoder)
        device: str = "cuda",
        **ssr_kwargs,
    ):
        self.wg_ids = wg_ids
        self.hidden_size = hidden_size
        self.embed_layer_accessor = embed_layer_accessor
        self.ssr_dim = ssr_dim
        self.n_ssr_tokens = n_ssr_tokens
        self.ssr_loss_weight = ssr_loss_weight
        self.device = device

        # Create one SSR encoder per agent (wg_id)
        self.ssr_encoders: Dict[str, SSRBase] = {}
        for wg_id in wg_ids:
            enc = build_ssr_encoder(
                strategy=ssr_strategy,
                hidden_size=hidden_size,
                ssr_dim=ssr_dim,
                n_tokens=n_ssr_tokens,
                embed_dim=hidden_size,
                **ssr_kwargs,
            )
            self.ssr_encoders[wg_id] = enc

        self._ssr_extra_loss = torch.tensor(0.0)

    def to(self, device):
        for enc in self.ssr_encoders.values():
            enc.to(device)
        self.device = device
        return self

    def parameters(self):
        params = []
        for enc in self.ssr_encoders.values():
            params.extend(enc.parameters())
        return params

    def train(self):
        for enc in self.ssr_encoders.values():
            enc.train()

    def eval(self):
        for enc in self.ssr_encoders.values():
            enc.eval()

    def state_dict(self):
        return {wg_id: enc.state_dict() for wg_id, enc in self.ssr_encoders.items()}

    def load_state_dict(self, state_dict):
        for wg_id, sd in state_dict.items():
            if wg_id in self.ssr_encoders:
                self.ssr_encoders[wg_id].load_state_dict(sd)

    def total_params(self):
        return sum(
            sum(p.numel() for p in enc.parameters())
            for enc in self.ssr_encoders.values()
        )

    def extract_hidden_states(
        self,
        wg_id: str,
        sub_batch: DataProto,
        actor_module: nn.Module,
    ) -> torch.Tensor:
        """Run a forward pass to extract last-response-token hidden states.

        This is a lightweight pass with output_hidden_states=True.
        We detach the hidden states from the LLM's computation graph
        (SSR encoder creates its own graph for the SSR→prefix path).

        Returns:
            hidden: (batch_size, hidden_size)
        """
        input_ids = sub_batch.batch["input_ids"]
        attention_mask = sub_batch.batch["attention_mask"]
        position_ids = sub_batch.batch["position_ids"]
        responses = sub_batch.batch["responses"]
        response_length = responses.size(1)

        with torch.no_grad():
            output = actor_module(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                output_hidden_states=True,
            )

        # Get last layer hidden states
        hidden_states = output.hidden_states[-1]  # (batch, seq_len, hidden_size)

        # Extract last response token's hidden state
        response_mask = attention_mask[:, -response_length:]
        last_hidden = extract_hidden_state_for_ssr(hidden_states, response_mask)

        return last_hidden  # (batch, hidden_size), detached from LLM graph

    def encode_ssr_tokens(
        self,
        wg_id: str,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Encode hidden states into SSR prefix tokens.

        This IS in the SSR encoder's computation graph for gradient flow.

        Returns:
            ssr_tokens: (batch, n_ssr_tokens, hidden_size)
        """
        encoder = self.ssr_encoders[wg_id]
        ssr_tokens = encoder(hidden_states)  # (batch, n_tokens, embed_dim)
        self._ssr_extra_loss = encoder.extra_loss()
        return ssr_tokens

    def inject_ssr_into_batch(
        self,
        sub_batch: DataProto,
        ssr_tokens: torch.Tensor,
    ) -> DataProto:
        """Prepend SSR tokens to a batch by storing them for the modified forward pass.

        Instead of modifying input_ids (which would break token alignment),
        we store SSR tokens in the batch's non_tensor_batch for the modified
        _forward_micro_batch to use.
        """
        # Store SSR tokens in the batch for the modified forward pass
        sub_batch.batch["ssr_prefix_tokens"] = ssr_tokens
        return sub_batch

    def get_extra_loss(self) -> torch.Tensor:
        return self._ssr_extra_loss * self.ssr_loss_weight


class SSRAwareForwardMixin:
    """Mixin for DataParallelPPOActor to support SSR prefix tokens.

    Modifies _forward_micro_batch to:
    1. Check for ssr_prefix_tokens in the micro_batch
    2. If present, convert input_ids to inputs_embeds with SSR prefix
    3. Adjust position_ids and attention_mask accordingly
    4. Optionally extract hidden states for SSR encoding

    Usage:
        # Monkey-patch or subclass DataParallelPPOActor
        actor._forward_micro_batch_original = actor._forward_micro_batch
        actor._forward_micro_batch = ssr_aware_forward.__get__(actor)
    """
    pass


def patch_forward_for_ssr(actor):
    """Monkey-patch DataParallelPPOActor to support SSR prefix tokens.

    The patched forward:
    - If 'ssr_prefix_tokens' is in micro_batch: uses inputs_embeds instead of input_ids
    - Otherwise: falls back to original behavior
    """
    original_forward = actor._forward_micro_batch

    def ssr_forward_micro_batch(micro_batch, temperature, calculate_entropy=False):
        if "ssr_prefix_tokens" not in micro_batch:
            return original_forward(micro_batch, temperature, calculate_entropy)

        # Extract SSR tokens and remove from micro_batch to avoid passing to model
        ssr_tokens = micro_batch.pop("ssr_prefix_tokens")  # (bs, n_ssr, embed_dim)
        n_ssr = ssr_tokens.size(1)

        response_length = micro_batch["responses"].size(-1)
        input_ids = micro_batch["input_ids"]
        batch_size, seqlen = input_ids.shape
        attention_mask = micro_batch["attention_mask"]
        position_ids = micro_batch["position_ids"]

        # Get embedding layer from actor module
        model = actor.actor_module
        # Handle FSDP wrapping
        if hasattr(model, 'module'):
            base_model = model.module
        else:
            base_model = model
        # Navigate to embedding layer (works for most HF models)
        if hasattr(base_model, 'model') and hasattr(base_model.model, 'embed_tokens'):
            embed_layer = base_model.model.embed_tokens
        elif hasattr(base_model, 'get_input_embeddings'):
            embed_layer = base_model.get_input_embeddings()
        else:
            raise RuntimeError("Cannot find embedding layer in model")

        # Convert input_ids to embeddings and prepend SSR tokens
        with torch.autocast(device_type=actor.device_name, dtype=torch.bfloat16):
            text_embeds = embed_layer(input_ids)  # (bs, seqlen, embed_dim)

            # Prepend SSR tokens
            inputs_embeds = torch.cat([ssr_tokens, text_embeds], dim=1)  # (bs, n_ssr + seqlen, embed_dim)

            # Extend attention mask
            ssr_mask = torch.ones(batch_size, n_ssr, device=attention_mask.device, dtype=attention_mask.dtype)
            extended_mask = torch.cat([ssr_mask, attention_mask], dim=1)

            # Extend position_ids
            ssr_positions = torch.arange(n_ssr, device=position_ids.device).unsqueeze(0).expand(batch_size, -1)
            extended_positions = torch.cat([ssr_positions, position_ids + n_ssr], dim=1)

            # Forward with inputs_embeds instead of input_ids
            output = base_model(
                inputs_embeds=inputs_embeds,
                attention_mask=extended_mask,
                position_ids=extended_positions,
                use_cache=False,
            )

            logits = output.logits  # (bs, n_ssr + seqlen, vocab_size)
            # Remove SSR positions from logits to align with original sequence
            logits = logits[:, n_ssr:, :]  # (bs, seqlen, vocab_size)

            logits.div_(temperature)
            logits = logits[:, -response_length - 1: -1, :]  # (bs, response_length, vocab_size)

            log_probs = verl_F.logprobs_from_logits(logits, micro_batch["responses"])

            entropy = None
            if calculate_entropy:
                entropy = verl_F.entropy_from_logits(logits)

        return entropy, log_probs

    # Import needed for the patched function
    import verl.utils.torch_functional as verl_F

    actor._forward_micro_batch = ssr_forward_micro_batch
    logger.info("Patched DataParallelPPOActor._forward_micro_batch for SSR support")


def create_ssr_hook_from_config(config, wg_ids, hidden_size, device="cuda"):
    """Create SSR hook from OmegaConf config.

    Expected config keys under config.algorithm.ssr:
        strategy: str = "mlp"
        dim: int = 64
        n_tokens: int = 2
        loss_weight: float = 0.0
        # Strategy-specific kwargs:
        num_codes: int = 32  (for VQ)
        temperature: float = 0.07  (for contrastive)
        recon_weight: float = 0.1  (for autoencoder)
    """
    ssr_config = config.algorithm.get("ssr", None)
    if ssr_config is None:
        return None

    strategy = ssr_config.get("strategy", "mlp")
    ssr_dim = ssr_config.get("dim", 64)
    n_tokens = ssr_config.get("n_tokens", 2)
    loss_weight = ssr_config.get("loss_weight", 0.0)

    # Collect strategy-specific kwargs
    kwargs = {}
    if strategy == "vq":
        kwargs["num_codes"] = ssr_config.get("num_codes", 32)
        kwargs["commitment_cost"] = ssr_config.get("commitment_cost", 0.25)
    elif strategy == "contrastive":
        kwargs["temperature"] = ssr_config.get("temperature", 0.07)
    elif strategy == "attention":
        kwargs["n_heads"] = ssr_config.get("n_heads", 4)
        kwargs["n_queries"] = ssr_config.get("n_queries", 4)
    elif strategy == "autoencoder":
        kwargs["recon_weight"] = ssr_config.get("recon_weight", 0.1)

    hook = SSRTrainingHook(
        wg_ids=wg_ids,
        hidden_size=hidden_size,
        embed_layer_accessor=None,  # Set later when model is available
        ssr_strategy=strategy,
        ssr_dim=ssr_dim,
        n_ssr_tokens=n_tokens,
        ssr_loss_weight=loss_weight,
        device=device,
        **kwargs,
    )

    logger.info(
        f"Created SSR hook: strategy={strategy}, dim={ssr_dim}, "
        f"n_tokens={n_tokens}, params={hook.total_params():,}"
    )
    return hook
