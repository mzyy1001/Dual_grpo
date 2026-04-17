"""Dual-GRPO Integration: SSR channel integration points for Dr.MAS.

This module provides the hooks needed to add SSR prefix tokens
to the Dr.MAS multi-agent pipeline. Three integration points:

1. GENERATION: After agent generates, extract hidden state → SSR tokens
2. RECEPTION: Before next agent processes, prepend SSR tokens to input
3. TRAINING: Keep SSR in computation graph during PPO update

The changes are minimal — we modify the agent's `call()` method to:
(a) return hidden states alongside text
(b) accept SSR tokens as additional input
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
from src.ssr_module import SSREncoder


class DualGRPOManager:
    """Manages SSR channels between agents in the multi-agent pipeline.

    Sits between the orchestration layer and the agent layer.
    Stores SSR tokens from each agent and provides them to the next.
    """

    def __init__(
        self,
        agent_ids: List[str],
        hidden_sizes: Dict[str, int],  # {agent_id: LLM hidden_size}
        ssr_dim: int = 64,
        n_ssr_tokens: int = 2,
        device: str = "cuda",
    ):
        self.agent_ids = agent_ids
        self.ssr_dim = ssr_dim
        self.n_ssr_tokens = n_ssr_tokens

        # Create SSR encoder per agent
        self.ssr_encoders = {}
        for agent_id in agent_ids:
            h_size = hidden_sizes[agent_id]
            enc = SSREncoder(h_size, ssr_dim, n_ssr_tokens, h_size).to(device)
            self.ssr_encoders[agent_id] = enc

        # Buffer: stores last SSR tokens per agent per batch item
        self.ssr_buffer: Dict[str, Optional[torch.Tensor]] = {
            agent_id: None for agent_id in agent_ids
        }

        self.device = device

    def encode_ssr(
        self,
        agent_id: str,
        hidden_states: torch.Tensor,  # (batch, hidden_size) — last token hidden
    ) -> torch.Tensor:
        """Encode agent's hidden state into SSR prefix tokens.

        Called AFTER agent generates its response.
        Stores tokens in buffer for the next agent.
        """
        encoder = self.ssr_encoders[agent_id]
        ssr_tokens = encoder(hidden_states)  # (batch, n_tokens, embed_dim)
        self.ssr_buffer[agent_id] = ssr_tokens  # Keep in graph!
        return ssr_tokens

    def get_ssr_for_agent(
        self,
        receiving_agent_id: str,
        batch_size: int,
    ) -> Optional[torch.Tensor]:
        """Get SSR tokens from OTHER agents to prepend to this agent's input.

        Returns concatenated SSR tokens from all agents except the receiver.
        """
        other_tokens = []
        for agent_id in self.agent_ids:
            if agent_id != receiving_agent_id and self.ssr_buffer[agent_id] is not None:
                other_tokens.append(self.ssr_buffer[agent_id])

        if not other_tokens:
            return None

        # Concatenate SSR tokens from all senders
        return torch.cat(other_tokens, dim=1)  # (batch, n_senders * n_tokens, embed_dim)

    def clear_buffer(self):
        """Clear SSR buffer at the start of each episode."""
        for agent_id in self.agent_ids:
            self.ssr_buffer[agent_id] = None

    def parameters(self):
        """Return all SSR encoder parameters for optimizer."""
        params = []
        for enc in self.ssr_encoders.values():
            params.extend(enc.parameters())
        return params

    def state_dict(self):
        return {k: v.state_dict() for k, v in self.ssr_encoders.items()}

    def load_state_dict(self, state_dict):
        for k, v in state_dict.items():
            self.ssr_encoders[k].load_state_dict(v)

    def total_params(self):
        return sum(sum(p.numel() for p in enc.parameters()) for enc in self.ssr_encoders.values())


def prepend_ssr_to_input_ids(
    input_ids: torch.Tensor,       # (batch, seq_len)
    attention_mask: torch.Tensor,  # (batch, seq_len)
    ssr_tokens: torch.Tensor,      # (batch, n_ssr, embed_dim)
    embed_layer: nn.Embedding,     # LLM's embedding layer
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Prepend SSR tokens to the input by replacing them in embedding space.

    Since SSR tokens are already in embedding space, we:
    1. Embed the text input_ids normally
    2. Prepend SSR tokens
    3. Return combined embeddings + updated attention mask

    This requires modifying the model's forward pass to accept
    inputs_embeds instead of input_ids.
    """
    text_embeds = embed_layer(input_ids)  # (batch, seq_len, embed_dim)
    n_ssr = ssr_tokens.size(1)

    # Concatenate: [SSR_tokens, text_embeddings]
    combined_embeds = torch.cat([ssr_tokens, text_embeds], dim=1)

    # Extend attention mask
    ssr_mask = torch.ones(input_ids.size(0), n_ssr, device=attention_mask.device, dtype=attention_mask.dtype)
    combined_mask = torch.cat([ssr_mask, attention_mask], dim=1)

    return combined_embeds, combined_mask


def extract_hidden_state_for_ssr(
    model_output,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Extract the hidden state of the last generated token for SSR encoding.

    Args:
        model_output: HuggingFace model output with hidden_states
        response_mask: (batch, seq_len) mask for generated tokens

    Returns:
        hidden: (batch, hidden_size) — last generated token's hidden state
    """
    hidden_states = model_output.hidden_states[-1]  # (batch, seq_len, hidden_size)

    # Find last token position per batch item
    seq_lengths = response_mask.sum(dim=-1).long() - 1  # (batch,)
    batch_size = hidden_states.size(0)

    last_hidden = hidden_states[
        torch.arange(batch_size, device=hidden_states.device),
        seq_lengths
    ]  # (batch, hidden_size)

    return last_hidden
