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
from src.ssr_module import build_ssr_encoder, SSRBase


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
        ssr_strategy: str = "mlp",
        device: str = "cuda",
        **ssr_kwargs,
    ):
        self.agent_ids = agent_ids
        self.ssr_dim = ssr_dim
        self.n_ssr_tokens = n_ssr_tokens
        self.ssr_strategy = ssr_strategy

        # Create SSR encoder per agent using strategy factory
        self.ssr_encoders: Dict[str, SSRBase] = {}
        for agent_id in agent_ids:
            h_size = hidden_sizes[agent_id]
            enc = build_ssr_encoder(
                strategy=ssr_strategy,
                hidden_size=h_size,
                ssr_dim=ssr_dim,
                n_tokens=n_ssr_tokens,
                embed_dim=h_size,  # project back to model's embedding dim
                **ssr_kwargs,
            ).to(device)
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

    def extra_loss(self) -> torch.Tensor:
        """Aggregate auxiliary losses from all SSR encoders (VQ commitment, reconstruction, etc.)."""
        total = torch.tensor(0.0, device=self.device)
        for enc in self.ssr_encoders.values():
            total = total + enc.extra_loss()
        return total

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

    def named_parameters(self):
        """Return named parameters for logging/debugging."""
        for agent_id, enc in self.ssr_encoders.items():
            for name, param in enc.named_parameters():
                yield f"ssr.{agent_id}.{name}", param

    def train(self):
        for enc in self.ssr_encoders.values():
            enc.train()

    def eval(self):
        for enc in self.ssr_encoders.values():
            enc.eval()

    def state_dict(self):
        return {k: v.state_dict() for k, v in self.ssr_encoders.items()}

    def load_state_dict(self, state_dict):
        for k, v in state_dict.items():
            self.ssr_encoders[k].load_state_dict(v)

    def total_params(self):
        return sum(sum(p.numel() for p in enc.parameters()) for enc in self.ssr_encoders.values())


def prepend_ssr_to_embeds(
    input_ids: torch.Tensor,       # (batch, seq_len)
    attention_mask: torch.Tensor,   # (batch, seq_len)
    position_ids: torch.Tensor,     # (batch, seq_len)
    ssr_tokens: torch.Tensor,       # (batch, n_ssr, embed_dim)
    embed_layer: nn.Module,         # LLM's embedding layer
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepend SSR tokens to the input in embedding space.

    Returns:
        inputs_embeds: (batch, n_ssr + seq_len, embed_dim)
        attention_mask: (batch, n_ssr + seq_len)
        position_ids: (batch, n_ssr + seq_len)
    """
    text_embeds = embed_layer(input_ids)  # (batch, seq_len, embed_dim)
    n_ssr = ssr_tokens.size(1)

    # Concatenate: [SSR_tokens, text_embeddings]
    combined_embeds = torch.cat([ssr_tokens, text_embeds], dim=1)

    # Extend attention mask
    ssr_mask = torch.ones(
        input_ids.size(0), n_ssr,
        device=attention_mask.device, dtype=attention_mask.dtype
    )
    combined_mask = torch.cat([ssr_mask, attention_mask], dim=1)

    # Extend position_ids: SSR tokens get positions 0..n_ssr-1, text shifted by n_ssr
    ssr_positions = torch.arange(n_ssr, device=position_ids.device).unsqueeze(0).expand(input_ids.size(0), -1)
    text_positions = position_ids + n_ssr
    combined_positions = torch.cat([ssr_positions, text_positions], dim=1)

    return combined_embeds, combined_mask, combined_positions


def extract_hidden_state_for_ssr(
    hidden_states: torch.Tensor,    # (batch, seq_len, hidden_size) or (total_nnz, hidden_size)
    response_mask: torch.Tensor = None,  # (batch, seq_len)
    cu_seqlens: torch.Tensor = None,     # for packed sequences
) -> torch.Tensor:
    """Extract the hidden state of the last generated token for SSR encoding.

    Supports both padded and packed (ring-attention) formats.

    Returns:
        hidden: (batch, hidden_size) — last generated token's hidden state
    """
    if cu_seqlens is not None:
        # Packed format: cu_seqlens marks sequence boundaries
        # Last token of each sequence is at cu_seqlens[i+1] - 1
        batch_size = len(cu_seqlens) - 1
        indices = cu_seqlens[1:] - 1  # (batch,)
        return hidden_states[indices]  # (batch, hidden_size)

    if response_mask is not None:
        # Padded format: find last response token per batch item
        seq_lengths = response_mask.sum(dim=-1).long() - 1  # (batch,)
        batch_size = hidden_states.size(0)
        last_hidden = hidden_states[
            torch.arange(batch_size, device=hidden_states.device),
            seq_lengths
        ]
        return last_hidden

    # Fallback: use last token
    return hidden_states[:, -1, :]
