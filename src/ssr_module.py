"""SSR (Structured Semantic Representation) Module for Dual-GRPO.

Lightweight differentiable channel between agents in Dr.MAS framework.
Adds ~200K params per agent on top of the existing LLM backbone.

Usage:
    ssr_enc = SSREncoder(hidden_size=4096, ssr_dim=64, n_tokens=2, embed_dim=4096)

    # After agent generates response:
    hidden_state = llm_output.hidden_states[-1][:, -1, :]  # last token
    ssr_tokens = ssr_enc(hidden_state)  # (batch, n_tokens, embed_dim)

    # Prepend to next agent's input:
    next_input = torch.cat([ssr_tokens, text_embeddings], dim=1)
"""

import torch
import torch.nn as nn


class SSREncoder(nn.Module):
    """Encode LLM hidden state into SSR prefix tokens.

    hidden_state (hidden_size) → bottleneck (ssr_dim) → prefix tokens (n_tokens × embed_dim)

    The bottleneck forces compression of task-relevant information.
    The prefix tokens are prepended to the receiving agent's input,
    allowing standard attention to handle the fusion.
    """

    def __init__(
        self,
        hidden_size: int,      # LLM hidden dimension (e.g., 4096 for Qwen3-8B)
        ssr_dim: int = 64,     # SSR bottleneck dimension
        n_tokens: int = 2,     # Number of SSR prefix tokens
        embed_dim: int = None, # LLM embedding dimension (defaults to hidden_size)
    ):
        super().__init__()
        if embed_dim is None:
            embed_dim = hidden_size

        self.n_tokens = n_tokens
        self.ssr_dim = ssr_dim

        # Encoder: hidden_state → bottleneck
        self.encoder = nn.Sequential(
            nn.Linear(hidden_size, ssr_dim * 4),
            nn.GELU(),
            nn.Linear(ssr_dim * 4, ssr_dim),
            nn.LayerNorm(ssr_dim),
        )

        # Projector: bottleneck → n_tokens × embed_dim
        self.projector = nn.Linear(ssr_dim, n_tokens * embed_dim)
        self.embed_dim = embed_dim

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_state: (batch, hidden_size) — last token's hidden state

        Returns:
            ssr_tokens: (batch, n_tokens, embed_dim) — prefix tokens for next agent
        """
        z = self.encoder(hidden_state)                    # (batch, ssr_dim)
        tokens = self.projector(z)                        # (batch, n_tokens * embed_dim)
        tokens = tokens.view(-1, self.n_tokens, self.embed_dim)  # (batch, n_tokens, embed_dim)
        return tokens

    def get_ssr_vector(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """Get the bottleneck SSR vector (for analysis/logging)."""
        return self.encoder(hidden_state)


class SSRDecoder(nn.Module):
    """Decode SSR tokens back to a hidden representation.

    Used when we need to explicitly fuse SSR with the receiving agent's state
    rather than using prefix attention.
    """

    def __init__(self, embed_dim: int, hidden_size: int, n_tokens: int = 2):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(n_tokens * embed_dim, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.n_tokens = n_tokens

    def forward(self, ssr_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ssr_tokens: (batch, n_tokens, embed_dim)

        Returns:
            hidden: (batch, hidden_size)
        """
        flat = ssr_tokens.view(ssr_tokens.size(0), -1)  # (batch, n_tokens * embed_dim)
        return self.decoder(flat)


def count_ssr_params(hidden_size: int, ssr_dim: int = 64, n_tokens: int = 2) -> int:
    """Count total new parameters added by SSR module."""
    encoder_params = hidden_size * ssr_dim * 4 + ssr_dim * 4  # first linear
    encoder_params += ssr_dim * 4 * ssr_dim + ssr_dim          # second linear
    encoder_params += ssr_dim * 2                                # layernorm
    projector_params = ssr_dim * n_tokens * hidden_size + n_tokens * hidden_size  # projector
    return encoder_params + projector_params


if __name__ == "__main__":
    # Test with Qwen3-8B dimensions
    for model_name, h_size in [("Qwen2.5-0.5B", 896), ("Qwen3-8B", 4096)]:
        enc = SSREncoder(h_size, ssr_dim=64, n_tokens=2)
        x = torch.randn(4, h_size)
        tokens = enc(x)
        print(f"{model_name}: input={x.shape} → SSR tokens={tokens.shape}")
        print(f"  SSR params: {sum(p.numel() for p in enc.parameters()):,}")
        print(f"  SSR vector: {enc.get_ssr_vector(x).shape}")

        # Test gradient flow
        x.requires_grad_(True)
        tokens = enc(x)
        loss = tokens.sum()
        loss.backward()
        print(f"  Gradient flows: {x.grad is not None and x.grad.abs().sum() > 0}")
