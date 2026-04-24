"""SSR (Structured Semantic Representation) Module — Multiple Encoding Strategies.

Different ways to encode inter-agent semantic information into a compact
differentiable vector. Each strategy trades off information capacity vs
compression quality.

Strategies:
1. MLP Bottleneck  — simple projection through nonlinear bottleneck
2. VQ-SSR          — vector-quantized (discrete codebook + STE)
3. Attention Pool   — multi-head attention over all hidden states → compressed
4. Contrastive SSR — trained with contrastive objective for semantic clustering
5. PCA/Linear      — simple linear projection (ablation baseline)
6. Autoencoder SSR — encode-decode with reconstruction loss for regularization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SSRBase(nn.Module):
    """Base class for all SSR encoding strategies."""

    def __init__(self, hidden_size: int, ssr_dim: int, n_tokens: int, embed_dim: int = None):
        super().__init__()
        self.hidden_size = hidden_size
        self.ssr_dim = ssr_dim
        self.n_tokens = n_tokens
        self.embed_dim = embed_dim or hidden_size

        # All strategies share the same projector: ssr_dim → prefix tokens
        self.projector = nn.Linear(ssr_dim, n_tokens * self.embed_dim)

    def encode(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """Encode hidden state to SSR vector. Override in subclass."""
        raise NotImplementedError

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """hidden_state → SSR vector → prefix tokens."""
        z = self.encode(hidden_state)                              # (batch, ssr_dim)
        tokens = self.projector(z)                                 # (batch, n_tokens * embed_dim)
        return tokens.view(-1, self.n_tokens, self.embed_dim)      # (batch, n_tokens, embed_dim)

    def get_ssr_vector(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """Get the bottleneck vector for analysis."""
        return self.encode(hidden_state)

    def extra_loss(self) -> torch.Tensor:
        """Return auxiliary loss (e.g., VQ commitment, reconstruction). Default: 0."""
        return torch.tensor(0.0)


# ============================================================
# Strategy 1: MLP Bottleneck (default, from prior work)
# ============================================================
class MLPBottleneck(SSRBase):
    """Two-layer MLP with GELU and LayerNorm.
    Simple, fast, proven in prior SSR experiments.
    """
    def __init__(self, hidden_size, ssr_dim=64, n_tokens=2, embed_dim=None):
        super().__init__(hidden_size, ssr_dim, n_tokens, embed_dim)
        self.encoder = nn.Sequential(
            nn.Linear(hidden_size, ssr_dim * 4),
            nn.GELU(),
            nn.Linear(ssr_dim * 4, ssr_dim),
            nn.LayerNorm(ssr_dim),
        )

    def encode(self, hidden_state):
        return self.encoder(hidden_state)


# ============================================================
# Strategy 2: VQ-SSR (Vector Quantized — discrete codebook)
# ============================================================
class VQBottleneck(SSRBase):
    """Vector-quantized SSR with learnable codebook.
    Continuous during training (STE), discrete at eval.
    Forces the SSR to learn a finite vocabulary of semantic concepts.
    """
    def __init__(self, hidden_size, ssr_dim=64, n_tokens=2, embed_dim=None,
                 num_codes=32, commitment_cost=0.25, ema_decay=0.99):
        super().__init__(hidden_size, ssr_dim, n_tokens, embed_dim)
        self.num_codes = num_codes
        self.commitment_cost = commitment_cost

        self.pre_encoder = nn.Sequential(
            nn.Linear(hidden_size, ssr_dim * 4), nn.GELU(),
            nn.Linear(ssr_dim * 4, ssr_dim),
        )
        self.codebook = nn.Embedding(num_codes, ssr_dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / num_codes, 1.0 / num_codes)

        self._vq_loss = torch.tensor(0.0)

    def encode(self, hidden_state):
        z_e = self.pre_encoder(hidden_state)  # (batch, ssr_dim)

        # Find nearest codebook entry
        distances = (z_e.pow(2).sum(-1, keepdim=True)
                     + self.codebook.weight.pow(2).sum(-1)
                     - 2 * z_e @ self.codebook.weight.t())
        indices = distances.argmin(-1)
        z_q = self.codebook(indices)

        # STE: gradient through z_e, value of z_q
        self._vq_loss = (F.mse_loss(z_e.detach(), z_q)
                         + self.commitment_cost * F.mse_loss(z_e, z_q.detach()))

        if self.training:
            return z_e + (z_q - z_e).detach()
        else:
            return z_q

    def extra_loss(self):
        return self._vq_loss


# ============================================================
# Strategy 3: Attention Pooling (multi-head attention over sequence)
# ============================================================
class AttentionPool(SSRBase):
    """Use learnable query tokens to attend over the FULL hidden sequence.

    Instead of just the last token, attends over all positions.
    Captures global sentence semantics through cross-attention.
    Requires the full hidden states (seq_len, hidden_size), not just last token.
    """
    def __init__(self, hidden_size, ssr_dim=64, n_tokens=2, embed_dim=None,
                 n_heads=4, n_queries=4):
        super().__init__(hidden_size, ssr_dim, n_tokens, embed_dim)
        self.n_queries = n_queries

        # Learnable query tokens
        self.queries = nn.Parameter(torch.randn(1, n_queries, hidden_size) * 0.02)

        # Cross-attention: queries attend to hidden states
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=n_heads, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_size)

        # Pool queries → ssr_dim
        self.pool = nn.Sequential(
            nn.Linear(n_queries * hidden_size, ssr_dim * 4), nn.GELU(),
            nn.Linear(ssr_dim * 4, ssr_dim), nn.LayerNorm(ssr_dim),
        )

        # Flag: this encoder needs full sequence, not just last token
        self.needs_full_sequence = True

    def encode(self, hidden_states):
        """
        Args:
            hidden_states: (batch, seq_len, hidden_size) — full sequence!
                           OR (batch, hidden_size) — falls back to single token
        """
        if hidden_states.dim() == 2:
            hidden_states = hidden_states.unsqueeze(1)  # (batch, 1, hidden_size)

        batch = hidden_states.size(0)
        queries = self.queries.expand(batch, -1, -1)  # (batch, n_queries, hidden_size)

        attended, _ = self.attn(queries, hidden_states, hidden_states)  # (batch, n_queries, hidden_size)
        attended = self.norm(attended + queries)  # residual + norm

        pooled = attended.reshape(batch, -1)  # (batch, n_queries * hidden_size)
        return self.pool(pooled)                # (batch, ssr_dim)


# ============================================================
# Strategy 4: Contrastive SSR (semantic clustering via InfoNCE)
# ============================================================
class ContrastiveSSR(SSRBase):
    """SSR with contrastive regularization.

    Same MLP architecture, but adds an InfoNCE loss that encourages
    SSR vectors from the same task/prompt to be similar, and from
    different tasks to be dissimilar. Forces semantic clustering.
    """
    def __init__(self, hidden_size, ssr_dim=64, n_tokens=2, embed_dim=None,
                 temperature=0.07):
        super().__init__(hidden_size, ssr_dim, n_tokens, embed_dim)
        self.temperature = temperature

        self.encoder = nn.Sequential(
            nn.Linear(hidden_size, ssr_dim * 4), nn.GELU(),
            nn.Linear(ssr_dim * 4, ssr_dim), nn.LayerNorm(ssr_dim),
        )

        # Projection head for contrastive loss (discarded at eval)
        self.contrast_head = nn.Sequential(
            nn.Linear(ssr_dim, ssr_dim), nn.GELU(), nn.Linear(ssr_dim, ssr_dim),
        )

        self._contrastive_loss = torch.tensor(0.0)
        self._last_z = None

    def encode(self, hidden_state):
        z = self.encoder(hidden_state)
        self._last_z = z
        return z

    def compute_contrastive_loss(self, z_batch: torch.Tensor, group_ids: torch.Tensor):
        """InfoNCE: same group_id = positive pair, different = negative.

        Args:
            z_batch: (batch, ssr_dim) — SSR vectors
            group_ids: (batch,) — prompt/task identifiers
        """
        proj = self.contrast_head(z_batch)
        proj = F.normalize(proj, dim=-1)

        # Cosine similarity matrix
        sim = proj @ proj.t() / self.temperature  # (batch, batch)

        # Positive mask: same group_id
        pos_mask = (group_ids.unsqueeze(0) == group_ids.unsqueeze(1)).float()
        pos_mask.fill_diagonal_(0)

        if pos_mask.sum() == 0:
            self._contrastive_loss = torch.tensor(0.0, device=z_batch.device)
            return

        # InfoNCE
        exp_sim = torch.exp(sim)
        log_prob = sim - torch.log(exp_sim.sum(dim=-1, keepdim=True))
        loss = -(log_prob * pos_mask).sum() / pos_mask.sum()
        self._contrastive_loss = loss

    def extra_loss(self):
        return self._contrastive_loss


# ============================================================
# Strategy 5: Linear Projection (minimal baseline)
# ============================================================
class LinearProjection(SSRBase):
    """Single linear layer — ablation baseline.
    Tests whether the bottleneck structure matters.
    """
    def __init__(self, hidden_size, ssr_dim=64, n_tokens=2, embed_dim=None):
        super().__init__(hidden_size, ssr_dim, n_tokens, embed_dim)
        self.linear = nn.Linear(hidden_size, ssr_dim)

    def encode(self, hidden_state):
        return self.linear(hidden_state)


# ============================================================
# Strategy 6: Autoencoder SSR (reconstruction regularization)
# ============================================================
class AutoencoderSSR(SSRBase):
    """Encode + decode with reconstruction loss.

    The reconstruction objective ensures the SSR vector retains
    sufficient information about the hidden state, preventing
    information collapse in the bottleneck.
    """
    def __init__(self, hidden_size, ssr_dim=64, n_tokens=2, embed_dim=None,
                 recon_weight=0.1):
        super().__init__(hidden_size, ssr_dim, n_tokens, embed_dim)
        self.recon_weight = recon_weight

        self.encoder = nn.Sequential(
            nn.Linear(hidden_size, ssr_dim * 4), nn.GELU(),
            nn.Linear(ssr_dim * 4, ssr_dim), nn.LayerNorm(ssr_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(ssr_dim, ssr_dim * 4), nn.GELU(),
            nn.Linear(ssr_dim * 4, hidden_size),
        )

        self._recon_loss = torch.tensor(0.0)
        self._last_input = None

    def encode(self, hidden_state):
        self._last_input = hidden_state.detach()
        return self.encoder(hidden_state)

    def extra_loss(self):
        if self._last_input is None:
            return torch.tensor(0.0)
        z = self.encoder(self._last_input)
        recon = self.decoder(z)
        return self.recon_weight * F.mse_loss(recon, self._last_input)


# ============================================================
# Factory
# ============================================================
SSR_STRATEGIES = {
    "mlp": MLPBottleneck,
    "vq": VQBottleneck,
    "attention": AttentionPool,
    "contrastive": ContrastiveSSR,
    "linear": LinearProjection,
    "autoencoder": AutoencoderSSR,
}


def build_ssr_encoder(
    strategy: str = "mlp",
    hidden_size: int = 4096,
    ssr_dim: int = 64,
    n_tokens: int = 2,
    embed_dim: int = None,
    **kwargs,
) -> SSRBase:
    """Factory function to create SSR encoder by strategy name."""
    if strategy not in SSR_STRATEGIES:
        raise ValueError(f"Unknown SSR strategy: {strategy}. Available: {list(SSR_STRATEGIES.keys())}")
    return SSR_STRATEGIES[strategy](hidden_size, ssr_dim, n_tokens, embed_dim, **kwargs)


if __name__ == "__main__":
    h_size = 896  # Qwen2.5-0.5B

    print("SSR Encoding Strategies Comparison")
    print("=" * 60)

    for name in SSR_STRATEGIES:
        kwargs = {}
        if name == "vq":
            kwargs = {"num_codes": 32}
        elif name == "contrastive":
            kwargs = {"temperature": 0.07}
        elif name == "attention":
            kwargs = {"n_heads": 4, "n_queries": 4}
        elif name == "autoencoder":
            kwargs = {"recon_weight": 0.1}

        enc = build_ssr_encoder(name, h_size, ssr_dim=64, n_tokens=2, **kwargs)
        x = torch.randn(4, h_size, requires_grad=True)

        # Attention pool needs full sequence
        if hasattr(enc, 'needs_full_sequence') and enc.needs_full_sequence:
            x_input = torch.randn(4, 32, h_size, requires_grad=True)
        else:
            x_input = x

        tokens = enc(x_input)
        loss = tokens.sum() + enc.extra_loss()
        loss.backward()

        params = sum(p.numel() for p in enc.parameters())
        grad_ok = x_input.grad is not None and x_input.grad.abs().sum() > 0
        print(f"  {name:<15} params={params:>10,}  tokens={tuple(tokens.shape)}  "
              f"extra_loss={enc.extra_loss().item():.4f}  grad={grad_ok}")
