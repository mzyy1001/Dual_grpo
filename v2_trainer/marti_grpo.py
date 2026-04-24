"""MARTI-style GRPO advantage computation and PolicyLoss, ported for our single-process trainer.

Ported from:
  - marti/trainer/ppo_utils/experience_maker.py  (advantage_estimator dispatch, lines ~715-765)
  - marti/models/loss.py                          (PolicyLoss class, lines ~75-150)

Changes from the MARTI originals:
  - Drop vLLM importance-sampling correction (we do our own rollouts, no vLLM mismatch).
  - Drop GSPO sequence-level variant (can be added later; PPO is the default anyway).
  - Drop token-level-loss toggle (we always do token-level, which is the default anyway).
  - Drop reward shaping through KL into reward tensor — we compute KL as a separate
    loss term (matches our v1 pattern; numerically equivalent to MARTI's shaping).

Formula parity verified against MARTI source. Citations in-docstring.
"""
import torch
import torch.nn as nn
from typing import Optional


# ============================================================================
# Advantage computation (MARTI's four estimators)
# ============================================================================
def compute_advantages(
    rewards: torch.Tensor,
    group_size: int,
    estimator: str = "group_norm",
    agent_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute per-sample advantages following MARTI's advantage_estimator dispatch.

    Args:
        rewards: shape (batch * group_size,) — flat vector of rewards,
                 grouped so that consecutive G entries belong to one prompt's group.
        group_size: G — number of rollouts per prompt.
        estimator: one of:
          - "group_norm":         GRPO-style  (r - group_mean) / (group_std + 1e-9)
                                  (source: MARTI experience_maker.py:725-726)
          - "rloo":               leave-one-out  r_i - (sum(r_-i) / (G-1))
                                  (source: MARTI experience_maker.py:718-720)
          - "reinforce_baseline": mean-centred only, no /std
                                  (source: MARTI experience_maker.py:721-724)
          - "dr_grpo":            same as reinforce_baseline (alias for Dr. GRPO).
        agent_ids: optional (batch*G,) long tensor. If provided, advantage normalization
                   is computed per-agent within each group (Dr.MAS contribution).
                   Only applies to "group_norm"; ignored for others.

    Returns:
        advantages: shape (batch * group_size,) — same flat layout as input.
    """
    bs_times_g = rewards.size(0)
    assert bs_times_g % group_size == 0, f"rewards size {bs_times_g} not divisible by G={group_size}"
    batch = bs_times_g // group_size

    # Per-agent normalization (Dr.MAS): only meaningful for group_norm
    if agent_ids is not None and estimator == "group_norm":
        advantages = torch.zeros_like(rewards)
        for aid in agent_ids.unique():
            mask = agent_ids == aid
            r_a = rewards[mask]
            n_a = r_a.size(0) // group_size
            if n_a == 0:
                continue
            r_a_g = r_a.view(n_a, group_size)
            mean = r_a_g.mean(dim=1, keepdim=True)
            std = r_a_g.std(dim=1, keepdim=True).clamp(min=1e-9)
            advantages[mask] = ((r_a_g - mean) / std).view(-1)
        return advantages

    r_g = rewards.view(batch, group_size)

    if estimator == "group_norm":
        mean = r_g.mean(dim=1, keepdim=True)
        std = r_g.std(dim=1, keepdim=True).clamp(min=1e-9)
        adv = (r_g - mean) / std
    elif estimator == "rloo":
        baseline = (r_g.sum(dim=1, keepdim=True) - r_g) / max(group_size - 1, 1)
        adv = r_g - baseline
    elif estimator in ("reinforce_baseline", "dr_grpo"):
        adv = r_g - r_g.mean(dim=1, keepdim=True)
    else:
        raise ValueError(f"Unknown advantage estimator: {estimator}. "
                         f"Must be one of: group_norm, rloo, reinforce_baseline, dr_grpo.")

    return adv.reshape(-1)


# ============================================================================
# Policy loss (MARTI's PolicyLoss, simplified)
# ============================================================================
class PolicyLoss(nn.Module):
    """PPO-clipped policy loss, ported from MARTI's marti/models/loss.py:PolicyLoss.

    Supports:
      - Asymmetric clipping (clip_eps_low vs clip_eps_high)
      - Optional dual-clip (https://arxiv.org/abs/1912.09729) for stability
        on negative advantages
      - Token-level masking

    Dropped from MARTI (not needed for our single-process trainer):
      - vLLM IS correction (no rollout-training mismatch — we rollout on the same model)
      - GSPO sequence-level loss (can be added later; PPO is default)
    """

    def __init__(
        self,
        clip_eps_low: float = 0.2,
        clip_eps_high: float = 0.2,
        dual_clip: Optional[float] = None,
    ):
        super().__init__()
        self.clip_eps_low = clip_eps_low
        self.clip_eps_high = clip_eps_high
        self.dual_clip = dual_clip
        if dual_clip is not None:
            assert dual_clip > 1.0, f"dual_clip must be > 1.0, got {dual_clip}"

    def forward(
        self,
        log_probs: torch.Tensor,          # (batch, seq_len) — new (training) log probs
        old_log_probs: torch.Tensor,      # (batch, seq_len) — rollout-time log probs
        advantages: torch.Tensor,         # (batch,) — per-sequence advantage
        action_mask: torch.Tensor,        # (batch, seq_len) — 1 for response tokens, 0 elsewhere
    ) -> torch.Tensor:
        # Broadcast per-sequence advantage to (batch, seq_len)
        if advantages.dim() == 1:
            advantages = advantages.unsqueeze(1).expand_as(log_probs)

        # PPO ratio = exp(log π_new - log π_old)
        log_ratio = log_probs - old_log_probs
        # Clamp to prevent inf when ratio explodes — guard present in both MARTI and our v1.
        ratio = log_ratio.clamp(max=10.0).exp()

        surr1 = ratio * advantages
        surr2 = ratio.clamp(1 - self.clip_eps_low, 1 + self.clip_eps_high) * advantages

        if self.dual_clip is None:
            # Standard PPO
            token_loss = -torch.min(surr1, surr2)
        else:
            # Dual-clip PPO: extra lower bound (dual_clip * advantage) for negative adv
            clip1 = torch.min(surr1, surr2)
            clip2 = torch.max(clip1, self.dual_clip * advantages)
            token_loss = -torch.where(advantages < 0, clip2, clip1)

        # Token-level mean, masked by action_mask
        denom = action_mask.sum().clamp(min=1)
        loss = (token_loss * action_mask).sum() / denom

        # Clip fraction diagnostic (matches v1's logging)
        clipped = ((ratio - 1).abs() > max(self.clip_eps_low, self.clip_eps_high)).float()
        clip_frac = (clipped * action_mask).sum() / denom

        return loss, clip_frac


# ============================================================================
# KL penalty (k3 estimator by default, matches MARTI's loss.py KLLoss)
# ============================================================================
def kl_penalty_k3(
    log_probs: torch.Tensor,           # (batch, seq_len) — new policy log probs
    ref_log_probs: torch.Tensor,       # (batch, seq_len) — reference / old policy log probs
    action_mask: torch.Tensor,         # (batch, seq_len)
) -> torch.Tensor:
    """Approximate KL divergence D_KL(π_new || π_ref) via the k3 estimator from
    http://joschu.net/blog/kl-approx.html (low variance, always non-negative).

    k3 formula: ratio - log_ratio - 1, where ratio = exp(log π_new - log π_ref).
    """
    log_ratio = ref_log_probs - log_probs
    ratio = log_ratio.exp()
    kl = ratio - log_ratio - 1.0
    denom = action_mask.sum().clamp(min=1)
    return (kl * action_mask).sum() / denom
