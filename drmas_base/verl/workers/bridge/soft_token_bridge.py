"""Soft-token bridge primitives for Phase B / Expr 3B.

Public API:
    SoftTokenBridgeConfig   - dataclass of all configurable knobs.
    soft_embed_topk(...)    - logits -> (top-k softmax) -> weighted token-embedding sum.
    truncate_span(...)      - select a sub-span (front/back/front_back/answer_span).
    compute_bridge_2hop_loss(...) - the full advantage-weighted 2-hop replay loss.

Key invariants:
    * Hard-token GRPO trajectory is unchanged - the bridge runs as an extra
      autograd forward over the SAME tokens that hard rollout already produced.
    * Solver and verifier are assumed to be two LoRA adapters on a SINGLE base
      model with a SHARED tokenizer / input-embedding matrix. The bridge passes
      `soft_embed = topk_softmax(solver_logits) @ E` to the verifier as
      `inputs_embeds`. Different base models or tokenizers would require an
      alignment module - that is out of scope for 3B.

The bridge is computed inside the actor train/update step with autograd
enabled. It must NOT be invoked inside vLLM/sglang rollout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------- #
# Config                                                                        #
# ----------------------------------------------------------------------------- #


@dataclass
class SoftTokenBridgeConfig:
    """All configurable knobs for the soft-token bridge.

    Defaults are tuned for the Phase B smoke (2 problems, 1 step). Adjust
    via Hydra overrides when running real experiments.
    """

    enable: bool = False
    # 0 = one-hop (3A: solver_1 -> verifier_1 loss),
    # 2 = two-hop (3B: solver_1 -> verifier_1 -> solver_2 loss).
    num_hops: int = 2

    # Loss weighting.
    lambda_bridge: float = 0.01
    alpha_verifier: float = 1.0
    alpha_solver: float = 1.0

    # Soft-token primitive.
    top_k: int = 16
    tau: float = 1.0

    # Truncation. Default 'back' because math final answers cluster near the end.
    truncation_strategy: str = "back"  # {"front", "back", "front_back", "answer_span"}
    max_soft_attempt_tokens: int = 16
    max_soft_critique_tokens: int = 16

    # If >0, no bridge gradient is applied until this global step.
    bridge_warmup_step: int = 0

    # Detach the trajectory advantage when scaling the bridge loss.
    # Should always be True in practice (the bridge should not back-prop
    # gradient into the GRPO advantage computation).
    detach_advantage: bool = True

    # Adapter names inside the (shared) PEFT model.
    solver_adapter_name: str = "Solver Agent"
    verifier_adapter_name: str = "Verifier Agent"


# ----------------------------------------------------------------------------- #
# Span helpers                                                                  #
# ----------------------------------------------------------------------------- #


def truncate_span(seq_len: int, max_len: int, strategy: str = "back") -> torch.Tensor:
    """Return a 1-D LongTensor of indices into a length-`seq_len` span.

    Strategies:
        "front"        - first max_len.
        "back"         - last max_len.
        "front_back"   - first max_len//2 + last (max_len - max_len//2).
        "answer_span"  - same as "back" for now (TODO: detect \\boxed{} location).
    """
    if seq_len <= max_len:
        return torch.arange(seq_len, dtype=torch.long)

    if strategy == "front":
        return torch.arange(max_len, dtype=torch.long)
    if strategy == "back" or strategy == "answer_span":
        return torch.arange(seq_len - max_len, seq_len, dtype=torch.long)
    if strategy == "front_back":
        front = max_len // 2
        back = max_len - front
        return torch.cat([
            torch.arange(front, dtype=torch.long),
            torch.arange(seq_len - back, seq_len, dtype=torch.long),
        ])
    raise ValueError(f"Unknown truncation strategy: {strategy!r}")


# ----------------------------------------------------------------------------- #
# Soft-token primitive                                                          #
# ----------------------------------------------------------------------------- #


def soft_embed_topk(
    logits: torch.Tensor,
    embed_matrix: torch.Tensor,
    top_k: int,
    tau: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a batch of logits into differentiable soft-token embeddings.

    logits:        (B, T, V)         -- pre-sampling logits for T positions.
    embed_matrix:  (V, D)            -- the (shared) input-embedding matrix.
    top_k:         positive int      -- keep the top-k logits per position.
    tau:           positive float    -- softmax temperature.

    Returns:
        soft_embeds: (B, T, D)       -- weighted sum of top-k token embeddings.
        topk_entropy: (B, T)         -- entropy of the top-k softmax (for logging).

    Gradient path:
        d L / d logits   <-  d L / d soft_embeds @ d soft_embeds / d softmax @
                             d softmax / d logits
    so the bridge loss can flow gradient through the softmax back to the
    upstream LoRA parameters that produced `logits`.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}")
    if tau <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")
    if logits.dim() != 3:
        raise ValueError(f"logits must be (B, T, V), got shape {tuple(logits.shape)}")

    vocab = logits.size(-1)
    k = min(top_k, vocab)

    # Top-k slice: (B, T, k) values, (B, T, k) indices.
    topk_vals, topk_idx = torch.topk(logits, k=k, dim=-1)
    # Softmax over the top-k slice with temperature tau.
    topk_probs = F.softmax(topk_vals / tau, dim=-1)  # (B, T, k)

    # Gather the corresponding rows of the embedding matrix.
    # embed_matrix is (V, D); we want (B, T, k, D).
    flat_idx = topk_idx.reshape(-1)                  # (B*T*k,)
    gathered = embed_matrix[flat_idx]                # (B*T*k, D)
    D = embed_matrix.size(-1)
    gathered = gathered.view(*topk_idx.shape, D)     # (B, T, k, D)

    # Weighted sum: (B, T, k) * (B, T, k, D) -> (B, T, D).
    soft_embeds = (topk_probs.unsqueeze(-1) * gathered).sum(dim=-2)

    # Entropy of the top-k distribution (for logging).
    topk_entropy = -(topk_probs * (topk_probs.clamp_min(1e-12).log())).sum(dim=-1)

    return soft_embeds, topk_entropy


# ----------------------------------------------------------------------------- #
# Teacher-forced log-prob of a target span                                      #
# ----------------------------------------------------------------------------- #


def teacher_forced_logprob(
    logits: torch.Tensor,        # (B, T, V) - logits AT positions 0..T-1
    target_ids: torch.Tensor,    # (B, T)    - target tokens at the SAME positions
    target_mask: torch.Tensor,   # (B, T)    - 1 where the target token is real
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean per-token log-prob of the target span under the supplied logits.

    Returns:
        mean_logp:   (B,)  - per-sequence mean log-prob (length-normalized).
        sum_logp:    (B,)  - per-sequence sum log-prob (for diagnostics).

    Note: it is the caller's responsibility to align logits and target_ids
    correctly. A common pattern is:
        full_logits[:, prompt_len-1 : prompt_len-1 + T]   -> logits at the
            positions that PREDICT the response tokens
        target_ids = response_token_ids
    """
    log_probs = F.log_softmax(logits, dim=-1)          # (B, T, V)
    gathered = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)  # (B, T)
    masked = gathered * target_mask
    denom = target_mask.sum(dim=-1).clamp_min(1.0)     # avoid div by zero
    mean_logp = masked.sum(dim=-1) / denom
    sum_logp = masked.sum(dim=-1)
    return mean_logp, sum_logp


# ----------------------------------------------------------------------------- #
# Two-hop bridge loss                                                           #
# ----------------------------------------------------------------------------- #


def compute_bridge_2hop_loss(
    *,
    cfg: SoftTokenBridgeConfig,
    forward_solver,    # callable: (input_ids=None, inputs_embeds=None, attention_mask) -> logits (B, T, V)
    forward_verifier,  # callable: same shape
    embed_matrix: torch.Tensor,      # (V, D), shared between solver and verifier
    # Hard rollout artifacts (per-trajectory, padded). All on the same device.
    problem_ids: torch.Tensor,            # (B, P)         prompt that came BEFORE attempt_1
    problem_mask: torch.Tensor,           # (B, P)
    attempt_1_ids: torch.Tensor,          # (B, T1)        hard solver attempt_1
    attempt_1_mask: torch.Tensor,         # (B, T1)
    verifier_instr_ids: torch.Tensor,     # (B, IV)        verifier prompt-suffix between attempt_1 and critique_1
    verifier_instr_mask: torch.Tensor,    # (B, IV)
    critique_1_ids: torch.Tensor,         # (B, T2)        hard verifier critique_1
    critique_1_mask: torch.Tensor,        # (B, T2)
    solver_2_instr_ids: torch.Tensor,     # (B, IS)        solver-turn-2 prompt suffix between critique_1 and attempt_2
    solver_2_instr_mask: torch.Tensor,    # (B, IS)
    attempt_2_ids: torch.Tensor,          # (B, T3)        hard solver attempt_2
    attempt_2_mask: torch.Tensor,         # (B, T3)
    advantages_traj: torch.Tensor,        # (B,)           per-trajectory scalar advantage
) -> tuple[torch.Tensor, dict]:
    """Run the 2-hop differentiable replay and return (loss, metrics).

    Loss (paper-faithful):
        L_bridge_2hop = - A_traj.detach() * (
              alpha_verifier * mean_logp_critique_1
            + alpha_solver   * mean_logp_attempt_2
        )

    Returns:
        loss:    scalar tensor, ALREADY scaled by lambda_bridge.
        metrics: dict of detached scalars for logging.
    """

    if cfg.detach_advantage:
        adv = advantages_traj.detach()
    else:
        adv = advantages_traj
    adv = adv.to(dtype=embed_matrix.dtype)

    metrics: dict[str, float] = {}

    # ---------------- HOP 0: solver_1 logits over attempt_1 span ------------- #
    # Build `[problem || attempt_1]` and forward through solver to get logits
    # AT the attempt_1 positions. Logit at position p predicts token at p+1, so
    # to get the logit that was used to predict attempt_1[t] we need the model
    # output at position (P + t - 1). We feed the full sequence and slice.
    s1_input_ids = torch.cat([problem_ids, attempt_1_ids], dim=1)
    s1_attn = torch.cat([problem_mask, attempt_1_mask], dim=1)
    P = problem_ids.size(1)
    T1 = attempt_1_ids.size(1)

    s1_logits_full = forward_solver(input_ids=s1_input_ids, attention_mask=s1_attn)
    # The token at position P-1 predicts attempt_1[0], position P predicts attempt_1[1], ...
    s1_logits = s1_logits_full[:, P - 1 : P - 1 + T1, :]  # (B, T1, V)

    # ---------------- Build soft attempt_1 (truncated) ----------------------- #
    a1_idx = truncate_span(T1, cfg.max_soft_attempt_tokens, cfg.truncation_strategy).to(s1_logits.device)
    s1_logits_trunc = s1_logits.index_select(dim=1, index=a1_idx)            # (B, k1, V)
    a1_mask_trunc = attempt_1_mask.index_select(dim=1, index=a1_idx)          # (B, k1)
    soft_a1, a1_entropy = soft_embed_topk(s1_logits_trunc, embed_matrix, cfg.top_k, cfg.tau)  # (B, k1, D)
    metrics["bridge/topk_entropy_attempt_1"] = float(a1_entropy.mean().detach())

    # The verifier's view of attempt_1 must still cover the FULL attempt_1
    # tokens; only a slice is differentiable, the rest stays as the hard
    # token's embedding (no gradient).
    a1_full_embed = embed_matrix[attempt_1_ids]                               # (B, T1, D)
    # Replace the truncated positions with the differentiable soft embeddings.
    a1_full_embed = a1_full_embed.clone()
    a1_full_embed[:, a1_idx, :] = soft_a1.to(a1_full_embed.dtype)

    # ---------------- HOP 1: verifier teacher-forced on critique_1 ----------- #
    # Build the verifier's input as inputs_embeds:
    #   [problem || (soft) attempt_1 || verifier_instr || critique_1]
    # then collect logits at the critique_1 positions.
    problem_emb = embed_matrix[problem_ids]                                   # (B, P, D)
    v_instr_emb = embed_matrix[verifier_instr_ids]                            # (B, IV, D)
    crit_emb = embed_matrix[critique_1_ids]                                   # (B, T2, D)

    v_in_embed = torch.cat([problem_emb, a1_full_embed, v_instr_emb, crit_emb], dim=1)
    v_in_attn = torch.cat([problem_mask, attempt_1_mask, verifier_instr_mask, critique_1_mask], dim=1)
    P_V = problem_ids.size(1) + T1 + verifier_instr_ids.size(1)
    T2 = critique_1_ids.size(1)

    v_logits_full = forward_verifier(inputs_embeds=v_in_embed, attention_mask=v_in_attn)
    v_logits = v_logits_full[:, P_V - 1 : P_V - 1 + T2, :]                    # (B, T2, V)

    # Mean log-prob of critique_1 (hop-1 bridge term).
    mean_logp_crit, _ = teacher_forced_logprob(v_logits, critique_1_ids, critique_1_mask)
    metrics["bridge/mean_logp_critique_1"] = float(mean_logp_crit.mean().detach())

    if cfg.num_hops < 2:
        # 3A short-circuit.
        loss_hop1 = -(adv * cfg.alpha_verifier * mean_logp_crit).mean()
        loss = cfg.lambda_bridge * loss_hop1
        metrics["bridge/loss"] = float(loss.detach())
        metrics["bridge/lambda"] = cfg.lambda_bridge
        return loss, metrics

    # ---------------- Build soft critique_1 (truncated) ---------------------- #
    c1_idx = truncate_span(T2, cfg.max_soft_critique_tokens, cfg.truncation_strategy).to(v_logits.device)
    v_logits_trunc = v_logits.index_select(dim=1, index=c1_idx)               # (B, k2, V)
    soft_c1, c1_entropy = soft_embed_topk(v_logits_trunc, embed_matrix, cfg.top_k, cfg.tau)  # (B, k2, D)
    metrics["bridge/topk_entropy_critique_1"] = float(c1_entropy.mean().detach())

    c1_full_embed = embed_matrix[critique_1_ids].clone()
    c1_full_embed[:, c1_idx, :] = soft_c1.to(c1_full_embed.dtype)

    # ---------------- HOP 2: solver teacher-forced on attempt_2 -------------- #
    # Build solver_2 input as inputs_embeds:
    #   [problem || (soft) attempt_1 || verifier_instr || (soft) critique_1 ||
    #    solver_2_instr || attempt_2]
    s2_instr_emb = embed_matrix[solver_2_instr_ids]
    a2_emb = embed_matrix[attempt_2_ids]

    s2_in_embed = torch.cat([
        problem_emb,
        a1_full_embed,
        v_instr_emb,
        c1_full_embed,
        s2_instr_emb,
        a2_emb,
    ], dim=1)
    s2_in_attn = torch.cat([
        problem_mask,
        attempt_1_mask,
        verifier_instr_mask,
        critique_1_mask,
        solver_2_instr_mask,
        attempt_2_mask,
    ], dim=1)
    P_S2 = (
        problem_ids.size(1) + T1 + verifier_instr_ids.size(1) + T2
        + solver_2_instr_ids.size(1)
    )
    T3 = attempt_2_ids.size(1)

    s2_logits_full = forward_solver(inputs_embeds=s2_in_embed, attention_mask=s2_in_attn)
    s2_logits = s2_logits_full[:, P_S2 - 1 : P_S2 - 1 + T3, :]               # (B, T3, V)

    mean_logp_att2, _ = teacher_forced_logprob(s2_logits, attempt_2_ids, attempt_2_mask)
    metrics["bridge/mean_logp_attempt_2"] = float(mean_logp_att2.mean().detach())

    # Per-trajectory unscaled loss (B,) — useful for the
    # bridge/mean_abs_loss diagnostic when the batch-mean is near zero
    # because of advantage cancellation.
    per_traj_unscaled = -(adv * (
        cfg.alpha_verifier * mean_logp_crit
        + cfg.alpha_solver * mean_logp_att2
    ))
    loss_unscaled = per_traj_unscaled.mean()
    loss = cfg.lambda_bridge * loss_unscaled

    metrics["bridge/loss"] = float(loss.detach())
    metrics["bridge/loss_unscaled"] = float(loss_unscaled.detach())
    metrics["bridge/mean_abs_unscaled_loss"] = float(per_traj_unscaled.detach().abs().mean())
    metrics["bridge/mean_abs_advantage"] = float(adv.detach().abs().mean())
    metrics["bridge/lambda"] = cfg.lambda_bridge
    return loss, metrics
