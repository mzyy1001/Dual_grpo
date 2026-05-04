"""Synthetic-tensor unit tests for the soft-token bridge.

Run from drmas_base root:
    python -m pytest verl/workers/bridge/test_soft_token_bridge.py -q

Or as a standalone script:
    python verl/workers/bridge/test_soft_token_bridge.py

The tests use a tiny vocabulary, tiny embedding, and a stub forward function
(linear layer over the embedding) so they run in <1s on CPU.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from verl.workers.bridge.soft_token_bridge import (
    SoftTokenBridgeConfig,
    soft_embed_topk,
    truncate_span,
    teacher_forced_logprob,
    compute_bridge_2hop_loss,
)


# --------------------------------------------------------------------------- #
# Stub model: a linear "language model" over an embedding matrix.             #
# --------------------------------------------------------------------------- #


class TinyLM(nn.Module):
    """A toy transformer-shaped surface that's actually just a linear projection.

    Returns logits of shape (B, T, V). Accepts EITHER input_ids or inputs_embeds,
    matching the HF API contract. This is the only invariant the bridge needs.
    """

    def __init__(self, vocab_size: int, hidden: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        # tied output (typical for small LMs, also matches Qwen3 tie_word_embeddings).
        self.lm_head_weight = self.embed.weight  # (V, D)

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None):
        if input_ids is not None and inputs_embeds is None:
            x = self.embed(input_ids)
        elif inputs_embeds is not None:
            x = inputs_embeds
        else:
            raise ValueError("Must provide either input_ids or inputs_embeds")
        # logits = x @ embedding.T  (tied output projection)
        logits = x @ self.lm_head_weight.t()
        return logits


def make_models(vocab=11, hidden=8, seed=0):
    torch.manual_seed(seed)
    solver = TinyLM(vocab, hidden)
    verifier = TinyLM(vocab, hidden)
    # The bridge assumes a SHARED embedding matrix between solver and verifier
    # (same base model, different LoRA adapters in the real setup). Tie them.
    verifier.embed = solver.embed
    verifier.lm_head_weight = solver.lm_head_weight
    return solver, verifier, solver.embed.weight  # (V, D)


# --------------------------------------------------------------------------- #
# Tests                                                                       #
# --------------------------------------------------------------------------- #


def test_truncate_span():
    # short -> identity
    out = truncate_span(seq_len=4, max_len=8, strategy="back")
    assert out.tolist() == [0, 1, 2, 3]
    # back -> last max_len
    out = truncate_span(seq_len=10, max_len=4, strategy="back")
    assert out.tolist() == [6, 7, 8, 9]
    # front
    out = truncate_span(seq_len=10, max_len=4, strategy="front")
    assert out.tolist() == [0, 1, 2, 3]
    # front_back
    out = truncate_span(seq_len=10, max_len=4, strategy="front_back")
    assert out.tolist() == [0, 1, 8, 9]
    # answer_span aliases to back
    out = truncate_span(seq_len=10, max_len=4, strategy="answer_span")
    assert out.tolist() == [6, 7, 8, 9]
    print("test_truncate_span: OK")


def test_soft_embed_topk_shape_and_grad():
    B, T, V, D, k = 2, 5, 11, 8, 3
    embed = torch.randn(V, D, requires_grad=False)
    logits = torch.randn(B, T, V, requires_grad=True)
    soft, ent = soft_embed_topk(logits, embed, top_k=k, tau=1.0)
    assert soft.shape == (B, T, D), soft.shape
    assert ent.shape == (B, T), ent.shape
    # Entropy of a top-3 softmax is bounded by log(3).
    assert (ent <= torch.log(torch.tensor(float(k))) + 1e-6).all()
    # Gradient should flow into logits.
    soft.sum().backward()
    assert logits.grad is not None
    assert (logits.grad.abs().sum() > 0).item()
    print("test_soft_embed_topk_shape_and_grad: OK")


def test_soft_embed_temperature_limits():
    """tau -> 0  => soft_embed approaches one-hot of argmax (sharpest top-k).
       tau -> inf => soft_embed approaches uniform mean of top-k."""
    V, D = 50, 4
    torch.manual_seed(0)
    embed = torch.randn(V, D)
    logits = torch.randn(1, 1, V)
    soft_low, _ = soft_embed_topk(logits, embed, top_k=4, tau=0.01)
    soft_high, _ = soft_embed_topk(logits, embed, top_k=4, tau=100.0)
    # low-tau result should be approximately the embedding of the argmax token
    argmax = logits.argmax(-1).item()
    diff_low = (soft_low.squeeze() - embed[argmax]).abs().max().item()
    assert diff_low < 1e-3, diff_low
    # high-tau result should be approximately the mean of the top-4 embeddings
    topk_idx = logits.topk(4, dim=-1).indices.squeeze()
    mean_top4 = embed[topk_idx].mean(dim=0)
    diff_high = (soft_high.squeeze() - mean_top4).abs().max().item()
    assert diff_high < 1e-3, diff_high
    print("test_soft_embed_temperature_limits: OK")


def test_teacher_forced_logprob():
    B, T, V = 2, 4, 7
    torch.manual_seed(0)
    logits = torch.randn(B, T, V)
    target_ids = torch.randint(0, V, (B, T))
    mask = torch.ones(B, T)
    mask[0, -2:] = 0  # pad the last 2 of seq 0
    mean_logp, sum_logp = teacher_forced_logprob(logits, target_ids, mask)
    assert mean_logp.shape == (B,)
    assert sum_logp.shape == (B,)
    # mean_logp = sum_logp / nonzero_mask
    nz = mask.sum(dim=-1)
    expected_mean = sum_logp / nz
    assert torch.allclose(mean_logp, expected_mean, atol=1e-6)
    print("test_teacher_forced_logprob: OK")


def test_bridge_2hop_loss_runs_and_grad_flows():
    """End-to-end: 2-hop loss runs on synthetic tensors and gradient
    reaches the (single) embedding matrix that backs both adapters."""
    B = 2
    P, T1, IV, T2, IS, T3 = 3, 4, 2, 4, 2, 4
    vocab = 13
    hidden = 8

    solver, verifier, embed = make_models(vocab=vocab, hidden=hidden)
    embed.requires_grad_(True)

    def rand_ids(B, L): return torch.randint(0, vocab, (B, L))
    def ones_mask(B, L): return torch.ones(B, L, dtype=torch.long)

    cfg = SoftTokenBridgeConfig(
        enable=True,
        num_hops=2,
        lambda_bridge=0.1,
        top_k=4,
        tau=1.0,
        max_soft_attempt_tokens=3,
        max_soft_critique_tokens=3,
        truncation_strategy="back",
        alpha_verifier=1.0,
        alpha_solver=1.0,
        detach_advantage=True,
    )

    loss, metrics = compute_bridge_2hop_loss(
        cfg=cfg,
        forward_solver=solver.forward,
        forward_verifier=verifier.forward,
        embed_matrix=embed,
        problem_ids=rand_ids(B, P),
        problem_mask=ones_mask(B, P),
        attempt_1_ids=rand_ids(B, T1),
        attempt_1_mask=ones_mask(B, T1),
        verifier_instr_ids=rand_ids(B, IV),
        verifier_instr_mask=ones_mask(B, IV),
        critique_1_ids=rand_ids(B, T2),
        critique_1_mask=ones_mask(B, T2),
        solver_2_instr_ids=rand_ids(B, IS),
        solver_2_instr_mask=ones_mask(B, IS),
        attempt_2_ids=rand_ids(B, T3),
        attempt_2_mask=ones_mask(B, T3),
        advantages_traj=torch.tensor([0.5, -0.3]),
    )
    assert loss.dim() == 0, loss.shape
    # Gradient should reach the shared embedding.
    loss.backward()
    assert embed.grad is not None
    assert embed.grad.abs().sum().item() > 0
    # Sanity-check metrics keys.
    for k in [
        "bridge/loss", "bridge/loss_unscaled", "bridge/lambda",
        "bridge/topk_entropy_attempt_1", "bridge/topk_entropy_critique_1",
        "bridge/mean_logp_critique_1", "bridge/mean_logp_attempt_2",
    ]:
        assert k in metrics, (k, list(metrics.keys()))
    print("test_bridge_2hop_loss_runs_and_grad_flows: OK")


def test_bridge_advantage_sign_flips_loss():
    """Increasing log-prob with positive advantage should DECREASE loss
    (i.e. negative gradient on log-prob); negative advantage should INCREASE loss."""
    B = 2
    cfg = SoftTokenBridgeConfig(num_hops=2, lambda_bridge=1.0, top_k=4,
                                max_soft_attempt_tokens=2, max_soft_critique_tokens=2)
    solver, verifier, embed = make_models()
    common = dict(
        cfg=cfg,
        forward_solver=solver.forward,
        forward_verifier=verifier.forward,
        embed_matrix=embed,
        problem_ids=torch.zeros(B, 2, dtype=torch.long),
        problem_mask=torch.ones(B, 2, dtype=torch.long),
        attempt_1_ids=torch.zeros(B, 3, dtype=torch.long),
        attempt_1_mask=torch.ones(B, 3, dtype=torch.long),
        verifier_instr_ids=torch.zeros(B, 1, dtype=torch.long),
        verifier_instr_mask=torch.ones(B, 1, dtype=torch.long),
        critique_1_ids=torch.zeros(B, 3, dtype=torch.long),
        critique_1_mask=torch.ones(B, 3, dtype=torch.long),
        solver_2_instr_ids=torch.zeros(B, 1, dtype=torch.long),
        solver_2_instr_mask=torch.ones(B, 1, dtype=torch.long),
        attempt_2_ids=torch.zeros(B, 3, dtype=torch.long),
        attempt_2_mask=torch.ones(B, 3, dtype=torch.long),
    )
    loss_pos, _ = compute_bridge_2hop_loss(advantages_traj=torch.tensor([1.0, 1.0]), **common)
    loss_neg, _ = compute_bridge_2hop_loss(advantages_traj=torch.tensor([-1.0, -1.0]), **common)
    # With advantage > 0, the loss is `-A * meanlogp` and meanlogp is some
    # value; with advantage < 0 the loss is `+A * meanlogp`. The two losses
    # must sum to ~0.
    assert torch.isclose(loss_pos + loss_neg, torch.tensor(0.0), atol=1e-5), (loss_pos.item(), loss_neg.item())
    print("test_bridge_advantage_sign_flips_loss: OK")


if __name__ == "__main__":
    test_truncate_span()
    test_soft_embed_topk_shape_and_grad()
    test_soft_embed_temperature_limits()
    test_teacher_forced_logprob()
    test_bridge_2hop_loss_runs_and_grad_flows()
    test_bridge_advantage_sign_flips_loss()
    print("\nAll bridge tests passed.")
