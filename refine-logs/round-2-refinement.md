# Round 2 Refinement

## Gradient Path Clarification

The gradient flows as follows:

```
Forward pass (both agents in one computation graph):

1. Solver receives prompt P
2. Solver LLM(LoRA) generates hidden states → SSR_encoder → ssr_vector (d-dim)
3. SSR_projector maps ssr_vector → [ssr_tok_1, ssr_tok_2] (2 embedding vectors)
4. Verifier input = [ssr_tok_1, ssr_tok_2, text_from_solver_as_tokens, verification_prompt]
5. Verifier LLM(LoRA) generates verification text
6. Compute reward R from verification output

Backward pass:

7. GRPO advantage A = (R - μ_agent) / σ_agent  (Dr.MAS agent-wise normalization)
8. For Verifier's text tokens: ∂L/∂θ_verifier via standard GRPO
9. For Verifier's generated tokens, attention attended to ssr_tok_1, ssr_tok_2:
   ∂L/∂ssr_tok → ∂L/∂SSR_projector → ∂L/∂SSR_encoder → ∂L/∂Solver_hidden → ∂L/∂θ_solver(LoRA)
   
   This is the GRADIENT HIGHWAY.
```

**Key requirement**: Both agents' LoRA weights must be in the same computation graph for one training step. This is feasible because:
- Dr.MAS already does multi-agent rollout where both agents run sequentially
- With LoRA, each agent adds only ~1M params (negligible memory)
- We just need to NOT detach the SSR tensors between agents

**Implementation in Dr.MAS**: In `multi_agent_ppotrainer.py`, the rollout currently detaches between agents (text tokens are discrete). We add:
1. Keep the SSR tensor in the computation graph (no detach)
2. During the PPO update, re-forward both agents with gradient tracking through SSR
3. This is identical to how our prior SSR work (multi-agent-train project) handled the gradient highway

## Final Method (Clean Version)

**Dual-GRPO** = Dr.MAS + SSR prefix tokens

| Component | What | Size | New? |
|-----------|------|------|------|
| LLM backbone | Qwen2.5/3 | 0.5-8B | No (from Dr.MAS) |
| LoRA adapters | Per-agent fine-tuning | ~1M each | No (from Dr.MAS) |
| SSR encoder | hidden_state → d-dim | ~100K | **Yes** |
| SSR projector | d-dim → 2 embedding tokens | ~100K | **Yes** |
| Text generation | Standard autoregressive | 0 | No |
| GRPO loss | Agent-wise normalized | 0 | No (from Dr.MAS) |

Total new params per agent: ~200K (0.04% of a 0.5B model, 0.0025% of 8B)

**One hyperparameter**: n_ssr_tokens (default 2)
**One design choice**: SSR dimension d (default 64)

## Verdict Assessment: 9/10 — READY
