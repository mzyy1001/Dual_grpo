# Round 1 Review (Self-Review as Senior ML Reviewer)

## Scores

| Dimension | Score | Notes |
|-----------|-------|-------|
| Problem Fidelity | 9 | Clear bottleneck: GRPO sparse signal requires many rollouts |
| Method Specificity | 7 | SSR integration points identified but loss weighting and GAE details need more |
| Contribution Quality | 8 | Focused: one mechanism (SSR highway) with one clear benefit (fewer rollouts) |
| Frontier Leverage | 8 | Builds directly on Dr.MAS (SOTA), adds minimal new component |
| Feasibility | 7 | Integration into 395-file codebase is nontrivial but SSR module is simple |
| Validation Focus | 8 | Three clean claims, each with clear experiment |
| Venue Readiness | 7 | Timely (Dr.MAS just published), but need to show SSR actually reduces G |

**Overall: 7.6/10**
**Verdict: REVISE**

## Key Issues

### W1 (IMPORTANT): How does SSR per-step advantage work with episode-level reward?
The proposal says "per-step PPO with GAE" but the reward is only given at episode end. How do you compute per-step returns? You'd need either:
- A learned value function (adds a critic, which GRPO avoids)
- Reward shaping (risk of reward hacking)
- Or use the SSR only for gradient flow, not for separate loss

**Fix**: Simplify. Don't add a separate SSR loss. Instead, make the SSR gradient highway part of the GRPO loss itself — the GRPO advantage is applied to both text tokens AND the SSR channel. The SSR simply provides additional gradient pathways that make the same GRPO signal more informative per step.

### W2 (IMPORTANT): What does the receiving agent do with SSR?
"Concatenated to input embeddings via adapter" is vague. Does it modify every token's embedding? Only the first token? How does it fuse with the text?

**Fix**: SSR is injected as a special prefix embedding. Before the receiving agent processes the text from the previous agent, the SSR vector is linearly projected to the LLM's embedding dimension and prepended as 1-4 "SSR tokens" to the input.

### W3 (MODERATE): Staged training adds complexity
Warm-up → Joint → Anneal is 3 stages. Each has hyperparameters (when to switch, λ schedule).

**Fix**: Single stage. Always train with L_GRPO + λ*L_SSR from the start. λ is a fixed hyperparameter (e.g., 0.1). No staging.

## Simplification Opportunities
1. Remove separate SSR loss — use GRPO advantage on SSR pathway too
2. Remove staged training — single stage with fixed λ
3. SSR as prefix tokens (1-4 tokens) — simple, no special adapter needed

## Verdict: REVISE — simplify the mechanism
