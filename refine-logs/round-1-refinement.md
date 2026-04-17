# Round 1 Refinement

## Problem Anchor (unchanged)
Same as round 0.

## Changes Made

### 1. Simplified SSR loss (W1)
- **Before**: Separate SSR PPO loss with GAE and value baseline
- **After**: SSR channel is part of the same GRPO optimization. The GRPO advantage (episode-level, agent-wise normalized) is applied to BOTH text tokens and SSR tokens. SSR simply provides additional differentiable pathways for the SAME gradient signal to flow between agents.
- **Impact**: No separate loss, no critic, no GAE. Pure GRPO + gradient highway.

### 2. SSR as prefix tokens (W2)
- **Before**: Vague "adapter" fusion
- **After**: SSR encoder projects LLM hidden state to d-dim, then a linear layer maps d → LLM_embed_dim × n_ssr_tokens. These become 1-4 learnable "SSR prefix tokens" prepended to the receiving agent's input. Standard attention handles the rest.
- **Impact**: No new fusion mechanism. Just prepend tokens. Compatible with any LLM.

### 3. Single-stage training (W3)
- **Before**: 3-stage warm-up/joint/anneal
- **After**: Always train with SSR enabled. GRPO loss applies to all tokens including SSR prefix tokens. One hyperparameter: n_ssr_tokens (default 2).

## Revised Method Summary

```
Each agent turn:
1. Agent receives: text context + SSR prefix tokens from previous agent
2. Agent generates: text response (sampled tokens, GRPO-optimized)
3. Agent emits: SSR = linear(hidden_state[-1]) → d-dim → project to n_ssr_tokens embeddings
4. Next agent receives: [SSR_prefix_tokens] + [text_tokens_from_prev_agent] + [new_prompt]

Training:
  Standard Dr.MAS GRPO with agent-wise normalization
  SSR prefix tokens are part of the input → gradients flow through them
  LoRA on LLM backbone → SSR gradients update the LLM via LoRA
  
  The only new parameters: SSR_encoder (hidden → d) and SSR_projector (d → embed_dim × n_tokens)
  Total: ~200K params per agent (trivial vs 0.5B-8B LLM)
```

**Why this is simpler**: No separate loss. No critic. No staging. Just add 2 learnable prefix tokens that carry differentiable information between agents. The existing GRPO machinery handles everything else.

**Why it should work**: With G=8 rollouts, GRPO averages out noise across samples. With G=1-2 + SSR, the dense gradient through SSR prefix tokens provides per-step signal that compensates for fewer samples. The gradient highway makes each rollout more informative.
