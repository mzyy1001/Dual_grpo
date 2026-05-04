---
name: Dual-channel company idea
description: Next-gen paper idea — multi-agent LLM company with text + SSR dual channels for RL training
type: project
originSessionId: 31820232-1c0b-41db-9f5f-7e990e27563e
---
User proposed (2026-04-15): Build a multi-agent company (CEO, CTO, COO, etc.) where agents communicate via TWO channels:
1. Text channel (discrete, interpretable, no gradients)
2. SSR channel (differentiable, gradient highway for RL)

Company-wide reward (profit) backpropagates through SSR into all agents' LoRA weights.
This is a much stronger framing than current retrieval tasks because:
- Multi-agent complexity justifies the approach
- Dual-channel is genuinely novel (C2C replaces text, MARFT keeps text only)
- Credit assignment across agents is a real problem that SSR solves
- Practically relevant (AI company simulation)

**How to apply:** This should be the next paper or a major extension of the current one. The current simple tasks (retrieval, NLI) become ablation/proof-of-concept, and the company simulation becomes the main experiment.
