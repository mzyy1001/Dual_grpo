---
name: multi-agent-train project
description: Differentiable communication (SSR) for LLM-based multi-agent systems - ongoing research project with experiments
type: project
originSessionId: 31820232-1c0b-41db-9f5f-7e990e27563e
---
Research project on differentiable inter-agent communication for LLM-based multi-agent systems.

**Core idea**: Replace discrete token communication with continuous SSR (Structured Semantic Representation) vectors that allow end-to-end gradient flow between agents.

**Status as of 2026-04-09**: Major pivot to "gradient highway" framing — differentiable communication as a pathway for cross-agent LLM adaptation via LoRA.

Implemented:
- VQ-SSR: hybrid vector-quantized SSR combining continuous gradients with discrete codebook
- SSR v2: residual connections, no LayerNorm
- LoRA-enabled LLM backbone (src/backbone/lora_llm.py) with LoRA speaker/listener agents
- Text-grounded cooperative classification task (src/env_text_coop.py) 
- LoRA comparison script (scripts/compare_lora.py)
- Enhanced comparison with multi-seed (scripts/compare_v2.py)

Running experiments:
1. Frozen backbone comparison: 7 methods x 3 seeds x 10K episodes (Speaker-Listener)
2. Text cooperative: SSR/VQ-SSR/Discrete x frozen/LoRA-enc/LoRA-both with Qwen2.5-0.5B

Novelty check: 8/10 — no prior work combines differentiable comm + LoRA + cross-agent gradient flow in MARL. Closest: C2C (ICLR 2026, but NLP/KV-cache), MARFT (text comm, no gradient flow).

**How to apply:** Check ~/auto-research/multi-agent-train for results. The deepemu312 conda env has all deps (peft installed). RTX 4090 GPU.
