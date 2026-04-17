# Research Proposal: Dense Gradient Highways for Multi-Agent LLM RL

## Problem Anchor
- **Bottom-line problem**: Multi-agent GRPO provides sparse episode-level advantages requiring 4-8x rollouts for variance reduction, with no per-step credit assignment across agents.
- **Must-solve bottleneck**: Episode-level reward signal is too sparse for efficient multi-agent optimization. Dr.MAS fixes gradient scale but not variance.
- **Non-goals**: Not replacing text. Not a new RL algorithm. Not changing orchestration.
- **Constraints**: Build on Dr.MAS codebase. Qwen models. 2-8 A100s. Same math/search tasks.
- **Success condition**: Match/exceed Dr.MAS performance with G=1-2 rollouts instead of G=4-8.

## Technical Gap

Dr.MAS and MHGPO represent the current frontier for multi-agent LLM RL:
- **Dr.MAS**: Agent-wise advantage normalization fixes gradient *scale* instability
- **MHGPO**: Heterogeneous group sampling strategies (IS/FoF/RR) improve efficiency

Both rely fundamentally on **episode-level** group-relative advantages:
1. Sample G trajectories per prompt
2. Rank by total reward
3. Use rank as advantage for all tokens in the trajectory

This has two key weaknesses:
1. **Sparse credit assignment**: Every token in the trajectory gets the same advantage — no per-step signal about which agent's which turn was good/bad
2. **Sample inefficiency**: Need G≥4 rollouts per prompt to get reasonable advantage estimates (G=1 gives zero advantage, G=2 gives binary ±1)

**The gap**: There is no mechanism for *dense, per-step* gradient flow between agents in current multi-agent LLM RL. Classical MARL has differentiable communication (DIAL, CommNet) but those use small networks. No one has added a differentiable channel to GRPO-style LLM multi-agent training.

## Method Thesis
- **One-sentence thesis**: A lightweight differentiable SSR channel alongside text communication provides dense per-step gradient signal that reduces GRPO's rollout requirement from G=4-8 to G=1-2 while maintaining or improving performance.
- **Why smallest adequate**: We add only an SSR encoder/decoder (~1M params) per agent on top of the existing Dr.MAS framework. Everything else (text generation, orchestration, reward) is unchanged.
- **Why timely**: Dr.MAS just showed multi-agent GRPO works. We show it can be made 4x more efficient with a simple architectural addition.

## Contribution Focus
- **Dominant contribution**: SSR gradient highway reduces GRPO rollout requirement by providing dense per-step cross-agent gradient signal
- **Supporting contribution**: Empirical analysis showing SSR captures credit assignment information (which agent's turn caused success/failure)
- **Explicit non-contributions**: Not a new RL algorithm. Not a new task. Not a new model architecture.

## Proposed Method

### Complexity Budget
- **Frozen/reused**: Dr.MAS framework, text generation pipeline, reward functions, orchestration
- **New trainable**: SSR encoder (LLM hidden → d-dim vector, ~500K params per agent) + SSR decoder (d-dim → fused representation, ~500K params per agent)
- **Intentionally excluded**: No value network (keep GRPO's critic-free property), no attention over SSR history

### System Overview

In Dr.MAS's math task, a Solver generates a solution, then a Verifier checks it:

```
Standard Dr.MAS:
  Prompt → Solver(text) → Verifier(text) → Reward → GRPO advantage (episode-level)

Our method (Dual-GRPO):
  Prompt → Solver(text + SSR_hidden) → Verifier(text + SSR_from_solver) → Reward
  
  GRPO loss: episode-level advantage on text tokens (unchanged)
  SSR loss:  per-step PPO advantage on SSR channel (NEW — dense signal)
  
  Total loss = GRPO_loss + λ * SSR_loss
```

### Core Mechanism: SSR Gradient Highway

At each agent turn:
1. Agent generates text response via standard LLM decoding (discrete, non-differentiable)
2. **Simultaneously**, take the LLM's last hidden state and project through SSR encoder:
   `ssr_message = SSR_encoder(hidden_state[-1])` → d-dimensional continuous vector
3. Next agent receives: text (as context tokens) + ssr_message (concatenated to input embeddings via adapter)
4. SSR path is fully differentiable → enables per-step PPO with value baseline

The SSR signal is **auxiliary** — it doesn't replace text. It provides a parallel dense gradient path that:
- Gives per-step credit assignment (which turn's SSR was useful)
- Flows gradients between agents (Verifier's loss → SSR → Solver's projector → Solver's LoRA)
- Reduces need for multiple rollouts (dense signal compensates for sparse GRPO)

### Training Plan

**Joint training with two losses:**

```
L_total = L_GRPO(text) + λ * L_SSR(ssr_channel)

L_GRPO: Standard Dr.MAS agent-wise GRPO on text tokens
  - Group size G (our key variable: test G=1,2,4,8)
  - Agent-wise normalization (from Dr.MAS)

L_SSR: Per-step PPO on the SSR channel
  - Value baseline from SSR decoder
  - Reward: same episode reward, but advantage computed per-step via GAE
  - Gradients flow through SSR encoder → LLM LoRA weights
```

**Staged training:**
1. Warm-up: 100 steps with L_GRPO only (standard Dr.MAS, G=8)
2. Joint: Switch to L_GRPO + λ*L_SSR, reduce G to target (G=1 or G=2)
3. Anneal: Reduce λ toward 0 if performance saturates (SSR has bootstrapped the agents)

### Integration into Dr.MAS

Minimal changes to Dr.MAS codebase:
1. Add `SSREncoder` module to each agent's model (attached after LLM backbone)
2. Add `SSRDecoder` to the receiving agent (fused with input embeddings)
3. Modify `core_algos.py` to compute SSR-specific advantages alongside GRPO advantages
4. Add SSR loss term to the training loop in `multi_agent_ppotrainer.py` (or `ray_trainer.py`)

### Failure Modes
- SSR might not learn useful information → monitor SSR gradient norms and message variance
- SSR might conflict with text channel → ablate SSR-only vs dual
- Reducing G too aggressively might hurt → test G=1,2,4,8 systematically

### Novelty Argument
- **vs Dr.MAS**: Dr.MAS fixes gradient scale; we fix gradient variance with dense SSR signal
- **vs MHGPO**: MHGPO improves sampling strategies; we improve the optimization signal itself
- **vs DIAL/CommNet**: Classical differentiable MARL with small networks; we apply to LLM-scale agents
- **vs C2C**: KV-cache fusion for NLP tasks; we add differentiable channel for multi-agent RL
- **Key novelty**: First integration of differentiable inter-agent communication with GRPO-style LLM multi-agent RL, specifically to reduce rollout requirements

## Claim-Driven Validation

### Claim 1: SSR reduces rollout requirement
- **Experiment**: Dr.MAS math task (solver+verifier). Compare:
  - Dr.MAS G=8 (baseline)
  - Dr.MAS G=2 (degraded baseline)
  - Dual-GRPO G=2 (our method)
  - Dual-GRPO G=1 (aggressive)
- **Metric**: pass@1, avg@16 on MATH, GSM8K
- **Expected**: Dual-GRPO G=2 ≥ Dr.MAS G=8

### Claim 2: SSR provides per-step credit assignment
- **Experiment**: Analyze SSR gradient norms per agent per turn
- **Method**: After training, measure |∂L/∂SSR_encoder| for Solver vs Verifier
- **Expected**: Gradient norms correlate with which agent's response was responsible for success/failure

### Claim 3: Efficiency gain
- **Experiment**: Wall-clock time comparison
- **Method**: Same GPU budget, measure training time to reach target performance
- **Expected**: Dual-GRPO reaches target 2-4x faster (fewer rollouts per step)

## Compute & Timeline
- **GPU**: 2-4 A100-80GB (same as Dr.MAS small experiments)
- **GPU-hours**: ~200h (Dr.MAS reports ~100h per experiment; we add SSR overhead + ablations)
- **Data**: Same as Dr.MAS (MATH, GSM8K for math; HotpotQA for search)
- **Timeline**: 3-4 weeks (1 week integration, 1-2 weeks experiments, 1 week paper)
