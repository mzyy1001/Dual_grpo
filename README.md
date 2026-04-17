# Dual-Channel GRPO for Multi-Agent LLM Systems

## Core Idea

Add a differentiable SSR channel alongside text communication in multi-agent
GRPO frameworks (Dr.MAS / MHGPO style). The SSR channel provides a "gradient
highway" that enables cross-agent LLM adaptation beyond what text-only GRPO achieves.

## Base Papers

1. **Dr.MAS** (2602.08847): Agent-wise advantage normalization for stable multi-agent GRPO
   - Key: per-agent μ,σ normalization instead of global
   - Tasks: math reasoning (solver+verifier), search (verifier+search+answer)
   - Models: Qwen3-4B/8B, Qwen2.5-3B/7B

2. **MHGPO** (2506.02718): Heterogeneous group policy optimization
   - Key: critic-free, heterogeneous groups, 3 sampling strategies (IS/FoF/RR)
   - Tasks: multi-hop QA (Rewriter→Reranker→Answerer)
   - Models: Llama3.1-8B

## Our Contribution

Both Dr.MAS and MHGPO train multi-agent LLMs through text-only interaction.
Agents generate text, receive text from other agents, and are optimized via
group-relative advantages on episode-level rewards.

We add a **parallel differentiable SSR channel**:
- Each agent encodes its hidden state → SSR vector (d-dim continuous)
- Other agents receive SSR alongside text
- SSR is differentiable → enables PPO-style per-step optimization
- Text remains for interpretability + complex reasoning
- SSR provides low-variance gradient signal for faster convergence

## Expected Advantages

1. **Faster convergence**: SSR gradients have lower variance than GRPO's
   episode-level advantages (per-step vs per-episode credit assignment)
2. **Better credit assignment**: SSR gradient highway pinpoints which
   agent's communication caused success/failure
3. **Complementary to Dr.MAS**: Agent-wise normalization fixes gradient
   scale; SSR fixes gradient variance at the step level
4. **Efficiency**: Fewer rollouts needed (SSR provides rich per-step signal
   vs GRPO's sparse episode-level signal)

## Architecture

```
Agent k at turn t:
  Input: text_context (from orchestration) + ssr_from_others
  
  Text path: LLM generates text response (discrete, GRPO-optimized)
  SSR path:  LLM hidden state → projector → SSR encoder → ssr_message
  
  Other agents receive: text_response + ssr_message
  
Training:
  GRPO loss (text): episode-level group-relative advantage
  PPO loss (SSR):   step-level advantage with value baseline
  Total: weighted sum of both losses
```

## Tasks (same as base papers for fair comparison)

1. Multi-agent math: solver + verifier (from Dr.MAS)
2. Multi-agent search: rewriter + reranker + answerer (from MHGPO)
3. Multi-hop QA: HotpotQA, 2WikiMultihopQA, MuSiQue

## Models

- Qwen2.5-0.5B-Instruct (development)
- Qwen2.5-7B-Instruct or Qwen3-8B (final experiments)
