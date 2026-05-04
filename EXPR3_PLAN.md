# Expr3 Plan — Dr.MAS LoRA → Dr.MAS + SSR LoRA

**Status:** placeholder (2026-04-27). Drafted from conversation context; refine before execution.

## One-line goal

Demonstrate that adding a differentiable SSR (structured latent) channel between the Solver and Verifier on top of a faithful **Dr.MAS LoRA** baseline yields an additional gain beyond LoRA-only fine-tuning, while leaving the Dr.MAS training loop (per-agent advantage normalization, two-loop solver↔verifier with early-exit, invalid-action penalty) intact.

## Priority order (decided 2026-04-27)

The plan below is the eventual three-phase shape, but **execution is strictly sequential** and we are only working on Phase A right now. SSR is deferred — no SSR-related code edits to drmas_base in this stage. The Dr.MAS sources stay as close to upstream as possible until Phase A is signed off.

1. **(active) Phase A** — verify Dr.MAS+LoRA matches the original Dr.MAS behavior. Run 10-step smoke → full training run → compare curves against the published Dr.MAS numbers / a Full-FT control. Sign-off criterion: reward trajectory and val avg@16 are in the same ballpark as Full-FT (within a few points), no instability.
2. (later) Phase B — add SSR. Only start once Phase A is signed off.
3. (later) Phase C — three-way comparison.

## Why this expr exists

Expr1 / Expr2 attempts ran a custom dual-agent rollout inside a verl-ssr fork. Those runs diverged from the Dr.MAS paper in several non-trivial ways (no `group_by_agent_id`, no invalid-action penalty, no early-exit router, free-form-with-`Final judgment` verdict, FSDP-autoregressive verifier rollout). The collapsed reward floor at -0.98 in v9 traced back primarily to a verifier truncated mid-CoT by `verifier_max_new_tokens=32`, but the deeper issue is that the surrounding scaffolding was not Dr.MAS-faithful.

Expr3 resets the foundation: take the published Dr.MAS code as-is, adapt it minimally for LoRA (so it fits on shared 4×80GB hardware), and only then introduce the SSR contribution.

## Phases

### Phase A — Dr.MAS LoRA baseline reproduction
- Start from `dual-grpo/drmas_base` (the published Dr.MAS verl fork).
- Add LoRA training via `examples/drmas_trainer/run_math_lora.sh` (this PR).
  - rank=64, alpha=64, lr=1e-6 (Dr.MAS-faithful LR).
  - train batch 16 (= half of paper's 32), group_size=8, max_loop_num=2.
  - All Dr.MAS knobs preserved: `algorithm.group_by_agent_id=True`, `actor.use_invalid_action_penalty=True`, `invalid_action_penalty_coef=0.1`, `agent.model_sharing=False`, `data.max_prompt_length=8192`, `data.max_response_length=4096`.
- Train Qwen3-4B on the bundled `drmas_math` parquet split until val accuracy stabilizes.
- Pass criterion: `dual_agent/mean_reward` lifts off the early-step floor in <100 steps; val avg@16 (in eval mode) reaches a sane number (Dr.MAS paper full-FT reports 61.1% on Qwen3-4B math; LoRA expected within a few points).

### Phase B — Dr.MAS + soft-token continuous bridge (NOT hidden-state SSR)

**Decision (2026-04-28):** Phase B uses a **soft-token continuous bridge**, not the hidden-state SSR mechanism originally sketched. Hidden-state SSR is deferred to a separate later experiment if needed.

**Hard-token GRPO remains the main objective.** The bridge is a training-only auxiliary loss. Inference is unchanged: pure hard-token solver↔verifier rollout.

**Soft-token bridge primitive.** For a given response span, take the pre-sampling logits, keep the top-k logits, apply softmax with temperature τ, then take a weighted sum over the corresponding rows of the (shared) input-embedding matrix. The result is a differentiable surrogate embedding for the sampled token. Gradients flow: downstream loss → soft embedding → softmax probs → logits → LoRA params.

**Exp 3A — one-hop (warm-up).** `solver_1 logits → soft attempt_1 → verifier_1 teacher-forced loss`. Confirms the bridge passes useful gradient verifier→solver.

**Exp 3B — two-hop truncated BPTT (this phase's target).**
After the hard rollout produces `(attempt_1, critique_1, attempt_2)` for each trajectory, run a **differentiable teacher-forced replay**:
  1. Solver adapter on `[problem || attempt_1]` → logits over the attempt_1 span → soft `attempt_1` embeddings (top-k bridge).
  2. Verifier adapter on `[problem || soft_attempt_1 || verifier_instruction]`, teacher-force the hard `critique_1` tokens → verifier logits over critique_1 span → mean log-prob of critique_1.
  3. Convert verifier critique_1 logits → soft `critique_1` embeddings.
  4. Solver adapter on `[problem || soft_attempt_1 || soft_critique_1 || solver_2_instruction]`, teacher-force the hard `attempt_2` tokens → solver_2 logits → mean log-prob of attempt_2.

**Bridge loss (advantage-weighted, length-normalized):**
```
L_bridge_2hop = - A_traj.detach() * (
    α_verifier * mean_logp_critique_1
  + α_solver   * mean_logp_attempt_2
)
L_total = L_GRPO + λ_bridge * L_bridge_2hop
```
`A_traj` is the detached per-trajectory GRPO advantage. Mean (not summed) log-prob avoids length bias.

**Defaults.** `λ_bridge=0.01, top_k=16, τ=1.0, α_verifier=1.0, α_solver=1.0, max_soft_attempt_tokens=16, max_soft_critique_tokens=16, truncation=back` (math final answers cluster near the end; front-only would miss the answer). `bridge_warmup_step=0` initially.

**Configurable knobs.** `λ_bridge, top_k, τ, α_verifier, α_solver, max_soft_attempt_tokens, max_soft_critique_tokens, truncation_strategy ∈ {front, back, front_back, answer_span}, bridge_warmup_step`.

**Compute / placement.** Bridge runs **inside the actor train/update step with PyTorch autograd**, NOT inside vLLM/sglang rollout. Hard rollout still goes through sglang.

**Adapter assumption.** Solver and verifier are two LoRA adapters on the **same** Qwen3-4B base with the **same** tokenizer/embedding matrix. This is what makes the soft-token bridge cheap — no learned alignment module. If we later swap to different base models or tokenizers per agent, an alignment module becomes necessary; that is out of scope for 3B.

**Smoke config (must run before full).** 2 problems × 1 step × max_loop_num=2, top_k=16, max_soft_*_tokens=16, λ_bridge=0.01.

**Logging — split hard vs bridge.**
- Hard: `final_reward`, `attempt_2_accuracy` (and attempt_1 if scored), `hard_token_only_eval_accuracy`.
- Bridge: `L_bridge`, `mean_logp_critique_1`, `mean_logp_attempt_2`, `top_k_entropy`, `grad_norm_bridge_solver`, `grad_norm_bridge_verifier`, `λ_bridge`.

**Failure mode to watch.** If bridge loss improves but **hard-token-only eval accuracy drops**, the bridge is taking a soft shortcut that doesn't transfer to hard inference. Mitigations: lower λ, add KL regularization vs the prior policy, raise `bridge_warmup_step`, or shorten the soft span.

### Phase C — Three-way comparison
- Full-FT Dr.MAS (paper numbers, optionally re-run on identical data)
- LoRA Dr.MAS — Phase A baseline (this run: avg@16 = 53.80%, pass@16 = 70.39% on MATH-500 at step 200)
- LoRA Dr.MAS + soft-token bridge — Phase B
- Held-out: MATH-500 / AIME-2024 / AIME-2025 (`test.parquet`), avg@16 and pass@16.

## Hardware

- 4 × A100-80GB on the Chen GPU server (`/data/chenhongrui/`), CUDA devices 2,5,6,7.
- Dataset already at `/data/chenhongrui/drmas_data/{train,test_sampled,test}.parquet`.
- Base weights at `/data/chenhongrui/models/Qwen3-4B`.

## Why LoRA for Dr.MAS

`agent.model_sharing=False` in Dr.MAS instantiates two full Qwen3-4B copies (one per agent). Full-FT of both = ~32 GB optim states × 2, easily 200+ GB across 4 GPUs with optimizer-offload. LoRA at rank 64 reduces trainable params by ~100× per agent, fits comfortably without offloading the optimizer, and trains noticeably faster per step. Tradeoff: a small accuracy gap vs full-FT, which is what Phase C aims to quantify.

## Open questions

1. Should SSR ride on the Solver's *last hidden state* before its own LoRA, or after? Affects what the gradient sees.
2. Does the Verifier's `<verify>approve|reject</verify>` decision need to be conditioned on SSR, or only its critique tokens? The cleanest claim is "SSR helps the verifier reason"; making the verdict depend on SSR is stronger but harder to attribute.
3. SSR rank / dimensionality. The earlier dual-grpo work used 64-dim bottleneck → 2 prefix tokens; reuse that as a starting point.

## Out of scope for expr3

- Tuning the Solver's prompt template.
- Bigger base models (8B+) — Phase A may become memory-tight even with LoRA at 8B.
- Search agents (Dr.MAS supports them; we're scoping to math reasoning only).
