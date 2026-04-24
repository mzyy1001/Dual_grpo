# Dual-GRPO: Differentiable SSR Communication for Multi-Agent LLM RL

This repository contains two lines of work on adding a **differentiable Structured Semantic Representation (SSR) channel** between agents in multi-agent LLM reinforcement learning, extending GRPO (DeepSeek / Dr.MAS style) with LoRA for parameter-efficient training.

## Repository layout

```
Dual_grpo/
├── v2_trainer/        # Homebrew single-file multi-agent GRPO trainer (our v1/v2)
├── drmas_patches/     # Surgical adaptation of Dr.MAS upstream (LoRA + sglang + SSR)
├── plots/             # Learning curves from Exp 1 (Dr.MAS + LoRA)
├── meeting_report/    # Written reports (main_v3.pdf, methods_explained.pdf)
└── scripts/           # Analysis, plotting, and preprocessing scripts
```

## Two tracks

### Track A — `v2_trainer/` (self-contained, works on 1-3 GPUs)

A single-file GRPO + PPO trainer with:
- **Multi-adapter peft LoRA** (separate LoRA weights per agent via `set_adapter`)
- **SSR gradient-highway module** (`ssr_module.py`) — solver hidden states → MLP → soft-prefix tokens prepended to verifier's input
- **MARTI-style GRPO advantage dispatch** (`marti_grpo.py`): `group_norm`, `rloo`, `dr_grpo`, `reinforce_baseline`
- **Sympy-based math grader** (from MARTI/DeepScaleR, not in repo but documented)

Key contribution: gradient from verifier's GRPO loss flows through the SSR prefix back into solver's LoRA, enabling end-to-end differentiable inter-agent training.

Known limitation: runs only in a single process, so scaling to large batches requires more GPU memory per node.

### Track B — `drmas_patches/` (surgical extension of upstream Dr.MAS)

Adapts the upstream [Dr.MAS framework](https://github.com/langfengQ/DrMAS) (based on verl + sglang) with minimal changes:

- **`run_math_lora_exp1.sh`** — single-LLM (shared-weights) multi-agent GRPO + LoRA baseline
- **`run_math_lora.sh`** — double-LLM DrMAS-style GRPO + LoRA (per-agent advantage normalization)
- **`data_preprocess_drmas_math.py`** — builds the DAPO-filter + MATH-500 + AIME24/25 + OlympiadBench + AMC-23 + Minerva parquet splits
- **`sglang_qwen3_lora_patch.diff`** — patch to sglang 0.4.6.post5's `qwen3.py` to strip peft's `base_model.model.` prefix and `.base_layer.` suffix during weight sync

The only intended modifications vs upstream Dr.MAS: full-FT → LoRA. SSR integration is planned next (Exp 3).

## Three-experiment plan

1. **Exp 1** — Single-LLM (model_sharing=True) + standard GRPO + LoRA
2. **Exp 2** — Double-LLM (model_sharing=False) + Dr.MAS GRPO (per-agent advantage normalization) + LoRA
3. **Exp 3** — Double-LLM + Dr.MAS GRPO + **SSR gradient highway** + LoRA

Exp 1 first run diverged to NaN around step 134 (due to lr=3e-5 being too aggressive for LoRA+GRPO+multi-agent). Relaunched with lr=1e-5 + KL penalty (coef=0.01, k3 estimator). See `plots/exp1_combined.png` for first-run learning curves.

## Environment

- `med_rec2` conda env (torch 2.6.0 + vllm 0.8.3 + sglang 0.4.6.post5 + sgl-kernel 0.1.5 + torchao 0.9.0 + peft 0.15.2 + flash-attn 2.7.4.post1 + ray 2.47.0 + verl 0.3.1.dev)
- 4× A100-80GB (or equivalent)
- Qwen3-4B base model (downloaded from ModelScope)

## Key findings so far (Exp 1 first run)

- **Qwen3-4B baseline on MATH-500 first-50: ~80%** (Dr.MAS paper reports full-FT ~60% — our higher baseline due to Qwen3's dual-mode improvements since the paper)
- **GRPO oscillation is normal**: MATH-500 swings ±7pp, mostly explained by small test set variance (50 problems × binary scoring → 1σ ≈ 5.7%)
- **LoRA saves ~50GB per GPU** compared to full-FT; enables 4×A100-80GB to fit Qwen3-4B + batch 32 × group 8 × seq 12K comfortably

## References

- Dr.MAS: Multi-agent GRPO — https://github.com/langfengQ/DrMAS
- MARTI: https://github.com/TsinghuaC3I/MARTI (we adopted their `group_norm` advantage estimator and sympy math grader)
- verl: https://github.com/volcengine/verl (the underlying RL framework Dr.MAS uses)
- sglang: https://github.com/sgl-project/sglang (rollout backend)

## Status

Work in progress. Track A validated end-to-end; Track B has Exp 1 running (Exp 2 + 3 pending).
