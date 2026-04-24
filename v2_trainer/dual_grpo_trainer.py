#!/usr/bin/env python3
"""Dual-GRPO Trainer: Single-process training with SSR gradient highway.

Implements the Solver-Verifier multi-agent math task with:
1. Standard GRPO text-only baseline (Dr.MAS style)
2. Dual-GRPO: text + SSR differentiable channel

Key idea: After each agent generates, extract hidden states → SSR encode →
prepend as prefix tokens to next agent's input during the training forward pass.
GRPO advantage signal backpropagates through SSR → gradient highway.

This is a self-contained trainer that doesn't require Ray/FSDP infrastructure.
Designed for research experiments on 1-2 GPUs.
"""

import argparse
import json
import os
import sys
import math
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)
from peft import LoraConfig, get_peft_model, TaskType

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.ssr_module import build_ssr_encoder, SSRBase, SSR_STRATEGIES
from src.dual_grpo_integration import extract_hidden_state_for_ssr

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ============================================================
# Config
# ============================================================
@dataclass
class DualGRPOConfig:
    # Model
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    # SSR
    ssr_strategy: str = "mlp"  # mlp, vq, attention, contrastive, linear, autoencoder
    ssr_dim: int = 64
    n_ssr_tokens: int = 2
    ssr_loss_weight: float = 0.01  # weight for auxiliary SSR loss
    use_ssr: bool = True  # False = text-only GRPO baseline

    # GRPO
    group_size: int = 4  # G rollouts per prompt
    clip_ratio: float = 0.2
    entropy_coeff: float = 0.01
    kl_coeff: float = 0.05  # KL penalty to prevent format collapse
    temperature: float = 1.0
    max_grad_norm: float = 1.0

    # Training
    lr: float = 5e-5
    ssr_lr: float = 1e-4  # separate LR for SSR params
    batch_size: int = 2  # prompts per step
    max_prompt_len: int = 384
    max_response_len: int = 192
    num_steps: int = 1000
    eval_every: int = 50
    save_every: int = 200
    warmup_steps: int = 50

    # Data
    dataset_path: str = ""  # path to math dataset parquet
    eval_dataset_path: str = ""

    # System
    device: str = "cuda"
    output_dir: str = "outputs/dual_grpo"
    seed: int = 42
    offline: bool = False  # use local_files_only for HF models


# ============================================================
# Prompts (from Dr.MAS)
# ============================================================
SOLVER_PROMPT = """Solve this math problem step by step. Give the final numerical answer within \\boxed{{}}.

Problem: {problem}
{team_context}"""

VERIFIER_PROMPT = """Check the solution below. If correct, say "APPROVED". If wrong, explain the error briefly.

Problem: {problem}
{team_context}"""


# ============================================================
# Dataset
# ============================================================
class MathDataset(Dataset):
    """Simple math dataset from JSONL or parquet."""

    def __init__(self, path: str, max_samples: int = None):
        self.data = []
        if not path or not os.path.exists(path):
            # Generate varied math problems for testing
            logger.warning(f"Dataset path '{path}' not found. Using generated math data.")
            rng = np.random.RandomState(42)
            ops = [
                ("+", lambda a, b: a + b),
                ("-", lambda a, b: a - b),
                ("*", lambda a, b: a * b),
            ]
            for i in range(200):
                op_name, op_fn = ops[i % len(ops)]
                if op_name == "*":
                    a, b = rng.randint(2, 30, size=2)
                else:
                    a, b = rng.randint(10, 500, size=2)
                if op_name == "-" and b > a:
                    a, b = b, a  # keep positive
                answer = op_fn(int(a), int(b))
                self.data.append({
                    "problem": f"Calculate: {a} {op_name} {b} = ?",
                    "answer": str(answer),
                })
        elif path.endswith(".parquet"):
            import pandas as pd
            df = pd.read_parquet(path)
            for _, row in df.iterrows():
                self.data.append({
                    "problem": row.get("prompt", row.get("problem", "")),
                    "answer": str(row.get("reward_model", {}).get("ground_truth", row.get("answer", ""))),
                })
        elif path.endswith(".jsonl") or path.endswith(".json"):
            import json
            with open(path) as f:
                for line in f:
                    self.data.append(json.loads(line))

        if max_samples:
            self.data = self.data[:max_samples]
        logger.info(f"Loaded {len(self.data)} samples from {path or 'dummy'}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# ============================================================
# Reward function (simplified math grading)
# ============================================================
def extract_boxed_answer(text: str) -> Optional[str]:
    """Extract answer from \\boxed{...}."""
    import re
    matches = re.findall(r'\\boxed\{([^}]*)\}', text)
    if matches:
        return matches[-1].strip()
    return None


def grade_math_answer(prediction: str, ground_truth: str) -> float:
    """Grade a math answer. Returns 1.0 for correct, 0.0 for incorrect.

    Tries multiple extraction methods:
    1. \\boxed{answer} format (preferred)
    2. "= answer" or "is answer" patterns
    3. Last number in the response
    """
    import re
    gt_clean = ground_truth.strip().replace(" ", "").replace(",", "")

    # Try boxed format first (reward 1.0)
    pred = extract_boxed_answer(prediction)
    if pred is not None:
        pred_clean = pred.strip().replace(" ", "").replace(",", "")
        if pred_clean == gt_clean:
            return 1.0

    # Try "= X" or "is X" patterns (reward 0.8 — correct but wrong format)
    patterns = [
        r'=\s*(-?\d[\d,]*\.?\d*)',
        r'(?:is|equals|result is|answer is)\s*(-?\d[\d,]*\.?\d*)',
        r'\*\*(-?\d[\d,]*\.?\d*)\*\*',
    ]
    for pat in patterns:
        matches = re.findall(pat, prediction)
        if matches:
            last_match = matches[-1].replace(",", "")
            if last_match == gt_clean:
                return 0.8  # correct answer, imperfect format

    # Try last number in response (reward 0.5)
    numbers = re.findall(r'-?\d+\.?\d*', prediction)
    if numbers and numbers[-1].replace(",", "") == gt_clean:
        return 0.5

    return 0.0


# ============================================================
# Agent wrapper
# ============================================================
class AgentWrapper:
    """Wraps a LoRA-adapted LLM as an agent with SSR support."""

    def __init__(
        self,
        name: str,
        model: nn.Module,
        tokenizer,
        ssr_encoder: Optional[SSRBase],
        prompt_template: str,
        config: DualGRPOConfig,
    ):
        self.name = name
        self.model = model
        self.tokenizer = tokenizer
        self.ssr_encoder = ssr_encoder
        self.prompt_template = prompt_template
        self.config = config

    def build_prompt(self, problem: str, team_context: str = "") -> str:
        return self.prompt_template.format(
            problem=problem,
            team_context=team_context if team_context else "(No prior output)",
        )

    @torch.no_grad()
    def generate(
        self,
        prompts: List[str],
        ssr_prefix: Optional[torch.Tensor] = None,
    ) -> Dict:
        """Generate responses and return all needed data for training.

        Returns dict with:
            responses: list of generated text
            prompt_ids: (batch, prompt_len) — tokenized prompts
            response_ids: (batch, response_len) — generated token IDs
            full_ids: (batch, total_len) — prompt + response IDs
            attention_mask: (batch, total_len)
            prompt_lens: (batch,) — actual prompt lengths
            hidden_states: (batch, hidden_size)
        """
        self.model.eval()

        # Apply chat template if available (e.g., Qwen3 needs enable_thinking=False)
        if hasattr(self.tokenizer, 'chat_template') and self.tokenizer.chat_template:
            chat_prompts = []
            for p in prompts:
                messages = [{"role": "user", "content": p}]
                text = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,
                )
                chat_prompts.append(text)
            prompts = chat_prompts

        # Tokenize prompts (left-padded for generation)
        encoded = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_prompt_len,
        ).to(self.config.device)

        prompt_ids = encoded["input_ids"]
        prompt_mask = encoded["attention_mask"]
        prompt_len = prompt_ids.size(1)
        prompt_actual_lens = prompt_mask.sum(dim=1)  # actual (non-pad) lengths

        # Build generation config; disable thinking mode for Qwen3
        eos_ids = self.tokenizer.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        gen_config = GenerationConfig(
            max_new_tokens=self.config.max_response_len,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            top_k=20,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            eos_token_id=eos_ids,
        )

        # Generate (no SSR during generation — SSR is training-time only)
        outputs = self.model.generate(
            **encoded,
            generation_config=gen_config,
        )

        # Split prompt and response
        full_ids = outputs  # (batch, prompt_len + response_len)
        response_ids = full_ids[:, prompt_len:]  # (batch, response_len)

        # Build attention mask for full sequence
        full_mask = torch.ones_like(full_ids)
        # Left padding means first (prompt_len - actual) tokens are padding
        for i in range(full_ids.size(0)):
            pad_len = prompt_len - prompt_actual_lens[i]
            if pad_len > 0:
                full_mask[i, :pad_len] = 0

        # Build response mask (1 for response tokens, 0 for prompt/pad)
        response_len = response_ids.size(1)
        response_mask = torch.ones(full_ids.size(0), response_len, device=full_ids.device)
        # Mask out padding in response (tokens after eos)
        for i in range(full_ids.size(0)):
            eos_positions = (response_ids[i] == self.tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
            if len(eos_positions) > 0:
                response_mask[i, eos_positions[0] + 1:] = 0

        # Decode text
        responses = self.tokenizer.batch_decode(response_ids, skip_special_tokens=True)

        # NOTE: Hidden states are extracted during the training forward pass
        # (in _compute_log_probs_from_ids), not here, to save GPU memory.

        return {
            "responses": responses,
            "full_ids": full_ids,
            "attention_mask": full_mask,
            "response_ids": response_ids,
            "response_mask": response_mask,
            "prompt_len": prompt_len,
        }

    # Log prob computation is now in DualGRPOTrainer._compute_log_probs_from_ids


# ============================================================
# GRPO advantage computation (Dr.MAS style)
# ============================================================
def compute_grpo_advantages(
    rewards: torch.Tensor,  # (batch * group_size,)
    group_size: int,
    agent_ids: Optional[torch.Tensor] = None,  # for agent-wise normalization
) -> torch.Tensor:
    """Compute GRPO advantages with optional agent-wise normalization.

    Group-relative: advantage = (reward - group_mean) / group_std
    Agent-wise (Dr.MAS): normalize within each agent's samples in the group
    """
    batch_size = rewards.size(0) // group_size
    rewards_grouped = rewards.view(batch_size, group_size)

    if agent_ids is not None:
        # Agent-wise normalization (Dr.MAS contribution)
        advantages = torch.zeros_like(rewards)
        unique_agents = agent_ids.unique()
        for aid in unique_agents:
            mask = agent_ids == aid
            agent_rewards = rewards[mask]
            n = agent_rewards.size(0) // group_size
            if n > 0:
                agent_grouped = agent_rewards.view(n, group_size)
                mean = agent_grouped.mean(dim=1, keepdim=True)
                std = agent_grouped.std(dim=1, keepdim=True).clamp(min=1e-8)
                agent_adv = ((agent_grouped - mean) / std).view(-1)
                advantages[mask] = agent_adv
    else:
        mean = rewards_grouped.mean(dim=1, keepdim=True)
        std = rewards_grouped.std(dim=1, keepdim=True).clamp(min=1e-8)
        advantages = ((rewards_grouped - mean) / std).view(-1)

    return advantages


# ============================================================
# Main training loop
# ============================================================
class DualGRPOTrainer:
    def __init__(self, config: DualGRPOConfig):
        self.config = config
        self.device = torch.device(config.device)

        # Set seed
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        # Monkey-patch for offline loading (Chen server can't reach HuggingFace)
        try:
            import transformers.utils.hub as tub
            tub.is_base_mistral = lambda *a, **k: False
        except Exception:
            pass

        # Load model and tokenizer
        logger.info(f"Loading model: {config.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name, trust_remote_code=True,
            local_files_only=config.offline,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"  # Required for decoder-only generation

        base_model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            local_files_only=config.offline,
        )

        # Apply LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        self.model = get_peft_model(base_model, lora_config)
        self.model.to(self.device)
        self.model.print_trainable_parameters()

        hidden_size = base_model.config.hidden_size
        logger.info(f"Hidden size: {hidden_size}")

        # Create SSR encoders (one per agent role)
        self.ssr_encoders = {}
        if config.use_ssr:
            for role in ["solver", "verifier"]:
                enc = build_ssr_encoder(
                    strategy=config.ssr_strategy,
                    hidden_size=hidden_size,
                    ssr_dim=config.ssr_dim,
                    n_tokens=config.n_ssr_tokens,
                    embed_dim=hidden_size,
                ).to(dtype=torch.bfloat16, device=self.device)
                self.ssr_encoders[role] = enc
            ssr_params = sum(
                sum(p.numel() for p in enc.parameters())
                for enc in self.ssr_encoders.values()
            )
            logger.info(f"SSR strategy: {config.ssr_strategy}, params: {ssr_params:,}")

        # Create agents (share the same model, different prompts)
        self.agents = {
            "solver": AgentWrapper(
                "solver", self.model, self.tokenizer,
                self.ssr_encoders.get("solver"),
                SOLVER_PROMPT, config,
            ),
            "verifier": AgentWrapper(
                "verifier", self.model, self.tokenizer,
                self.ssr_encoders.get("verifier"),
                VERIFIER_PROMPT, config,
            ),
        }

        # Optimizer: separate param groups for LoRA and SSR
        param_groups = [
            {"params": [p for p in self.model.parameters() if p.requires_grad], "lr": config.lr},
        ]
        if config.use_ssr:
            ssr_params_list = []
            for enc in self.ssr_encoders.values():
                ssr_params_list.extend(enc.parameters())
            param_groups.append({"params": ssr_params_list, "lr": config.ssr_lr})

        self.optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)

        # Dataset
        self.train_dataset = MathDataset(config.dataset_path)
        self.eval_dataset = MathDataset(config.eval_dataset_path, max_samples=50)

        # Output
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.global_step = 0
        self.metrics_history = []

    def collect_rollouts(
        self,
        problems: List[str],
        answers: List[str],
    ) -> Dict:
        """Collect G rollout groups for a batch of problems.

        Returns dict with all token IDs needed for GRPO update.
        """
        G = self.config.group_size
        B = len(problems)

        # Expand problems for G groups
        expanded_problems = [p for p in problems for _ in range(G)]
        expanded_answers = [a for a in answers for _ in range(G)]

        # Step 1: Solver generates
        solver_prompts = [
            self.agents["solver"].build_prompt(p) for p in expanded_problems
        ]
        solver_data = self.agents["solver"].generate(solver_prompts)

        # Step 2: Verifier generates (text-only during rollout)
        team_contexts = [
            f'The output of "Solver Agent": {resp}'
            for resp in solver_data["responses"]
        ]
        verifier_prompts = [
            self.agents["verifier"].build_prompt(p, tc)
            for p, tc in zip(expanded_problems, team_contexts)
        ]
        verifier_data = self.agents["verifier"].generate(verifier_prompts)

        # Step 3: Grade answers
        rewards = []
        for solver_resp, gt in zip(solver_data["responses"], expanded_answers):
            reward = grade_math_answer(solver_resp, gt)
            rewards.append(reward)

        rewards = torch.tensor(rewards, device=self.device, dtype=torch.float32)

        return {
            "solver": solver_data,
            "verifier": verifier_data,
            "rewards": rewards,
            "group_size": G,
            "batch_size": B,
        }

    def _compute_log_probs_single(
        self,
        full_ids: torch.Tensor,      # (1, total_len)
        attention_mask: torch.Tensor, # (1, total_len)
        response_len: int,
        ssr_prefix: Optional[torch.Tensor] = None,
        extract_hidden: bool = False,
    ):
        """Forward pass for a single sequence. Returns (log_probs, entropy, hidden).

        Uses a forward hook to capture only the last layer's last-token hidden state,
        avoiding storing all 36 layers × full sequence in memory.
        """
        captured_hidden = [None]

        # Register hook to capture last-token hidden from last layer (memory-efficient)
        hook_handle = None
        if extract_hidden:
            def hook_fn(module, input, output):
                # output is (hidden_states, ...) from the last transformer layer
                # We only need the last token's hidden state
                if isinstance(output, tuple):
                    h = output[0]
                else:
                    h = output
                seq_len = attention_mask.sum(dim=1).long() - 1
                captured_hidden[0] = h[0, seq_len[0]].detach()  # (hidden_size,)

            # Get the last transformer layer
            base = self.model.base_model if hasattr(self.model, 'base_model') else self.model
            if hasattr(base, 'model') and hasattr(base.model, 'model'):
                layers = base.model.model.layers  # PeftModel -> base -> model -> layers
            elif hasattr(base, 'model') and hasattr(base.model, 'layers'):
                layers = base.model.layers
            else:
                layers = None

            if layers is not None:
                hook_handle = layers[-1].register_forward_hook(hook_fn)

        if ssr_prefix is not None and self.config.use_ssr:
            embed_layer = self.model.get_input_embeddings()
            text_embeds = embed_layer(full_ids)
            n_ssr = ssr_prefix.size(1)
            inputs_embeds = torch.cat([ssr_prefix, text_embeds], dim=1)
            ssr_mask = torch.ones(1, n_ssr, device=full_ids.device, dtype=attention_mask.dtype)
            ext_mask = torch.cat([ssr_mask, attention_mask], dim=1)
            output = self.model(inputs_embeds=inputs_embeds, attention_mask=ext_mask,
                                use_cache=False)
            logits = output.logits[:, n_ssr:, :]
        else:
            output = self.model(input_ids=full_ids, attention_mask=attention_mask,
                                use_cache=False)
            logits = output.logits

        if hook_handle is not None:
            hook_handle.remove()

        logits = logits / self.config.temperature
        shifted_logits = logits[:, :-1, :]
        shifted_labels = full_ids[:, 1:]
        all_lp = F.log_softmax(shifted_logits, dim=-1)
        token_lp = torch.gather(all_lp, dim=-1, index=shifted_labels.unsqueeze(-1)).squeeze(-1)
        resp_lp = token_lp[:, -response_len:]

        resp_logits = shifted_logits[:, -response_len:, :]
        p = F.softmax(resp_logits, dim=-1)
        ent = -(p * F.log_softmax(resp_logits, dim=-1)).sum(-1)

        return resp_lp.squeeze(0), ent.squeeze(0), captured_hidden[0]

    def _compute_log_probs_from_ids(
        self,
        full_ids: torch.Tensor,      # (batch, total_len)
        attention_mask: torch.Tensor, # (batch, total_len)
        response_mask: torch.Tensor,  # (batch, response_len)
        ssr_prefix: Optional[torch.Tensor] = None,
        need_hidden: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Compute per-token log probs with micro-batching (1 seq at a time) to save memory."""
        response_len = response_mask.size(1)
        extract_hidden = need_hidden and self.config.use_ssr
        batch_size = full_ids.size(0)

        all_lp, all_ent, all_hidden = [], [], []
        for i in range(batch_size):
            ssr_i = ssr_prefix[i:i+1] if ssr_prefix is not None else None
            lp, ent, h = self._compute_log_probs_single(
                full_ids[i:i+1], attention_mask[i:i+1], response_len,
                ssr_prefix=ssr_i, extract_hidden=extract_hidden,
            )
            all_lp.append(lp)
            all_ent.append(ent)
            if h is not None:
                all_hidden.append(h)

        resp_log_probs = torch.stack(all_lp, dim=0)  # (batch, response_len)
        entropy = torch.stack(all_ent, dim=0)
        last_hidden = torch.stack(all_hidden, dim=0) if all_hidden else None  # (batch, hidden_size)

        return resp_log_probs, entropy, last_hidden

    def grpo_update(self, rollout_data: Dict) -> Dict[str, float]:
        """Perform GRPO policy update with SSR gradient highway."""
        self.model.train()
        for enc in self.ssr_encoders.values():
            enc.train()

        rewards = rollout_data["rewards"]
        G = rollout_data["group_size"]
        solver = rollout_data["solver"]
        verifier = rollout_data["verifier"]

        # Compute GRPO advantages
        advantages = compute_grpo_advantages(rewards, G)

        # Use stored token IDs directly (no re-tokenization!)
        solver_full_ids = solver["full_ids"]
        solver_mask = solver["attention_mask"]
        solver_resp_mask = solver["response_mask"]

        verifier_full_ids = verifier["full_ids"]
        verifier_mask = verifier["attention_mask"]
        verifier_resp_mask = verifier["response_mask"]

        # Compute old (reference) log probs
        with torch.no_grad():
            old_solver_lp, _, _ = self._compute_log_probs_from_ids(
                solver_full_ids, solver_mask, solver_resp_mask)
            old_verifier_lp, _, _ = self._compute_log_probs_from_ids(
                verifier_full_ids, verifier_mask, verifier_resp_mask)

        # Training forward pass
        self.optimizer.zero_grad()

        # 1. Solver forward → hidden states → SSR tokens
        solver_lp, solver_entropy, solver_hidden = self._compute_log_probs_from_ids(
            solver_full_ids, solver_mask, solver_resp_mask, need_hidden=True)

        # 2. SSR encode (GRADIENT HIGHWAY)
        ssr_prefix = None
        ssr_extra_loss = torch.tensor(0.0, device=self.device)
        if self.config.use_ssr and "solver" in self.ssr_encoders:
            ssr_prefix = self.ssr_encoders["solver"](solver_hidden)
            ssr_extra_loss = self.ssr_encoders["solver"].extra_loss()

        # 3. Verifier forward WITH SSR prefix
        verifier_lp, verifier_entropy, _ = self._compute_log_probs_from_ids(
            verifier_full_ids, verifier_mask, verifier_resp_mask, ssr_prefix=ssr_prefix)

        # 4. Policy losses
        def policy_loss(lp, old_lp, advs, mask):
            min_len = min(lp.size(1), old_lp.size(1), mask.size(1))
            lp, old_lp, mask = lp[:, :min_len], old_lp[:, :min_len], mask[:, :min_len]
            ratio = torch.exp(lp - old_lp).clamp(max=10.0)  # clamp ratio to prevent explosion
            adv = advs.unsqueeze(1).expand_as(ratio)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - self.config.clip_ratio, 1 + self.config.clip_ratio) * adv
            loss = -(torch.min(surr1, surr2) * mask).sum() / mask.sum().clamp(min=1)
            clip_frac = (((ratio - 1).abs() > self.config.clip_ratio).float() * mask).sum() / mask.sum().clamp(min=1)
            return loss, clip_frac

        solver_loss, solver_clip = policy_loss(solver_lp, old_solver_lp, advantages, solver_resp_mask)
        verifier_loss, verifier_clip = policy_loss(verifier_lp, old_verifier_lp, advantages, verifier_resp_mask)

        # Entropy bonus
        solver_ent = (solver_entropy * solver_resp_mask).sum() / solver_resp_mask.sum().clamp(min=1)
        verifier_ent = (verifier_entropy * verifier_resp_mask).sum() / verifier_resp_mask.sum().clamp(min=1)

        # KL penalty (prevent drift from initial policy)
        kl_loss = torch.tensor(0.0, device=self.device)
        if self.config.kl_coeff > 0:
            solver_kl = ((old_solver_lp - solver_lp) * solver_resp_mask[:, :old_solver_lp.size(1)]).sum() / solver_resp_mask.sum().clamp(min=1)
            verifier_kl = ((old_verifier_lp - verifier_lp) * verifier_resp_mask[:, :old_verifier_lp.size(1)]).sum() / verifier_resp_mask.sum().clamp(min=1)
            kl_loss = solver_kl + verifier_kl

        # Total loss
        total_loss = (
            solver_loss + verifier_loss
            - self.config.entropy_coeff * (solver_ent + verifier_ent)
            + self.config.kl_coeff * kl_loss
            + self.config.ssr_loss_weight * ssr_extra_loss
        )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.model.parameters()) + list(
                p for enc in self.ssr_encoders.values() for p in enc.parameters()
            ),
            self.config.max_grad_norm,
        )
        self.optimizer.step()

        metrics = {
            "loss/total": total_loss.item(),
            "loss/solver_pg": solver_loss.item(),
            "loss/verifier_pg": verifier_loss.item(),
            "loss/kl": kl_loss.item(),
            "loss/ssr_extra": ssr_extra_loss.item(),
            "entropy/solver": solver_ent.item(),
            "entropy/verifier": verifier_ent.item(),
            "clip_frac/solver": solver_clip.item(),
            "clip_frac/verifier": verifier_clip.item(),
            "reward/mean": rewards.mean().item(),
            "reward/std": rewards.std().item(),
            "reward/accuracy": (rewards > 0.1).float().mean().item(),
            "advantage/mean": advantages.mean().item(),
            "advantage/std": advantages.std().item(),
        }
        return metrics

    def evaluate(self) -> Dict[str, float]:
        """Evaluate on held-out problems."""
        self.model.eval()
        for enc in self.ssr_encoders.values():
            enc.eval()

        correct = 0
        total = 0

        for sample in self.eval_dataset:
            problem = sample["problem"]
            answer = sample["answer"]

            prompt = self.agents["solver"].build_prompt(problem)
            gen_data = self.agents["solver"].generate([prompt])

            reward = grade_math_answer(gen_data["responses"][0], answer)
            correct += reward
            total += 1

        accuracy = correct / max(total, 1)
        return {"eval/accuracy": accuracy, "eval/total": total}

    def train(self):
        """Main training loop."""
        logger.info(f"Starting Dual-GRPO training: use_ssr={self.config.use_ssr}, "
                     f"strategy={self.config.ssr_strategy}, G={self.config.group_size}")
        logger.info(f"Output: {self.output_dir}")

        dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=True,
        )
        data_iter = iter(dataloader)

        for step in range(1, self.config.num_steps + 1):
            self.global_step = step
            t0 = time.time()

            # Get batch
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            problems = batch["problem"]
            answers = batch["answer"]

            # Collect rollouts (generation phase — eval mode, no grad)
            rollout_data = self.collect_rollouts(
                list(problems), list(answers),
            )

            # Free generation cache before training
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # GRPO update (training phase)
            metrics = self.grpo_update(rollout_data)
            metrics["time/step"] = time.time() - t0

            self.metrics_history.append({"step": step, **metrics})

            # Log
            if step % 10 == 0:
                acc = metrics["reward/accuracy"]
                loss = metrics["loss/total"]
                logger.info(
                    f"[{step:>5}/{self.config.num_steps}] "
                    f"loss={loss:.4f} acc={acc:.1%} "
                    f"reward={metrics['reward/mean']:.3f} "
                    f"time={metrics['time/step']:.1f}s"
                )

            # Evaluate
            if step % self.config.eval_every == 0:
                eval_metrics = self.evaluate()
                logger.info(f"  EVAL: accuracy={eval_metrics['eval/accuracy']:.1%}")
                self.metrics_history[-1].update(eval_metrics)

            # Save
            if step % self.config.save_every == 0:
                self.save_checkpoint(step)

        # Final eval and save
        eval_metrics = self.evaluate()
        logger.info(f"FINAL: accuracy={eval_metrics['eval/accuracy']:.1%}")
        self.save_checkpoint("final")
        self.save_metrics()

        return eval_metrics

    def save_checkpoint(self, step):
        ckpt_dir = self.output_dir / f"checkpoint-{step}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Save LoRA weights
        self.model.save_pretrained(ckpt_dir / "lora")

        # Save SSR encoders
        if self.ssr_encoders:
            ssr_state = {k: v.state_dict() for k, v in self.ssr_encoders.items()}
            torch.save(ssr_state, ckpt_dir / "ssr_encoders.pt")

        logger.info(f"Saved checkpoint to {ckpt_dir}")

    def save_metrics(self):
        with open(self.output_dir / "metrics.json", "w") as f:
            json.dump(self.metrics_history, f, indent=2)


# ============================================================
# Entry point
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Dual-GRPO Trainer")

    # Core
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--use-ssr", action="store_true", default=True)
    parser.add_argument("--no-ssr", dest="use_ssr", action="store_false")
    parser.add_argument("--ssr-strategy", default="mlp", choices=list(SSR_STRATEGIES.keys()))
    parser.add_argument("--ssr-dim", type=int, default=64)
    parser.add_argument("--n-ssr-tokens", type=int, default=2)

    # LoRA
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)

    # GRPO
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-4)

    # Data
    parser.add_argument("--dataset", default="")
    parser.add_argument("--eval-dataset", default="")

    # System
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="outputs/dual_grpo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline", action="store_true", help="Use local_files_only for HF model loading")

    args = parser.parse_args()

    config = DualGRPOConfig(
        model_name=args.model,
        use_ssr=args.use_ssr,
        ssr_strategy=args.ssr_strategy,
        ssr_dim=args.ssr_dim,
        n_ssr_tokens=args.n_ssr_tokens,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        group_size=args.group_size,
        batch_size=args.batch_size,
        num_steps=args.num_steps,
        lr=args.lr,
        dataset_path=args.dataset,
        eval_dataset_path=args.eval_dataset,
        device=args.device,
        output_dir=args.output_dir,
        seed=args.seed,
        offline=args.offline,
    )

    if config.device == "cuda" and not torch.cuda.is_available():
        config.device = "cpu"
        logger.warning("CUDA not available, falling back to CPU")

    trainer = DualGRPOTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
