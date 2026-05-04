"""Real-model smoke for the soft-token bridge.

Runs in <2 min on a single GPU. Loads Qwen3-4B with two LoRA adapters
(Solver Agent / Verifier Agent), synthesizes a tiny rollout batch, and
exercises compute_bridge_2hop_loss + adapter switching + backward.

Goal: validate that the bridge infrastructure works end-to-end on a real
model BEFORE doing the trainer integration. If this passes:
  * peft set_adapter() works for our two-adapter setup
  * the shared input-embedding matrix is reachable via get_input_embeddings()
  * forward(inputs_embeds=...) accepts our soft embeddings
  * loss.backward() actually populates LoRA gradients
  * no OOM / dtype mismatch issues with the 4B model

Run on Chen (one GPU is enough):
    CUDA_VISIBLE_DEVICES=2 \\
        /data/anaconda3/envs/med_rec2/bin/python \\
        verl/workers/bridge/smoke_real_model.py
"""

from __future__ import annotations

import os
import sys
import time
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, AutoModelForCausalLM

# Allow running this file directly without verl/__init__ pulling in ray.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib.util
spec = importlib.util.spec_from_file_location("bridge_mod", os.path.join(HERE, "soft_token_bridge.py"))
bridge = importlib.util.module_from_spec(spec)
sys.modules["bridge_mod"] = bridge
spec.loader.exec_module(bridge)


BASE_MODEL = os.environ.get("SMOKE_MODEL_PATH", "/data/chenhongrui/models/Qwen3-4B")


def main():
    print(f"=== loading tokenizer + base model: {BASE_MODEL} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map="cuda")

    print("=== attaching LoRA adapters: Solver Agent + Verifier Agent ===", flush=True)
    lora_config = LoraConfig(
        r=64, lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config, adapter_name="Solver Agent")
    model.add_adapter("Verifier Agent", lora_config)

    # Mark BOTH adapters' params trainable (peft's default: only the active one).
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.requires_grad = True
    model.set_adapter("Solver Agent")
    model.train()
    print(f"  trainable LoRA params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Sanity-check that get_input_embeddings reaches the shared matrix.
    embed = model.get_input_embeddings().weight
    print(f"  embedding matrix shape: {tuple(embed.shape)}, dtype={embed.dtype}, device={embed.device}")

    # ---------------- synthesize a tiny "rollout" ---------------- #
    B = 2
    P, T1, IV, T2, IS, T3 = 6, 8, 4, 8, 4, 8
    V = embed.size(0)
    device = embed.device

    def rand_ids(B, L): return torch.randint(0, V - 1, (B, L), device=device)
    def ones_mask(B, L): return torch.ones(B, L, dtype=torch.long, device=device)

    advantages = torch.tensor([0.5, -0.3], device=device)

    cfg = bridge.SoftTokenBridgeConfig(
        enable=True, num_hops=2,
        lambda_bridge=0.01,
        top_k=16, tau=1.0,
        max_soft_attempt_tokens=4,
        max_soft_critique_tokens=4,
        truncation_strategy="back",
    )

    # peft's set_adapter() disables requires_grad on inactive adapters; we
    # need ALL LoRA params trainable so backward populates .grad for both.
    def _enable_all_lora_grads():
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.requires_grad = True

    def forward_with_adapter(adapter_name):
        def _fwd(input_ids=None, inputs_embeds=None, attention_mask=None):
            model.set_adapter(adapter_name)
            _enable_all_lora_grads()
            kwargs = {"attention_mask": attention_mask, "use_cache": False}
            if input_ids is not None: kwargs["input_ids"] = input_ids
            if inputs_embeds is not None: kwargs["inputs_embeds"] = inputs_embeds
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(**kwargs)
            return out.logits
        return _fwd

    # ---------------- run bridge loss + backward ---------------- #
    print("=== compute_bridge_2hop_loss (B=2, soft tokens=4 each) ===", flush=True)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    loss, metrics = bridge.compute_bridge_2hop_loss(
        cfg=cfg,
        forward_solver=forward_with_adapter("Solver Agent"),
        forward_verifier=forward_with_adapter("Verifier Agent"),
        embed_matrix=embed,
        problem_ids=rand_ids(B, P),       problem_mask=ones_mask(B, P),
        attempt_1_ids=rand_ids(B, T1),    attempt_1_mask=ones_mask(B, T1),
        verifier_instr_ids=rand_ids(B, IV), verifier_instr_mask=ones_mask(B, IV),
        critique_1_ids=rand_ids(B, T2),   critique_1_mask=ones_mask(B, T2),
        solver_2_instr_ids=rand_ids(B, IS), solver_2_instr_mask=ones_mask(B, IS),
        attempt_2_ids=rand_ids(B, T3),    attempt_2_mask=ones_mask(B, T3),
        advantages_traj=advantages,
    )
    print(f"  forward time: {time.time()-t0:.2f}s")
    print(f"  loss: {float(loss):.6f}")
    print(f"  metrics: {metrics}")

    print("=== loss.backward() ===", flush=True)
    t0 = time.time()
    loss.backward()
    print(f"  backward time: {time.time()-t0:.2f}s")

    # Check that gradients reached BOTH adapters.
    grads_per_adapter = {"Solver Agent": 0.0, "Verifier Agent": 0.0, "other": 0.0}
    for n, p in model.named_parameters():
        if p.grad is None: continue
        g = float(p.grad.abs().sum().detach())
        if "Solver Agent" in n: grads_per_adapter["Solver Agent"] += g
        elif "Verifier Agent" in n: grads_per_adapter["Verifier Agent"] += g
        else: grads_per_adapter["other"] += g
    print(f"  abs-sum gradient by adapter: {grads_per_adapter}")
    assert grads_per_adapter["Solver Agent"] > 0, "no gradient reached Solver LoRA"
    assert grads_per_adapter["Verifier Agent"] > 0, "no gradient reached Verifier LoRA"

    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"  peak GPU mem: {peak_gb:.2f} GB")
    print("\n=== SMOKE PASSED ===")


if __name__ == "__main__":
    main()
