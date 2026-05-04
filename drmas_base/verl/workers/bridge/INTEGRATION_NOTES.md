# Soft-token bridge — integration notes

The bridge module (`soft_token_bridge.py`) is fully unit-tested and self-contained. To wire it into the Dr.MAS training loop, three small patches are needed. **Each is described below with a precise location, the change, and what it depends on.** No production code is patched yet — these notes are the diff to apply when ready.

## Prerequisite: `model_sharing=True`

The bridge assumes both agents share one base model and one input-embedding matrix. Phase A's `model_sharing=False` instantiates two separate Qwen3-4B copies and breaks this assumption. **Phase B's launch script (`run_math_lora_bridge.sh`) sets `model_sharing=True` already — no other action needed.**

Side-effect: a Phase A control re-run with `model_sharing=True` (no bridge) would be useful for fair Phase A vs Phase B comparison, but it's not blocking — the existing Phase A baseline (model_sharing=False) is still a valid lower bound.

## Patch 1 — load bridge config in actor init

**File:** `verl/workers/actor/dp_actor.py`

**Where:** in `DataParallelPPOActor.__init__` (after the existing config copy / sharding setup, before `self.actor_module = ...` is finalized).

**Change:** read the optional `bridge.*` sub-config off `self.config` and stash a `SoftTokenBridgeConfig` on the actor.

```python
# At top of file
from verl.workers.bridge import SoftTokenBridgeConfig

# In __init__, after self.config is set:
bridge_cfg_dict = self.config.get("bridge", None)
if bridge_cfg_dict is not None and bridge_cfg_dict.get("enable", False):
    self.bridge_cfg = SoftTokenBridgeConfig(
        enable=True,
        num_hops=int(bridge_cfg_dict.get("num_hops", 2)),
        lambda_bridge=float(bridge_cfg_dict.get("lambda_bridge", 0.01)),
        top_k=int(bridge_cfg_dict.get("top_k", 16)),
        tau=float(bridge_cfg_dict.get("tau", 1.0)),
        alpha_solver=float(bridge_cfg_dict.get("alpha_solver", 1.0)),
        alpha_verifier=float(bridge_cfg_dict.get("alpha_verifier", 1.0)),
        max_soft_attempt_tokens=int(bridge_cfg_dict.get("max_soft_attempt_tokens", 16)),
        max_soft_critique_tokens=int(bridge_cfg_dict.get("max_soft_critique_tokens", 16)),
        truncation_strategy=str(bridge_cfg_dict.get("truncation_strategy", "back")),
        bridge_warmup_step=int(bridge_cfg_dict.get("bridge_warmup_step", 0)),
    )
else:
    self.bridge_cfg = None
```

## Patch 2 — add a `bridge_step` method to the actor

**File:** `verl/workers/actor/dp_actor.py`

**Where:** as a new method on `DataParallelPPOActor`, immediately after `update_policy`.

**Why a separate method, not inline inside `update_policy`:** the bridge needs cross-agent token data (solver's `attempt_1`, `attempt_2` AND verifier's `critique_1`). With model_sharing=True the underlying actor module already has both LoRA adapters, but `update_policy` is called per-agent — adding the bridge inline would either run it twice (wasteful) or run it only on one side (asymmetric). A dedicated method called once per global step from the trainer is cleaner.

```python
def bridge_step(self, data: DataProto, global_step: int) -> Dict:
    """Run the soft-token bridge auxiliary loss + optimizer step.

    Expects `data` to carry per-trajectory PADDED tensors:
        problem_ids/_mask, attempt_1_ids/_mask, verifier_instr_ids/_mask,
        critique_1_ids/_mask, solver_2_instr_ids/_mask, attempt_2_ids/_mask,
        advantages_traj   (B,)  - per-trajectory scalar advantage
    """
    from verl.workers.bridge import compute_bridge_2hop_loss
    if self.bridge_cfg is None or not self.bridge_cfg.enable:
        return {}
    if global_step < self.bridge_cfg.bridge_warmup_step:
        return {"bridge/lambda": 0.0, "bridge/skipped": 1.0}

    self.actor_module.train()

    # The PEFT base module exposes set_adapter() to switch between the two
    # named adapters. We wrap forward closures that toggle adapters.
    peft_model = getattr(self.actor_module, "_fsdp_wrapped_module", self.actor_module)

    def forward_with_adapter(adapter_name):
        def _fwd(input_ids=None, inputs_embeds=None, attention_mask=None):
            peft_model.set_adapter(adapter_name)
            kwargs = {"attention_mask": attention_mask}
            if input_ids is not None: kwargs["input_ids"] = input_ids
            if inputs_embeds is not None: kwargs["inputs_embeds"] = inputs_embeds
            out = self.actor_module(**kwargs, use_cache=False)
            return out.logits if hasattr(out, "logits") else out
        return _fwd

    # The shared input-embedding matrix.
    embed_matrix = peft_model.get_input_embeddings().weight  # (V, D)

    self.actor_optimizer.zero_grad()
    loss, metrics = compute_bridge_2hop_loss(
        cfg=self.bridge_cfg,
        forward_solver=forward_with_adapter(self.bridge_cfg.solver_adapter_name),
        forward_verifier=forward_with_adapter(self.bridge_cfg.verifier_adapter_name),
        embed_matrix=embed_matrix,
        problem_ids=data.batch["problem_ids"],
        problem_mask=data.batch["problem_mask"],
        attempt_1_ids=data.batch["attempt_1_ids"],
        attempt_1_mask=data.batch["attempt_1_mask"],
        verifier_instr_ids=data.batch["verifier_instr_ids"],
        verifier_instr_mask=data.batch["verifier_instr_mask"],
        critique_1_ids=data.batch["critique_1_ids"],
        critique_1_mask=data.batch["critique_1_mask"],
        solver_2_instr_ids=data.batch["solver_2_instr_ids"],
        solver_2_instr_mask=data.batch["solver_2_instr_mask"],
        attempt_2_ids=data.batch["attempt_2_ids"],
        attempt_2_mask=data.batch["attempt_2_mask"],
        advantages_traj=data.batch["advantages_traj"],
    )
    loss.backward()
    grad_norm = self._optimizer_step()
    metrics["bridge/grad_norm"] = float(grad_norm.detach())
    metrics["bridge/global_step"] = int(global_step)
    # restore default adapter so subsequent calls (if any) start clean
    peft_model.set_adapter(self.bridge_cfg.solver_adapter_name)
    return metrics
```

**Risk:** `set_adapter` on a peft model wrapped by FSDP2 is allowed (we use it during rollout already in math_orchestra), but the bridge does it INSIDE a forward-grad context. Worth a smoke test specifically targeting this — the test_soft_token_bridge.py file uses TinyLM stubs so it doesn't exercise FSDP+peft.

## Patch 3 — assemble bridge inputs in the trainer

**File:** `verl/trainer/ppo/ray_trainer.py`

**Where:** after the `compute_advantage(...)` call and after both agents' `update_policy` have been dispatched, but before `metrics_logger.log(...)`.

**Change:** assemble a fresh DataProto with the cross-agent token tensors and dispatch `bridge_step` once.

```python
# After existing update_policy dispatches:
if self.config.actor_rollout_ref.actor.get("bridge", {}).get("enable", False):
    bridge_data = self._assemble_bridge_data(rollout_events, advantages)
    bridge_metrics_per_wg = {
        wg_id: wg.bridge_step(bridge_data, self.global_step)
        for wg_id, wg in self.actor_rollout_wg.items()
    }
    for wg_id, m in bridge_metrics_per_wg.items():
        for k, v in m.items():
            metrics[f"{wg_id}/{k}"] = v
```

The `_assemble_bridge_data` helper needs to:
- Group events by `trajectory_idx`
- For each trajectory, pull `attempt_1` / `critique_1` / `attempt_2` token IDs and masks
- Pad to common shapes per-batch
- Compute the per-trajectory scalar advantage (mean over attempt_2 token advantages, since attempt_2 is the credited turn)
- Wrap into a DataProto with the keys named in Patch 2

This is mechanical but moderately fiddly because of how Dr.MAS interleaves events. Suggested implementation: re-use Dr.MAS's existing `split_batch_by_wg_ids` to first split into solver/verifier batches, then re-pair by `trajectory_idx`.

## Patch 4 — the `verifier_instr_ids` / `solver_2_instr_ids` problem

The bridge needs the literal token IDs of the **system-prompt suffix** that goes between turns: between `attempt_1` and `critique_1` (the verifier's "review the solver's solution" instruction), and between `critique_1` and `attempt_2` (the solver's "try again given the critique" instruction).

In Dr.MAS the orchestrator concatenates these via the chat template. The cleanest approach is:

- During rollout, `math_orchestra.py` already builds the verifier's chat-template input. Save the **delta** (the tokens added between attempt_1's end and the verifier's response) as `verifier_instr_ids`. Same for the solver-turn-2 prompt.
- These deltas have constant content per chat template, so they can be precomputed once at trainer init and broadcast to every trajectory of a batch (no per-trajectory variation).

**Quick win:** use `tokenizer.apply_chat_template` with a placeholder and diff the rendered tokens; capture the delta once in `math_orchestra.__init__`.

## Smoke checklist

Once patches 1–4 land:
1. `bash run_math_lora_bridge.sh smoke` (2 problems × 1 step, λ=0.01, max_soft=16).
2. Watch for:
   - hard-token GRPO metrics still emitted (`actor/.../pg_loss` etc.)
   - `bridge/loss`, `bridge/mean_logp_*`, `bridge/topk_entropy_*` appear
   - `bridge/grad_norm` is finite (not NaN, not 0)
   - no OOM (bridge replays add a forward pass; with `max_soft_*=16` extra cost is small)
3. If smoke passes: run a 50-step training compare to Phase A's reward curve. Bridge should not destabilize hard-token GRPO; reward should track Phase A or better.

## What's NOT in this implementation (intentionally)

- **Hidden-state SSR.** Out of scope per Phase B spec. Different mechanism.
- **Cross-tokenizer alignment.** We assume same tokenizer + shared embedding matrix.
- **Inference-time bridge.** The bridge is training-only by design. Eval scripts must NOT load it.
- **3-hop or longer bridges.** 3B is two-hop. Longer unrolls are future work.
- **Per-token advantage in the bridge.** Per spec, bridge uses **per-trajectory** scalar advantage.
