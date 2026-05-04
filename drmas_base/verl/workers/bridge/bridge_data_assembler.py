"""Cross-agent data assembler for the soft-token bridge.

The Dr.MAS rollout produces a flat DataProto where every event is one
(agent_id, uid, response_tokens, ...) row. The bridge needs per-trajectory
3-tuples (attempt_1, critique_1, attempt_2). This module pairs/pads them.

Pure-tensor function with no verl/ray dependencies — easy to unit-test.

Conventions used by the assembler:
  * The flat batch must carry, per row, a `non_tensor_batch["agent_id"]`
    value that matches the configured solver/verifier names, and a
    `non_tensor_batch["uid"]` (or trajectory id) that's stable across the
    same trajectory's solver/verifier turns.
  * Within a trajectory, the FIRST solver event is attempt_1, the FIRST
    verifier event is critique_1, the SECOND solver event is attempt_2.
    (Dr.MAS appends events in rollout order; this is the upstream guarantee.)
  * Trajectories that were approved at loop_0 (no attempt_2) are SKIPPED —
    the bridge only operates on trajectories that exercised the full 2-hop.

For the smoke pass we use **empty** verifier/solver instruction deltas
(length-0 spans). The bridge math still works; the verifier just sees
[problem || soft_attempt_1 || critique_1] with no chat-template glue
between attempt_1 and critique_1. TODO: capture the actual deltas from
the chat template for paper-faithful behavior.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class BridgeAssemblyResult:
    """Tensors returned by `assemble_bridge_inputs`.

    All ID/mask tensors are LongTensor / FloatTensor of shape (B, T*) padded
    to the per-field max length within the assembled batch.
    `B` is the number of trajectories that completed both hops.
    """
    batch_size: int
    problem_ids: torch.Tensor
    problem_mask: torch.Tensor
    attempt_1_ids: torch.Tensor
    attempt_1_mask: torch.Tensor
    verifier_instr_ids: torch.Tensor
    verifier_instr_mask: torch.Tensor
    critique_1_ids: torch.Tensor
    critique_1_mask: torch.Tensor
    solver_2_instr_ids: torch.Tensor
    solver_2_instr_mask: torch.Tensor
    attempt_2_ids: torch.Tensor
    attempt_2_mask: torch.Tensor
    advantages_traj: torch.Tensor   # (B,) float
    skipped_trajectories: int       # diagnostics: how many didn't complete both hops


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _strip_pad(ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Drop trailing pad positions (mask==0) from a 1-D id tensor."""
    if mask is None:
        return ids
    # find the last 1 in mask
    nonzero = mask.nonzero().flatten()
    if nonzero.numel() == 0:
        return ids[:0]
    return ids[: nonzero[-1].item() + 1]


def _pad_stack(seqs: List[torch.Tensor], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad a list of 1-D LongTensors to a common max length and stack.

    Returns (ids, mask) with shapes (B, T_max).
    """
    if len(seqs) == 0:
        return torch.zeros(0, 0, dtype=torch.long), torch.zeros(0, 0, dtype=torch.long)
    max_len = max(s.size(0) for s in seqs)
    if max_len == 0:
        # All empty; keep a 1-token zero placeholder so downstream ops don't choke.
        max_len = 1
    B = len(seqs)
    ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((B, max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        n = s.size(0)
        if n > 0:
            ids[i, :n] = s
            mask[i, :n] = 1
    return ids, mask


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #


def assemble_bridge_inputs(
    *,
    flat_input_ids: torch.Tensor,           # (N, P_full)  prompt+response concatenated, left-padded
    flat_attention_mask: torch.Tensor,      # (N, P_full)
    flat_responses: torch.Tensor,           # (N, R_max)   response only, right-padded
    flat_response_mask: torch.Tensor,       # (N, R_max)   1 where token is real
    flat_advantages: torch.Tensor,          # (N, R_max)   per-token advantages from GRPO
    flat_agent_ids: List[str],              # length N, e.g. "Solver Agent" / "Verifier Agent"
    flat_uids: List,                        # length N, hashable trajectory ID
    solver_name: str = "Solver Agent",
    verifier_name: str = "Verifier Agent",
    pad_id: int = 0,
    max_problem_tokens: int = 128,          # cap on problem context (last N kept)
    max_response_tokens: int = 128,         # cap on each response span (last N kept)
) -> BridgeAssemblyResult:
    """Pair flat per-event tensors into per-trajectory 2-hop tuples for the bridge.

    Strategy:
      * Group rows by uid. Within each group, pull the first SOLVER row
        (attempt_1, problem prefix), first VERIFIER row (critique_1), and
        second SOLVER row (attempt_2).
      * Drop trajectories that don't have all three.
      * Trajectory advantage = mean of attempt_2's per-token advantages
        (the credited turn under the GRPO objective).
      * verifier_instr / solver_2_instr are emitted as length-0 spans here.
        TODO: extend to capture actual chat-template deltas.

    All inputs/outputs live on CPU; caller is expected to .to(device).
    """
    N = len(flat_agent_ids)
    assert flat_input_ids.size(0) == N == len(flat_uids)

    # Build (problem_ids, response_ids) per row by stripping pads.
    response_lengths = flat_response_mask.sum(dim=-1).tolist()  # how many real response tokens per row

    # Group by uid in original order.
    by_uid: Dict[object, List[int]] = defaultdict(list)
    for i in range(N):
        by_uid[flat_uids[i]].append(i)

    problems: List[torch.Tensor] = []
    attempt_1: List[torch.Tensor] = []
    critique_1: List[torch.Tensor] = []
    attempt_2: List[torch.Tensor] = []
    advantages: List[float] = []
    skipped = 0

    for uid, rows in by_uid.items():
        # Find first solver, first verifier, second solver in this uid's rows.
        solver_rows = [r for r in rows if flat_agent_ids[r] == solver_name]
        verifier_rows = [r for r in rows if flat_agent_ids[r] == verifier_name]
        if len(solver_rows) < 2 or len(verifier_rows) < 1:
            skipped += 1
            continue
        s1, s2 = solver_rows[0], solver_rows[1]
        v1 = verifier_rows[0]

        # Problem ids = the prompt prefix of attempt_1's row, i.e. all input_ids
        # positions that are NOT in the response. The standard verl layout is
        # [LEFT_PAD || prompt || response_right_pad]; the response is the last
        # `R_max` columns. Pull `input_ids[:, :seq_len - R_max]`.
        full_seq = flat_input_ids[s1]
        full_attn = flat_attention_mask[s1]
        R_max = flat_responses.size(1)
        prompt_part_ids = full_seq[: full_seq.size(0) - R_max]
        prompt_part_mask = full_attn[: full_attn.size(0) - R_max]
        # Strip the LEFT pad; in verl, prompts are left-padded so trim leading 0s.
        nonzero = prompt_part_mask.nonzero().flatten()
        if nonzero.numel() == 0:
            problem = prompt_part_ids[:0]
        else:
            start = int(nonzero[0])
            problem = prompt_part_ids[start:]
        # Truncate problem to last `max_problem_tokens` to keep autograd
        # memory bounded inside the bridge replay forward.
        if problem.size(0) > max_problem_tokens:
            problem = problem[-max_problem_tokens:]

        a1 = flat_responses[s1, : int(response_lengths[s1])]
        c1 = flat_responses[v1, : int(response_lengths[v1])]
        a2 = flat_responses[s2, : int(response_lengths[s2])]
        # Truncate each response span to last `max_response_tokens`. The
        # final-answer / verdict typically lives at the end, so back-truncation
        # preserves what matters. Keeps bridge autograd memory bounded.
        if a1.size(0) > max_response_tokens:
            a1 = a1[-max_response_tokens:]
        if c1.size(0) > max_response_tokens:
            c1 = c1[-max_response_tokens:]
        if a2.size(0) > max_response_tokens:
            a2 = a2[-max_response_tokens:]

        # Per-trajectory advantage: mean of attempt_2 advantages over real tokens.
        a2_mask = flat_response_mask[s2]
        a2_adv = flat_advantages[s2]
        denom = float(a2_mask.sum().clamp_min(1).item())
        traj_adv = float((a2_adv * a2_mask).sum().item()) / denom

        problems.append(problem)
        attempt_1.append(a1)
        critique_1.append(c1)
        attempt_2.append(a2)
        advantages.append(traj_adv)

    # Pad+stack each field.
    p_ids, p_mask = _pad_stack(problems, pad_id)
    a1_ids, a1_mask = _pad_stack(attempt_1, pad_id)
    c1_ids, c1_mask = _pad_stack(critique_1, pad_id)
    a2_ids, a2_mask = _pad_stack(attempt_2, pad_id)
    # Empty-span instruction deltas (smoke shortcut — TODO: chat-template capture).
    B = len(problems)
    empty_ids = torch.full((B, 1), pad_id, dtype=torch.long)
    empty_mask = torch.zeros((B, 1), dtype=torch.long)

    advantages_t = torch.tensor(advantages, dtype=torch.float32)

    return BridgeAssemblyResult(
        batch_size=B,
        problem_ids=p_ids,
        problem_mask=p_mask,
        attempt_1_ids=a1_ids,
        attempt_1_mask=a1_mask,
        verifier_instr_ids=empty_ids,
        verifier_instr_mask=empty_mask,
        critique_1_ids=c1_ids,
        critique_1_mask=c1_mask,
        solver_2_instr_ids=empty_ids.clone(),
        solver_2_instr_mask=empty_mask.clone(),
        attempt_2_ids=a2_ids,
        attempt_2_mask=a2_mask,
        advantages_traj=advantages_t,
        skipped_trajectories=skipped,
    )
