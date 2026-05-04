"""Unit test for the bridge data assembler. Synthetic tensors; runs in <1s."""
from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bridge_data_assembler as asm  # type: ignore


P_PROMPT_MAX = 16  # constant prompt-budget for synthetic rows


def make_row(prompt_real: int, R_max: int, resp_real: int, resp_pad_id=0):
    """Build a synthetic row in verl convention: left-padded prompt + right-padded response.

    Returns (input_ids[P_PROMPT_MAX+R_max], attention_mask, responses[R_max], response_mask, advantage[R_max]).
    """
    prompt_left_pad = P_PROMPT_MAX - prompt_real
    assert prompt_left_pad >= 0
    P_full = P_PROMPT_MAX
    input_ids = torch.zeros(P_full + R_max, dtype=torch.long)
    attn = torch.zeros(P_full + R_max, dtype=torch.long)
    input_ids[prompt_left_pad : prompt_left_pad + prompt_real] = torch.arange(1, prompt_real + 1)
    attn[prompt_left_pad : prompt_left_pad + prompt_real] = 1
    responses = torch.zeros(R_max, dtype=torch.long)
    response_mask = torch.zeros(R_max, dtype=torch.long)
    if resp_real > 0:
        responses[:resp_real] = torch.arange(100, 100 + resp_real)
        response_mask[:resp_real] = 1
        input_ids[P_full : P_full + resp_real] = responses[:resp_real]
        attn[P_full : P_full + resp_real] = 1
    advantage = torch.full((R_max,), 0.5, dtype=torch.float32) * response_mask
    return input_ids, attn, responses, response_mask, advantage


def test_full_2hop_pairing():
    R_max = 6
    # Trajectory uid=42: solver + verifier + solver (all 3 events, completes 2-hop)
    s1 = make_row(prompt_real=4, R_max=R_max, resp_real=4)
    v1 = make_row(prompt_real=8, R_max=R_max, resp_real=3)
    s2 = make_row(prompt_real=12, R_max=R_max, resp_real=5)
    # Trajectory uid=99: solver + verifier only (approved early, no attempt_2)
    s_only = make_row(prompt_real=4, R_max=R_max, resp_real=2)
    v_only = make_row(prompt_real=6, R_max=R_max, resp_real=1)

    rows = [s1, v1, s2, s_only, v_only]
    input_ids = torch.stack([r[0] for r in rows])
    attn = torch.stack([r[1] for r in rows])
    responses = torch.stack([r[2] for r in rows])
    resp_mask = torch.stack([r[3] for r in rows])
    advs = torch.stack([r[4] for r in rows])
    agent_ids = ["Solver Agent", "Verifier Agent", "Solver Agent",
                 "Solver Agent", "Verifier Agent"]
    uids = [42, 42, 42, 99, 99]

    out = asm.assemble_bridge_inputs(
        flat_input_ids=input_ids, flat_attention_mask=attn,
        flat_responses=responses, flat_response_mask=resp_mask,
        flat_advantages=advs,
        flat_agent_ids=agent_ids, flat_uids=uids,
    )

    # uid=99 should be skipped (only 1 solver, but bridge needs 2)
    assert out.batch_size == 1, out.batch_size
    assert out.skipped_trajectories == 1, out.skipped_trajectories

    # problem from s1 should be [1,2,3,4] (the prompt_real values)
    assert out.problem_ids[0, :4].tolist() == [1, 2, 3, 4]
    # attempt_1 from s1 should be [100,101,102,103]
    assert out.attempt_1_ids[0, :4].tolist() == [100, 101, 102, 103]
    # critique_1 from v1 should be [100,101,102]
    assert out.critique_1_ids[0, :3].tolist() == [100, 101, 102]
    # attempt_2 from s2 should be [100,101,102,103,104]
    assert out.attempt_2_ids[0, :5].tolist() == [100, 101, 102, 103, 104]
    # masks: lengths 4, 4, 3, 5
    assert out.problem_mask[0].sum().item() == 4
    assert out.attempt_1_mask[0].sum().item() == 4
    assert out.critique_1_mask[0].sum().item() == 3
    assert out.attempt_2_mask[0].sum().item() == 5
    # advantage = mean of s2 per-token advs over real tokens = 0.5
    assert abs(out.advantages_traj[0].item() - 0.5) < 1e-6
    # instruction deltas are length-0 (smoke shortcut)
    assert out.verifier_instr_mask.sum().item() == 0
    assert out.solver_2_instr_mask.sum().item() == 0
    print("test_full_2hop_pairing: OK")


def test_all_skipped():
    R_max = 4
    s1 = make_row(3, R_max, 2)
    rows = [s1]
    out = asm.assemble_bridge_inputs(
        flat_input_ids=torch.stack([r[0] for r in rows]),
        flat_attention_mask=torch.stack([r[1] for r in rows]),
        flat_responses=torch.stack([r[2] for r in rows]),
        flat_response_mask=torch.stack([r[3] for r in rows]),
        flat_advantages=torch.stack([r[4] for r in rows]),
        flat_agent_ids=["Solver Agent"],
        flat_uids=[7],
    )
    assert out.batch_size == 0
    assert out.skipped_trajectories == 1
    print("test_all_skipped: OK")


def test_two_complete_trajectories():
    R_max = 5
    rows = []
    for uid in [1, 2]:
        rows.append(make_row(3, R_max, 3))   # s1
        rows.append(make_row(5, R_max, 2))   # v1
        rows.append(make_row(6, R_max, 4))   # s2
    aids = ["Solver Agent", "Verifier Agent", "Solver Agent"] * 2
    uids = [1, 1, 1, 2, 2, 2]
    out = asm.assemble_bridge_inputs(
        flat_input_ids=torch.stack([r[0] for r in rows]),
        flat_attention_mask=torch.stack([r[1] for r in rows]),
        flat_responses=torch.stack([r[2] for r in rows]),
        flat_response_mask=torch.stack([r[3] for r in rows]),
        flat_advantages=torch.stack([r[4] for r in rows]),
        flat_agent_ids=aids, flat_uids=uids,
    )
    assert out.batch_size == 2
    assert out.skipped_trajectories == 0
    # padding to common max-len: attempt_2 length is 4 for both => mask sums == 4
    assert out.attempt_2_mask.sum(dim=-1).tolist() == [4, 4]
    print("test_two_complete_trajectories: OK")


if __name__ == "__main__":
    test_full_2hop_pairing()
    test_all_skipped()
    test_two_complete_trajectories()
    print("\nAll assembler tests passed.")
