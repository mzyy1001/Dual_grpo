"""Soft-token continuous bridge for Dr.MAS solver↔verifier (Phase B / Expr 3B).

Hard-token GRPO is the primary objective. The bridge is a training-only
auxiliary loss that provides a differentiable gradient path across the
solver→verifier→solver loop. Inference is unchanged: pure hard-token rollout.

See dual-grpo/EXPR3_PLAN.md for the design and rationale.
"""

from verl.workers.bridge.soft_token_bridge import (
    SoftTokenBridgeConfig,
    soft_embed_topk,
    compute_bridge_2hop_loss,
    truncate_span,
)

__all__ = [
    "SoftTokenBridgeConfig",
    "soft_embed_topk",
    "compute_bridge_2hop_loss",
    "truncate_span",
]
