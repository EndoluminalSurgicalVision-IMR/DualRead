"""RLVR reward -- correctness-only GRPO.

    R = z + R_fmt

Confidence is elicited by the shared prompt but receives NO reward supervision
(lambda_cal = 0). This is the comparable "correctness-only but confidence-elicited"
baseline.
"""

from __future__ import annotations

from .common import RewardBatch, RewardOutput, compute_calibrated_pair_reward

REWARD_NAME = "rlvr"
LAMBDA_CAL = 0.0
LAMBDA_PAIR = 0.0


def compute_score(batch: RewardBatch, **_ignored) -> RewardOutput:
    return compute_calibrated_pair_reward(
        batch, lambda_cal=LAMBDA_CAL, lambda_pair=LAMBDA_PAIR)
