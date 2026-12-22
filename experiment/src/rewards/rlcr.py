"""RLCR reward -- correctness + pointwise Brier.

    R = z - (c - z)^2 + R_fmt      (lambda_cal = 1.0)

``lambda_cal`` is fixed at 1.0 for consistency with the official method: the official
RLCR uses an equal-weight accuracy + (1-Brier) combination, i.e. accuracy:Brier
= 1:1 under prompt-wise normalization. PAIR shares this exact pointwise weight.
"""

from __future__ import annotations

from .common import RewardBatch, RewardOutput, compute_calibrated_pair_reward

REWARD_NAME = "rlcr"
LAMBDA_CAL = 1.0
LAMBDA_PAIR = 0.0


def compute_score(batch: RewardBatch, **_ignored) -> RewardOutput:
    return compute_calibrated_pair_reward(
        batch, lambda_cal=LAMBDA_CAL, lambda_pair=LAMBDA_PAIR)
