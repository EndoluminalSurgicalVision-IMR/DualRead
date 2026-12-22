"""paired-edge GRPO reward -- RLCR pointwise term + centered strict pair term.

    R_ig = z_ig - (c_ig - z_ig)^2 + lambda_pair * R_pair_ig + R_fmt_ig

Frozen main settings:
    lambda_cal              = 1.0
    lambda_pair             = 0.5
    pair_temperature T      = 1.0
    conf clip epsilon       = 0.01
    minimum eligible partners = 2
    strict_same_generated_answer = True

An edge (i,j) rollout pair is active only when ``z_ig != z_jh`` AND
``canon(answer_ig) == canon(answer_jh)``; partner outputs / rewards are all
stop-gradient (enforced in the trainer). PAIR adds NO extra model forward.

INVARIANT: at ``lambda_pair == 0`` this must be element-wise identical to RLCR
(``tests/test_rewards.py``), because it calls the identical shared code path.

Ablation hooks used by Phase-4 controls:
  * correctness-offset only  -> lambda_pair = 0 with an added correctness offset
    (implemented as its own ablation config; here just set lambda_pair small);
  * remove-same-generated-answer -> strict_same_generated_answer = False.
"""

from __future__ import annotations

from .common import (
    CONF_CLIP_EPS,
    RewardBatch,
    RewardOutput,
    compute_calibrated_pair_reward,
)

REWARD_NAME = "paired_edge_reward"
LAMBDA_CAL = 1.0
LAMBDA_PAIR = 0.5
PAIRED_TEMPERATURE = 1.0
MIN_PARTNERS = 2
STRICT_SAME_GENERATED_ANSWER = True


def compute_score(
    batch: RewardBatch,
    *,
    lambda_cal: float = LAMBDA_CAL,
    lambda_pair: float = LAMBDA_PAIR,
    pair_temperature: float = PAIRED_TEMPERATURE,
    conf_clip_eps: float = CONF_CLIP_EPS,
    min_partners: int = MIN_PARTNERS,
    strict_same_generated_answer: bool = STRICT_SAME_GENERATED_ANSWER,
    **_ignored,
) -> RewardOutput:
    return compute_calibrated_pair_reward(
        batch,
        lambda_cal=lambda_cal,
        lambda_pair=lambda_pair,
        pair_temperature=pair_temperature,
        conf_clip_eps=conf_clip_eps,
        min_partners=min_partners,
        strict_same_generated_answer=strict_same_generated_answer,
    )
