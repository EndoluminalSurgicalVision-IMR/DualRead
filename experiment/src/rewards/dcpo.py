"""calibration-DCPO reward -- decoupled reasoning/confidence credit.

Source of truth: icip-cas/DCPO @ 86922424... (NOT lime-RL Dynamic-Clipping DCPO).
Ported mechanism (Track B):

  1. reasoning/answer tokens (before the confidence block) receive the *accuracy*
     advantage; the confidence block receives the *calibration* advantage.
  2. For the G rollouts of one prompt:
         z_bar    = mean_g(z_g)
         target_g = gamma * z_g + (1 - gamma) * z_bar           (gamma = 0.5)
         R_conf_g = -calibration_coef * (c_g - target_g)^2      (coef  = 0.5)
  3. accuracy rewards and confidence rewards are EACH prompt-wise mean/std
     normalized into two advantage streams.
  4. the two advantages are spliced back by token boundary.
  5. invalid format uses the shared rule (R_fmt); correct_v2 replaces the
     official math grader.

This module produces the two *reward* streams and the two prompt-normalized
*advantage* streams. Splicing them at the confidence-block token boundary is done
by the trainer adapter (src/trainers), which owns tokenization; the boundary
offsets must match the ones used in the DCPO parity test (error < 1e-6 against the
pinned upstream checkout; see docs/third-party.md).

Official optimizer knobs kept for the faithful-adapted main run: asymmetric clip
0.2/0.28 and KL 1e-3. These live in the config, not here.
"""

from __future__ import annotations

from dataclasses import dataclass

from .common import RewardBatch, grade_batch, _mean

REWARD_NAME = "dcpo"
GROUP_TARGET_GAMMA = 0.5
CALIBRATION_COEF = 0.5
NORM_EPS = 1e-6


@dataclass
class DCPOOutput:
    acc_reward: list[list[float]]     # z + R_fmt  (pre-confidence tokens)
    conf_reward: list[list[float]]    # -coef*(c - target)^2 (confidence tokens)
    acc_adv: list[list[float]]        # prompt-wise normalized accuracy advantage
    conf_adv: list[list[float]]       # prompt-wise normalized calibration advantage
    graded: list
    diagnostics: dict


def confidence_token_boundary(response: str, tokenizer, conf_tag: str = "<confidence>") -> int | None:
    """Token index where the calibration advantage begins (DCPO segmented credit).

    Direct port of icip-cas/DCPO ``token_reward_func`` char->token mapping
    (that upstream's ``verl/workers/reward_manager/hybrid.py`` L28-60): find the confidence block's char position, then walk the encoded
    response decoding token-by-token until the accumulated char length reaches it,
    and return ``max(idx-1, 0)`` (hybrid.py L141). Tokens < boundary receive the
    accuracy advantage; tokens >= boundary receive the calibration advantage.

    Mechanism-faithful, NOT byte-identical: the official code keys on the literal
    ``CONFIDENCE:``; under our shared output contract DCPO emits ``<confidence>``
, so we key on that tag. The char->token algorithm is unchanged.
    """
    char_pos = response.find(conf_tag)
    if char_pos < 0:
        return None
    ids = tokenizer.encode(response, add_special_tokens=False)
    cum = 0
    for idx, tid in enumerate(ids):
        cum += len(tokenizer.decode([tid]))
        if cum >= char_pos:
            return max(idx - 1, 0)
    return max(len(ids) - 1, 0)


def _normalize_prompt(row: list[float], eps: float = NORM_EPS) -> list[float]:
    """Group normalization, numerically identical to upstream ``_grpo_normalize``
    (icip-cas/DCPO verl/trainer/ppo/core_algos.py).

    Parity fix (2026-07-21), pinned by tests/test_dcpo_parity.py:
      * upstream uses ``torch.std()``, i.e. the SAMPLE std (ddof=1, /(n-1)). Using the
        population std (ddof=0) scaled every DCPO advantage by sqrt(n/(n-1)) = 1.069 at
        G=8 -- a systematic ~7% divergence, not roundoff.
      * upstream maps a singleton group to mean=0, std=1, i.e. an UNCENTERED advantage
        (score/(1+eps)); returning 0.0 there was also a divergence.
      * all-equal groups agree either way: (x-m)=0 so the result is 0.
    """
    n = len(row)
    if n == 1:
        return [row[0] / (1.0 + eps)]
    m = _mean(row)
    var = sum((x - m) ** 2 for x in row) / (n - 1)   # ddof=1, matches torch.std()
    std = var ** 0.5
    return [(x - m) / (std + eps) for x in row]


def compute_score(
    batch: RewardBatch,
    *,
    group_target_gamma: float = GROUP_TARGET_GAMMA,
    calibration_coef: float = CALIBRATION_COEF,
    **_ignored,
) -> DCPOOutput:
    graded = grade_batch(batch)
    acc_reward, conf_reward = [], []
    for row in graded:
        z = [g.z for g in row]
        c = [g.c for g in row]
        fmt = [g.fmt for g in row]
        z_bar = _mean(z)
        acc_reward.append([z[k] + fmt[k] for k in range(len(row))])
        targets = [group_target_gamma * z[k] + (1.0 - group_target_gamma) * z_bar
                   for k in range(len(row))]
        conf_reward.append([-calibration_coef * (c[k] - targets[k]) ** 2
                            for k in range(len(row))])

    acc_adv = [_normalize_prompt(r) for r in acc_reward]
    conf_adv = [_normalize_prompt(r) for r in conf_reward]

    diagnostics = {
        "reward_name": REWARD_NAME,
        "acc_reward_mean": _mean([v for r in acc_reward for v in r]),
        "conf_reward_mean": _mean([v for r in conf_reward for v in r]),
        "gamma": group_target_gamma,
        "calibration_coef": calibration_coef,
    }
    return DCPOOutput(acc_reward, conf_reward, acc_adv, conf_adv, graded, diagnostics)
