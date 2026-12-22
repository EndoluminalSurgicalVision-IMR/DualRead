"""RAC-adapted reward -- within-prompt ranking + clean-corrupted pair.

Source of truth: Stellaris167/RAC @ bbf4bcca... The two shaping terms below are a
direct, parity-checked port of that upstream's
``verl/trainer/reward_fn/reward_shaping.py``
(``_ranking_bonus`` and ``_apply_pairwise_penalty``); only the base reward, grader,
prompt, optimizer and exposure are swapped for the common medical-VQA setting, so
the main row is named **RAC-adapted**, never "RAC reproduced".

Base reward (common): ``R_base = z + R_fmt``.
Frozen shaping coefficients:
    rank_reward_coef   = 0.2   rank_reward_margin = 0.05
    corr_reward_coef   = 0.3   corr_reward_margin = 0.05   corr_reward_alpha = 0.1
    length reward      = 0.0

Confidence sentinel: RAC skips rollouts with ``conf < 0``. Under the shared parser
we map an *invalid* confidence to the sentinel ``-1`` for ranking purposes (its
format penalty is already in ``R_base``); a valid confidence is ``c in [0,1]``.

Every original QA is seen as a clean AND a corrupted view, so RAC's forward /
rollout count is ~2x a clean-only method -- a constitutive cost that is reported
separately, never disguised as equal compute.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REWARD_NAME = "rac_adapted"
RANK_REWARD_COEF = 0.2
RANK_REWARD_MARGIN = 0.05
CORR_REWARD_COEF = 0.3
CORR_REWARD_MARGIN = 0.05
CORR_REWARD_ALPHA = 0.1
LENGTH_REWARD_COEF = 0.0


def ranking_bonus(accs: np.ndarray, confs: np.ndarray, groups: list[list[int]],
                  margin: float) -> np.ndarray:
    """Within-prompt confidence ranking hinge (RAC ``_ranking_bonus``)."""
    bonus = np.zeros_like(accs, dtype=np.float64)
    for indices in groups:
        if len(indices) <= 1:
            continue
        group_acc, group_conf = accs[indices], confs[indices]
        for local_i, global_i in enumerate(indices):
            if group_conf[local_i] < 0:
                continue
            loss_sum, count = 0.0, 0
            for local_j in range(len(indices)):
                if local_i == local_j or group_conf[local_j] < 0:
                    continue
                delta_score = group_acc[local_i] - group_acc[local_j]
                if abs(delta_score) < 1e-8:
                    continue
                sign = 1.0 if delta_score > 0 else -1.0
                loss_sum += max(0.0, -sign * (group_conf[local_i] - group_conf[local_j]) + margin)
                count += 1
            if count:
                bonus[global_i] = -(loss_sum / count)
    return bonus


def pairwise_penalty(bonus: np.ndarray, diffs: list, accs: np.ndarray, confs: np.ndarray,
                     corr_levels: np.ndarray, clean_indices, noisy_indices,
                     margin: float, alpha: float) -> int:
    """Clean-corrupted confidence attenuation (RAC ``_apply_pairwise_penalty``).

    Only active when the clean rollout is correct (``acc[clean] > 0.5``)."""
    pair_count = 0
    pair_len = min(len(clean_indices), len(noisy_indices))
    for offset in range(pair_len):
        clean_idx = int(clean_indices[offset])
        noisy_idx = int(noisy_indices[offset])
        if accs[clean_idx] <= 0.5 or confs[clean_idx] < 0 or confs[noisy_idx] < 0:
            continue
        delta = margin + alpha * corr_levels[noisy_idx]
        pair_loss = max(0.0, confs[noisy_idx] - confs[clean_idx] + delta)
        phi = (confs[clean_idx] - confs[noisy_idx]) - pair_loss
        bonus[clean_idx] += phi
        bonus[noisy_idx] -= phi
        diffs.append(confs[clean_idx] - confs[noisy_idx])
        pair_count += 1
    return pair_count


@dataclass
class RACShapingOutput:
    shaped_reward: np.ndarray
    rank_bonus: np.ndarray
    pair_bonus: np.ndarray
    pair_count: int
    clean_minus_noisy_conf: float
    diagnostics: dict


def apply_rac_shaping(
    base_reward: np.ndarray,          # R_base = z + R_fmt, length n (clean+noisy)
    accs: np.ndarray,                 # z per rollout
    confs: np.ndarray,                # c in [0,1], or -1 for invalid confidence
    groups: list[list[int]],          # rollout index groups per prompt (for ranking)
    pair_ids: np.ndarray,             # clean/noisy linkage id; <0 = no pair
    is_noisy: np.ndarray,             # 1.0 for corrupted rollout, else 0.0
    corr_levels: np.ndarray,          # corruption severity per rollout
    *,
    rank_coef: float = RANK_REWARD_COEF,
    rank_margin: float = RANK_REWARD_MARGIN,
    corr_coef: float = CORR_REWARD_COEF,
    corr_margin: float = CORR_REWARD_MARGIN,
    corr_alpha: float = CORR_REWARD_ALPHA,
) -> RACShapingOutput:
    n = len(base_reward)
    rank_b = ranking_bonus(accs, confs, groups, rank_margin) if rank_coef else np.zeros(n)

    pair_b = np.zeros(n)
    pair_count, cmn_conf = 0, 0.0
    if corr_coef:
        diffs: list = []
        for pid in np.unique(pair_ids):
            if pid < 0:
                continue
            idx = np.where(pair_ids == pid)[0]
            clean_idx = idx[is_noisy[idx] < 0.5]
            noisy_idx = idx[is_noisy[idx] >= 0.5]
            if len(clean_idx) == 0 or len(noisy_idx) == 0:
                continue
            pair_count += pairwise_penalty(pair_b, diffs, accs, confs, corr_levels,
                                           clean_idx, noisy_idx, corr_margin, corr_alpha)
        cmn_conf = float(np.mean(diffs)) if diffs else 0.0

    shaped = base_reward + rank_coef * rank_b + corr_coef * pair_b
    diagnostics = {
        "reward_name": REWARD_NAME,
        "rank_bonus_mean": float(rank_b.mean()) if n else 0.0,
        "pair_bonus_mean": float(pair_b.mean()) if n else 0.0,
        "pair_count": pair_count,
        "clean_minus_noisy_conf": cmn_conf,
    }
    return RACShapingOutput(shaped, rank_b, pair_b, pair_count, cmn_conf, diagnostics)
