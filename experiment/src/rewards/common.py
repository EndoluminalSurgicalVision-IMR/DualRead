"""Shared reward data model and primitives.

All Track-A rewards (RLVR, RLCR, PAIR) are parameterizations of a *single* code
path, :func:`compute_calibrated_pair_reward`, so PAIR at ``lambda_pair == 0`` is
element-wise identical to RLCR by construction, and RLCR at ``lambda_cal == 0``
is element-wise identical to RLVR (Phase -1 parity requirement).

The reward layer is backbone-agnostic: it consumes a :class:`RewardBatch`
(prompts x G completions, plus optional PAIR active edges) and returns a
:class:`RewardOutput` (per-(i,g) scalar reward + component tensors + diagnostics).
The verl adapter in ``src/trainers`` converts the backbone's DataProto to/from
these structures.  Nothing here needs a GPU, so every reward is unit-testable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from ..data.correct_v2 import canonicalize, correct_v2
from ..data.parser import parse_output

# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GradedRollout:
    """One completion parsed + graded under the shared contract."""

    text: str
    answer: str | None       # raw parsed answer
    answer_canon: str        # canonicalize(answer) -- also the pair-identity key
    c: float                 # confidence for reward (invalid confidence -> 1.0)
    z: int                   # correct_v2 in {0,1}
    fmt: int                 # R_fmt in {0, -1}
    answer_valid: bool
    confidence_valid: bool


@dataclass
class PromptGroup:
    """A prompt and its G sampled completions."""

    qa_id: str
    gold: str
    answer_type: str
    completions: Sequence[str]


@dataclass
class RewardBatch:
    """One reward-scoring unit: prompt groups + optional PAIR active edges.

    ``active_edges`` are (i, j) index pairs into ``groups`` and are ignored by
    every non-paired-edge method.  The pair-aware batch plan
    guarantees the edges are disjoint (each prompt appears in at most one edge).
    """

    groups: list[PromptGroup]
    active_edges: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class RewardOutput:
    rewards: list[list[float]]                 # [i][g] final scalar reward
    r_acc: list[list[float]]
    r_cal: list[list[float]]
    r_pair: list[list[float]]
    r_fmt: list[list[float]]
    graded: list[list[GradedRollout]]
    diagnostics: dict


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #

CONF_CLIP_EPS = 0.01


def s_logit(c: float, eps: float = CONF_CLIP_EPS) -> float:
    """s(c) = log( clip(c,eps,1-eps) / (1 - clip(c,eps,1-eps)) )."""
    cc = min(max(c, eps), 1.0 - eps)
    return math.log(cc / (1.0 - cc))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def kappa(z_ig: int, z_jh: int, c_ig: float, c_jh: float, T: float = 1.0,
          eps: float = CONF_CLIP_EPS) -> float:
    """kappa = sigmoid( [(z_ig - z_jh)(s(c_ig) - s(c_jh))] / T ) - 1/2.

    Properties pinned by unit tests (PAIR unit tests):
      * equal confidence -> kappa == 0 (s difference is 0);
      * correct side more confident -> kappa > 0;
      * swapping the two sides leaves kappa unchanged (the product is symmetric).
    """
    margin = (z_ig - z_jh) * (s_logit(c_ig, eps) - s_logit(c_jh, eps)) / T
    return sigmoid(margin) - 0.5


# --------------------------------------------------------------------------- #
# Grading
# --------------------------------------------------------------------------- #


def grade_rollout(text: str, gold: str, answer_type: str) -> GradedRollout:
    """Parse + grade one completion."""
    p = parse_output(text)
    c = p.confidence_for_reward()               # invalid confidence -> 1.0
    z = correct_v2(p.answer, gold, answer_type) if p.answer_valid else 0
    fmt = 0 if p.format_valid else -1
    return GradedRollout(
        text=text,
        answer=p.answer,
        answer_canon=canonicalize(p.answer, answer_type) if p.answer_valid else "",
        c=c,
        z=z,
        fmt=fmt,
        answer_valid=p.answer_valid,
        confidence_valid=p.confidence_valid,
    )


def grade_batch(batch: RewardBatch) -> list[list[GradedRollout]]:
    return [
        [grade_rollout(o, g.gold, g.answer_type) for o in g.completions]
        for g in batch.groups
    ]


# --------------------------------------------------------------------------- #
# The single Track-A reward path
# --------------------------------------------------------------------------- #


def compute_calibrated_pair_reward(
    batch: RewardBatch,
    *,
    lambda_cal: float,
    lambda_pair: float,
    pair_temperature: float = 1.0,
    conf_clip_eps: float = CONF_CLIP_EPS,
    min_partners: int = 2,
    strict_same_generated_answer: bool = True,
    graded: list[list[GradedRollout]] | None = None,
) -> RewardOutput:
    """Compute ``R = z - lambda_cal*(c-z)^2 + lambda_pair*R_pair + R_fmt``.

    * RLVR  = (lambda_cal=0, lambda_pair=0)
    * RLCR  = (lambda_cal=1, lambda_pair=0)
    * PAIR  = (lambda_cal=1, lambda_pair=0.5, active_edges != [])

    ``R_pair`` is formed as follows: for each active edge and
    each rollout, average ``kappa`` over eligible partner rollouts
    ``Omega = {h : z differs AND canon(answer) matches}``; require at least
    ``min_partners``; retain 0 (not drop) for inactive rollouts.
    """
    if graded is None:
        graded = grade_batch(batch)

    n = len(batch.groups)
    G = len(batch.groups[0].completions) if n else 0

    r_acc = [[float(graded[i][g].z) for g in range(len(graded[i]))] for i in range(n)]
    r_cal = [[-((graded[i][g].c - graded[i][g].z) ** 2) for g in range(len(graded[i]))] for i in range(n)]
    r_fmt = [[float(graded[i][g].fmt) for g in range(len(graded[i]))] for i in range(n)]
    r_pair = [[0.0 for _ in range(len(graded[i]))] for i in range(n)]

    omega_sizes: list[int] = []
    active_rollouts = 0
    total_edge_rollouts = 0

    if lambda_pair != 0.0:
        for (i, j) in batch.active_edges:
            gi, gj = graded[i], graded[j]
            r_pair[i], si = _edge_pair_side(
                gi, gj, pair_temperature, conf_clip_eps, min_partners,
                strict_same_generated_answer, omega_sizes)
            r_pair[j], sj = _edge_pair_side(
                gj, gi, pair_temperature, conf_clip_eps, min_partners,
                strict_same_generated_answer, omega_sizes)
            active_rollouts += si + sj
            total_edge_rollouts += len(gi) + len(gj)

    rewards = [
        [
            r_acc[i][g]
            + lambda_cal * r_cal[i][g]
            + lambda_pair * r_pair[i][g]
            + r_fmt[i][g]
            for g in range(len(graded[i]))
        ]
        for i in range(n)
    ]

    diagnostics = _diagnostics(graded, r_acc, r_cal, r_pair, r_fmt,
                               omega_sizes, active_rollouts, total_edge_rollouts,
                               n_active_edges=len(batch.active_edges) if lambda_pair else 0)

    return RewardOutput(rewards, r_acc, r_cal, r_pair, r_fmt, graded, diagnostics)


def _edge_pair_side(this_side: list[GradedRollout], other_side: list[GradedRollout],
                    T: float, eps: float, min_partners: int,
                    strict_same_answer: bool, omega_sizes: list[int]) -> tuple[list[float], int]:
    """Compute R_pair for every rollout on ``this_side`` w.r.t. ``other_side``."""
    out = [0.0] * len(this_side)
    active = 0
    for g, rg in enumerate(this_side):
        omega = []
        for h, rh in enumerate(other_side):
            same_answer = (rg.answer_canon == rh.answer_canon and rg.answer_canon != "") \
                if strict_same_answer else True
            if rg.z != rh.z and same_answer:
                omega.append(rh)
        omega_sizes.append(len(omega))
        if len(omega) >= min_partners:
            out[g] = sum(kappa(rg.z, rh.z, rg.c, rh.c, T, eps) for rh in omega) / len(omega)
            active += 1
    return out, active


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _var(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / len(xs)


def _diagnostics(graded, r_acc, r_cal, r_pair, r_fmt, omega_sizes,
                 active_rollouts, total_edge_rollouts, n_active_edges) -> dict:
    flat_z = [g.z for row in graded for g in row]
    flat_c = [g.c for row in graded for g in row]
    invalid_fmt = [1 for row in graded for g in row if g.fmt != 0]
    n_roll = max(1, len(flat_z))

    def flat(t):
        return [v for row in t for v in row]

    diag = {
        "n_prompts": len(graded),
        "n_rollouts": len(flat_z),
        "accuracy_mean": _mean(flat_z),
        "confidence_mean": _mean(flat_c),
        "confidence_var": _var(flat_c),
        "invalid_format_rate": len(invalid_fmt) / n_roll,
        "r_acc_mean": _mean(flat(r_acc)), "r_acc_var": _var(flat(r_acc)),
        "r_cal_mean": _mean(flat(r_cal)), "r_cal_var": _var(flat(r_cal)),
        "r_pair_mean": _mean(flat(r_pair)), "r_pair_var": _var(flat(r_pair)),
        "r_fmt_mean": _mean(flat(r_fmt)),
        "n_active_edges": n_active_edges,
    }
    if omega_sizes:
        srt = sorted(omega_sizes)
        diag.update({
            "omega_mean": _mean(omega_sizes),
            "omega_median": srt[len(srt) // 2],
            "omega_p10": srt[max(0, int(0.10 * (len(srt) - 1)))],
            "omega_p90": srt[int(0.90 * (len(srt) - 1))],
            "pair_active_rate": active_rollouts / total_edge_rollouts if total_edge_rollouts else 0.0,
            "pair_inactive_fraction": 1.0 - (active_rollouts / total_edge_rollouts) if total_edge_rollouts else 1.0,
        })
    return diag
