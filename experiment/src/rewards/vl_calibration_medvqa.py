"""VL-Calibration reward, ported to medical VQA (Track B).

Source of truth: Mr-Loevan/VL-Calibration @ d38e1586... Native mechanism kept:
dual (vision/reasoning) confidence, holistic harmonic aggregation (frozen), token
shaping, and the batchwise clean/augmented visual soft label
``sigmoid(zscore(log(reverse-KL) - log(vision-entropy)))``.

Frozen scalar reward component weights:

    accuracy                     1.0
    holistic Brier               2.0   ->  -2.0 * (c_holistic - z)^2
    format                       0.4   ->   0.4 * R_fmt
    vision confidence calibration 0.4  ->  -0.4 * (c_vision - soft_label)^2
    vision entropy direct term   0.0
    vision KL direct term        0.0

``c_holistic`` uses the frozen harmonic aggregation of the native 0..10 dual
confidences (src/data/parser.harmonic_confidence); ``c_vision = vision_conf/10``.

NOT scalar reward -- handled by the trainer adapter as optimization-side hooks:
  * token shaping (weight range 0.9-1.1, use_on_perception=True),
  * clean/augmented vision-KL (compute_vision_kl=True), which is the extra visual
    forward whose FLOPs/GPU-hours are metered and reported separately.
Faithful-adapted main run keeps native policy KL = 1e-4 (config).

PARITY: native output format CONFIRMED against
third_party/vl_calibration/examples/reward_function/decouple.py (\\boxed{answer} +
nested <confidence><vision_confidence>/<reasoning_confidence></confidence>, floats
0..10, harmonic aggregation). The remaining VL-specific wiring to verify at
integration is the token-shaping mask + vision-KL forward (trainer side).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

from ..data.correct_v2 import correct_v2
from ..data.parser import parse_vl_native
from .common import RewardBatch, _mean

REWARD_NAME = "vl_calibration"

W_ACCURACY = 1.0
W_HOLISTIC_BRIER = 2.0
W_FORMAT = 0.4
W_VISION_CONF_CAL = 0.4
W_VISION_ENTROPY = 0.0
W_VISION_KL = 0.0


@dataclass
class VLOutput:
    rewards: list[list[float]]
    graded: list[list[dict]]
    diagnostics: dict


_ADAPTED_FORMAT = re.compile(
    r"<vision>.*?</vision>.*?<reasoning>.*?</reasoning>.*?"
    r"<answer>.*?</answer>.*?<analysis>.*?</analysis>.*?"
    r"<confidence>.*?<vision_confidence>.*?</vision_confidence>.*?"
    r"<reasoning_confidence>.*?</reasoning_confidence>.*?</confidence>",
    re.DOTALL | re.IGNORECASE,
)


def calculate_batch_soft_labels(
    entropy_values: list[float | None],
    kl_values: list[float | None],
) -> list[float | None]:
    """Port of upstream ``calculate_batch_soft_labels(metric_type='combined')``.

    Only rows for which both visual statistics exist participate in the batch
    z-score.  This is the supervision object in VL-Calibration; replacing it by
    correctness ``z`` changes the method and is therefore forbidden.
    """

    if len(entropy_values) != len(kl_values):
        raise ValueError("entropy/KL batch length mismatch")
    result: list[float | None] = [None] * len(entropy_values)
    valid = [
        index
        for index, (entropy, kl) in enumerate(zip(entropy_values, kl_values))
        if entropy is not None and kl is not None
    ]
    if not valid:
        return result
    epsilon = 1e-8
    values = [
        math.log(float(kl_values[index]) + epsilon)
        - math.log(float(entropy_values[index]) + epsilon)
        for index in valid
    ]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    std = math.sqrt(variance)
    normalized = [0.0] * len(values) if std < 1e-6 else [
        (value - mean) / std for value in values
    ]
    for index, value in zip(valid, normalized):
        result[index] = 1.0 / (1.0 + math.exp(-value))
    return result


def _score_one(
    text: str,
    gold: str,
    answer_type: str,
    *,
    soft_label: float | None = None,
    vision_entropy: float | None = None,
    vision_kl: float | None = None,
) -> tuple[float, dict]:
    p = parse_vl_native(text)
    z = correct_v2(p.answer, gold, answer_type) if p.answer_valid else 0
    # Upstream invalid policy: invalid dual confidence receives Brier=-1 and
    # c_final=0.  Do not reuse the shared Track-A invalid->1 convention here.
    if p.confidence_valid:
        c = float(p.confidence)
        brier = -((c - z) ** 2)
        c_vision = float(p.vision_confidence) / 10.0
    else:
        c = 0.0
        brier = -1.0
        c_vision = None
    # Surface adaptation: upstream requires <think> + boxed answer; our frozen
    # medical-VQA prompt uses the same five semantic blocks with <answer> tags.
    # Reward remains 1 for a valid full structure and 0 otherwise.
    normalized = re.sub(r"\s*(<|>|/)\s*", r"\1", text or "")
    fmt = 1.0 if _ADAPTED_FORMAT.search(normalized) else 0.0
    vision_calibration = (
        -1.0
        if soft_label is None or c_vision is None
        else -((c_vision - float(soft_label)) ** 2)
    )

    reward = (
        W_ACCURACY * z
        + W_HOLISTIC_BRIER * brier
        + W_FORMAT * fmt
        + W_VISION_CONF_CAL * vision_calibration
    )
    info = {
        "z": z,
        "c": c,
        "c_vision": c_vision,
        "fmt": fmt,
        "brier": brier,
        "soft_label": soft_label,
        "vision_calibration_loss": vision_calibration,
        "vision_entropy": vision_entropy,
        "vision_kl": vision_kl,
        "answer_valid": p.answer_valid,
        "confidence_valid": p.confidence_valid,
    }
    return reward, info


def score_records(records: list[dict]) -> tuple[list[float], list[dict]]:
    """Score one active reward batch with upstream-equivalent visual targets."""

    entropies = [record.get("vision_entropy") for record in records]
    kls = [record.get("vision_kl") for record in records]
    soft_labels = calculate_batch_soft_labels(entropies, kls)
    rewards, graded = [], []
    for record, soft_label in zip(records, soft_labels):
        reward, info = _score_one(
            str(record["response"]),
            str(record["ground_truth"]),
            str(record["answer_type"]),
            soft_label=soft_label,
            vision_entropy=record.get("vision_entropy"),
            vision_kl=record.get("vision_kl"),
        )
        rewards.append(reward)
        graded.append(info)
    return rewards, graded


def compute_score(batch: RewardBatch, **_ignored) -> VLOutput:
    rewards, graded = [], []
    for grp in batch.groups:
        records = [
            {
                "response": completion,
                "ground_truth": grp.gold,
                "answer_type": grp.answer_type,
                # Pure-logic RewardBatch fixtures have no visual statistics;
                # production veRL calls ``score_records`` through the adapter.
                "vision_entropy": None,
                "vision_kl": None,
            }
            for completion in grp.completions
        ]
        row_r, row_g = score_records(records)
        rewards.append(row_r)
        graded.append(row_g)

    diagnostics = {
        "reward_name": REWARD_NAME,
        "reward_mean": _mean([v for r in rewards for v in r]),
        "accuracy_mean": _mean([g["z"] for row in graded for g in row]),
        "confidence_mean": _mean([g["c"] for row in graded for g in row]),
        "soft_label_valid_rate": _mean([
            float(g["soft_label"] is not None) for row in graded for g in row
        ]),
        "weights": {
            "accuracy": W_ACCURACY, "holistic_brier": W_HOLISTIC_BRIER,
            "format": W_FORMAT, "vision_conf_cal": W_VISION_CONF_CAL,
        },
    }
    return VLOutput(rewards, graded, diagnostics)
