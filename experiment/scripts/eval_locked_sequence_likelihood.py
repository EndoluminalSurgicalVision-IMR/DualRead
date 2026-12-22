#!/usr/bin/env python3
"""Evaluate a protocol-matched sequence-likelihood confidence baseline.

The score is computed from the same natural greedy answer used by the frozen
RLVR actor and the verifier.  No second prompt or second answer is introduced:

    raw confidence = exp(mean answer-token log probability).

A scalar temperature is fitted on the already frozen calibration-image subset
of SLAKE train.  This preserves ranking and uses exactly the same calibration
partition as the natural-state verifier.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from scripts import train_eval_merit_bidir as B  # noqa: E402
from scripts import train_eval_natural_visual_verifier as N  # noqa: E402
from scripts.eval_locked_natural_visual_verifier import model_from_state  # noqa: E402


SEED = 20260717


def likelihood_logits(features: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return geometric-mean likelihood and its clipped logit."""
    mean_log_probability = features["stats"][:, 0].astype(np.float64)
    confidence = np.exp(np.minimum(mean_log_probability, 0.0))
    clipped = np.clip(confidence, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped) - np.log1p(-clipped)
    return confidence, logits


def locked_visual_confidence(
    features: dict[str, np.ndarray],
    rows: list[dict],
    formal_result: Path,
    device: str,
) -> np.ndarray:
    import torch

    standard = np.load(formal_result / "standardization.npz")
    checkpoint = torch.load(
        formal_result / "natural_visual_verifier.pt",
        map_location=device,
        weights_only=False,
    )
    base = model_from_state(checkpoint["base"], device)
    stats = model_from_state(checkpoint["stats"], device)
    visual = model_from_state(checkpoint["visual"], device)
    base_x = N.transform(features["answer_close"], standard["base_mean"], standard["base_scale"])
    stats_x = N.transform(features["stats"], standard["stats_mean"], standard["stats_scale"])
    visual_x = N.transform(
        N.raw_visual_block(features, np.arange(len(rows))),
        standard["visual_mean"],
        standard["visual_scale"],
    )
    logits = (
        N.predict(base, base_x, device)
        + N.predict(stats, stats_x, device)
        + N.predict(visual, visual_x, device)
    )
    temperature = float(checkpoint["temperatures"]["p_visual"]["temperature"])
    return N.sigmoid(logits / temperature)


def parse_evaluation(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("evaluation must be NAME=FEATURE_ROOT")
    name, root = value.split("=", 1)
    if not name or not root:
        raise argparse.ArgumentTypeError("evaluation must be NAME=FEATURE_ROOT")
    return name, Path(root)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--formal-result", type=Path, required=True)
    parser.add_argument("--evaluation", action="append", type=parse_evaluation, default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not args.evaluation:
        raise ValueError("at least one --evaluation NAME=FEATURE_ROOT is required")

    train, train_rows = N.load_features(args.train_features)
    calibration_mask = np.asarray([
        B.is_calibration_image(str(row["image_id"])) for row in train_rows
    ])
    calibration_index = np.flatnonzero(calibration_mask)
    _, train_likelihood_logits = likelihood_logits(train)
    calibration_z = train["z"][calibration_index].astype(np.float64)
    temperature, temperature_audit = B.fit_temperature(
        train_likelihood_logits[calibration_index], calibration_z
    )

    args.output.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "locked_sequence_likelihood_baseline_v1",
        "analysis_class": "LOCKED_PROTOCOL_MATCHED_BASELINE",
        "definition": {
            "natural_state_only": True,
            "score": "exp(mean generated-answer token log probability)",
            "calibration": "scalar temperature on clipped score logit",
            "same_actor_answer_as_verifier": True,
            "confidence_token_excluded": True,
        },
        "calibration": temperature_audit,
        "evaluations": {},
    }

    for split_offset, (name, root) in enumerate(args.evaluation):
        features, rows = N.load_features(root)
        raw, raw_logits = likelihood_logits(features)
        scaled = N.sigmoid(raw_logits / temperature)
        visual = locked_visual_confidence(features, rows, args.formal_result, args.device)
        z = features["z"].astype(np.int64)
        image_ids = np.asarray([str(row["image_id"]) for row in rows], dtype=object)
        arms = {
            "likelihood_raw": raw,
            "likelihood_temperature_scaled": scaled,
            "p_visual": visual,
        }
        N.save_predictions(args.output / f"{name}_predictions.jsonl", rows, arms)
        result["evaluations"][name] = {
            "rows": len(rows),
            "images": len(set(image_ids)),
            "metrics": {arm: N.scoped_metrics(c, z, rows) for arm, c in arms.items()},
            "paired_image_cluster_difference_p_visual_minus_likelihood": N.bootstrap_diff(
                visual,
                scaled,
                z,
                image_ids,
                n_boot=args.n_boot,
                seed=SEED + 12_000 + split_offset,
            ),
        }

    result_path = args.output / "result.json"
    temporary = result_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, result_path)
    print(json.dumps({
        "calibration": temperature_audit,
        "overall": {
            split: {
                arm: values["overall"]
                for arm, values in payload["metrics"].items()
            }
            for split, payload in result["evaluations"].items()
        },
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
