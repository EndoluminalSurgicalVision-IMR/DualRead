#!/usr/bin/env python3
"""Evaluate same-actor SC@8 confidence for the frozen natural greedy answer."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from scripts import train_eval_natural_visual_verifier as N  # noqa: E402
from scripts.compare_locked_reliability_systems import tie_aware_aurc  # noqa: E402
from scripts.eval_locked_sequence_likelihood import locked_visual_confidence  # noqa: E402
from src.data.correct_v2 import canonicalize  # noqa: E402
from src.data.parser import parse_output  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402


SEED = 20260717 + 51000
K = 8


def load_samples(root: Path, split: str) -> dict[str, dict]:
    paths = sorted(root.glob(f"{split}.shard*.jsonl"))
    if len(paths) != 2:
        raise ValueError(f"expected two sample shards for {split}, found {paths}")
    output: dict[str, dict] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row["qa_id"])
            if key in output:
                raise ValueError(f"duplicate sampled QA: {key}")
            if len(row.get("completions", [])) != K:
                raise ValueError(f"{key} does not contain K={K} completions")
            output[key] = row
    return output


def raw_agreement(rows: list[dict], sampled: dict[str, dict]) -> tuple[np.ndarray, dict]:
    expected = {str(row["qa_id"]) for row in rows}
    if expected != set(sampled):
        raise ValueError(
            f"sample/feature key mismatch: missing={len(expected-set(sampled))} "
            f"extra={len(set(sampled)-expected)}"
        )
    scores = []
    invalid = 0
    canonical_matches = 0
    for row in rows:
        greedy = canonicalize(row["parsed_answer"], row["answer_type"])
        matches = 0
        for completion in sampled[str(row["qa_id"])]["completions"]:
            parsed = parse_output(completion)
            if not parsed.answer_valid:
                invalid += 1
                continue
            answer = canonicalize(parsed.answer, row["answer_type"])
            matches += int(bool(greedy) and answer == greedy)
        canonical_matches += matches
        scores.append(matches / K)
    return np.asarray(scores, dtype=np.float64), {
        "rollouts": len(rows) * K,
        "invalid_sampled_answers": invalid,
        "invalid_sampled_answer_rate": invalid / (len(rows) * K),
        "canonical_matches": canonical_matches,
    }


def score_logit(score: np.ndarray) -> np.ndarray:
    epsilon = 1.0 / (2.0 * K)
    clipped = np.clip(score, epsilon, 1.0 - epsilon)
    return np.log(clipped) - np.log1p(-clipped)


def fit_platt(raw: np.ndarray, z: np.ndarray) -> tuple[float, float, dict]:
    x = score_logit(raw)

    def objective(theta: np.ndarray) -> float:
        slope = float(np.exp(theta[0]))
        logits = slope * x + float(theta[1])
        return float(np.mean(
            np.maximum(logits, 0.0) - logits * z + np.log1p(np.exp(-np.abs(logits)))
        ))

    result = minimize(
        objective,
        np.asarray([0.0, 0.0]),
        method="L-BFGS-B",
        bounds=[(-5.0, 5.0), (-10.0, 10.0)],
    )
    if not result.success:
        raise RuntimeError(f"Platt fit failed: {result.message}")
    slope = float(np.exp(result.x[0]))
    intercept = float(result.x[1])
    return slope, intercept, {
        "slope": slope,
        "intercept": intercept,
        "validation_bce_before": objective(np.asarray([0.0, 0.0])),
        "validation_bce_after": float(result.fun),
        "rows": int(len(z)),
        "endpoint_logit_clip": 1.0 / (2.0 * K),
        "slope_constrained_positive": True,
    }


def apply_platt(raw: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    return N.sigmoid(slope * score_logit(raw) + intercept)


def metric_set(c: np.ndarray, z: np.ndarray) -> dict:
    unique, counts = np.unique(c, return_counts=True)
    ta = tie_aware_aurc(c, z)
    return {
        "n": int(len(z)),
        "accuracy_actor_frozen": float(z.mean()),
        "auroc": float(M.auroc(c, z)),
        "brier": float(M.brier(c, z)),
        "aurc_tie_aware": ta,
        "eaurc_tie_aware": float(ta - M.aurc_optimal(z)),
        "unique_confidence_values": int(len(unique)),
        "largest_tie_mass": float(counts.max() / len(c)),
        "confidence_mean": float(c.mean()),
        "confidence_std": float(c.std()),
    }


def core(c: np.ndarray, z: np.ndarray) -> dict:
    return {
        "auroc": float(M.auroc(c, z)),
        "brier": float(M.brier(c, z)),
        "aurc_tie_aware": tie_aware_aurc(c, z),
    }


def bootstrap(
    visual: np.ndarray,
    sc: np.ndarray,
    z: np.ndarray,
    image_ids: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict:
    images = np.unique(image_ids)
    by_image = {image: np.flatnonzero(image_ids == image) for image in images}
    rng = np.random.default_rng(seed)
    values = {name: [] for name in ("auroc", "brier", "aurc_tie_aware")}
    for _ in range(n_boot):
        sampled = rng.choice(images, size=len(images), replace=True)
        index = np.concatenate([by_image[image] for image in sampled])
        zi = z[index]
        if len(np.unique(zi)) < 2:
            continue
        left, right = core(visual[index], zi), core(sc[index], zi)
        for name in values:
            values[name].append(left[name] - right[name])
    left, right = core(visual, z), core(sc, z)
    return {
        name: {
            "point": float(left[name] - right[name]),
            "ci_low": float(np.quantile(array := np.asarray(samples), 0.025)),
            "ci_high": float(np.quantile(array, 0.975)),
            "valid_replicates": int(len(array)),
        }
        for name, samples in values.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--validation-features", type=Path, required=True)
    parser.add_argument("--test-features", type=Path, required=True)
    parser.add_argument("--vqarad-features", type=Path, required=True)
    parser.add_argument("--formal-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    feature_roots = {
        "slake_validation": args.validation_features,
        "slake_test": args.test_features,
        "vqa_rad_600": args.vqarad_features,
    }
    loaded = {}
    for split, root in feature_roots.items():
        features, rows = N.load_features(root)
        raw, audit = raw_agreement(rows, load_samples(args.samples, split))
        loaded[split] = (features, rows, raw, audit)

    validation_features, validation_rows, validation_raw, validation_audit = loaded[
        "slake_validation"
    ]
    slope, intercept, calibration = fit_platt(
        validation_raw, validation_features["z"].astype(np.float64)
    )
    result = {
        "schema": "same_actor_sc8_greedy_baseline_v1",
        "analysis_class": "LOCKED_PROTOCOL_MATCHED_BASELINE",
        "definition": {
            "K": K,
            "deployed_answer": "frozen natural greedy actor answer",
            "score": "fraction of K sampled canonical answers equal to deployed greedy answer",
            "temperature": 1.0,
            "top_p": 1.0,
            "invalid_sampled_answer": "counts as disagreement",
            "additional_inference_passes": K,
        },
        "calibration": calibration,
        "validation_sampling_audit": validation_audit,
        "evaluations": {},
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for offset, split in enumerate(("slake_test", "vqa_rad_600")):
        features, rows, raw, audit = loaded[split]
        z = features["z"].astype(np.int64)
        scaled = apply_platt(raw, slope, intercept)
        visual = locked_visual_confidence(features, rows, args.formal_result, args.device)
        image_ids = np.asarray([str(row["image_id"]) for row in rows], dtype=object)
        result["evaluations"][split] = {
            "sampling_audit": audit,
            "metrics": {
                "self_consistency_raw": metric_set(raw, z),
                "self_consistency_platt": metric_set(scaled, z),
                "p_visual": metric_set(visual, z),
            },
            "p_visual_minus_self_consistency_image_cluster_bootstrap": bootstrap(
                visual, scaled, z, image_ids, args.n_boot, SEED + offset
            ),
        }
        N.save_predictions(
            args.output.parent / f"{split}_predictions.jsonl",
            rows,
            {"self_consistency_raw": raw, "self_consistency_platt": scaled, "p_visual": visual},
        )

    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps({
        "calibration": calibration,
        "evaluations": {
            split: payload["metrics"] for split, payload in result["evaluations"].items()
        },
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
