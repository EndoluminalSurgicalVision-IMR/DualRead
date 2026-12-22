#!/usr/bin/env python3
"""Semantic uncertainty and sequence likelihood for the probe-family table.

Both are computed from artifacts that already exist, on both backbones and all
three actor seeds; no actor inference happens here.

Semantic uncertainty follows the discrete variant of semantic entropy: the K
frozen samples are partitioned into meaning classes and the entropy of the
resulting class distribution is the uncertainty.  Short medical VQA answers are
clustered by the shared grader's canonical form -- the same equivalence the
grader uses to decide correctness -- rather than by an external NLI model, so
the clustering introduces no judge that the rest of the paper does not already
rely on.  Confidence is the Platt-calibrated negative entropy.

Sequence likelihood is the geometric-mean answer-token probability, the same
definition and calibration as the published Qwen baseline
(``scripts/eval_locked_sequence_likelihood.py``): the score is temperature
scaled on the frozen calibration-image subset of the training split.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "medgemma_probe"))

from scripts import train_eval_merit_bidir as B  # noqa: E402
from scripts import train_eval_natural_visual_verifier as N  # noqa: E402
from scripts.eval_locked_self_consistency import (  # noqa: E402
    apply_platt,
    fit_platt,
    load_samples,
)
from src.data.correct_v2 import canonicalize  # noqa: E402
from src.data.parser import parse_output  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402

SEEDS = (43, 17, 29)
SPLITS = ("slake_test", "vqa_rad_600")


def semantic_scores(rows: list[dict], sampled: dict[str, dict]) -> np.ndarray:
    """Normalized negative semantic entropy in [0, 1] over K frozen samples."""
    out = []
    for row in rows:
        counts: Counter = Counter()
        for completion in sampled[str(row["qa_id"])]["completions"]:
            parsed = parse_output(completion)
            if not parsed.answer_valid:
                counts["<invalid>"] += 1
                continue
            counts[canonicalize(parsed.answer, row["answer_type"])] += 1
        total = sum(counts.values())
        entropy = -sum((c / total) * math.log(c / total) for c in counts.values() if c)
        # Normalize by the maximum entropy log(K) so the score is comparable
        # across sampling budgets, then flip so that higher means more certain.
        out.append(1.0 - entropy / math.log(total) if total > 1 else 1.0)
    return np.asarray(out, dtype=np.float64)


def likelihood_scores(stats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Geometric-mean answer-token probability and its clipped logit."""
    mean_log_probability = stats[:, 0].astype(np.float64)
    confidence = np.exp(np.minimum(mean_log_probability, 0.0))
    clipped = np.clip(confidence, 1e-6, 1.0 - 1e-6)
    return confidence, np.log(clipped) - np.log1p(-clipped)


def metric_block(confidence: np.ndarray, targets: np.ndarray) -> dict:
    from scripts.compare_locked_reliability_systems import tie_aware_aurc

    return {
        "auroc": float(M.auroc(confidence, targets)),
        "brier": float(M.brier(confidence, targets)),
        "ece15": float(M.ece_10(confidence, targets, n_bins=15)),
        "aurc_tie_aware": float(tie_aware_aurc(confidence, targets)),
    }


def qwen_paths(seed: int) -> dict:
    art = EXP / "artifacts/natural_visual_verifier"
    features = {
        43: art / "features_v1_1",
        17: art / "features_seed17_exact4gpu_v1",
        29: art / "features_seed29_exact4gpu_v1",
    }[seed]
    samples = {
        43: art / "self_consistency_v1_1/samples",
        17: art / "self_consistency_seed17_exact4gpu_v1/samples",
        29: art / "self_consistency_seed29_exact4gpu_v1/samples",
    }[seed]
    return {"features": features, "samples": samples, "loader": "qwen"}


def medgemma_paths(seed: int) -> dict:
    tag = (
        "medgemma_dualread_existing_rlvr_seed43_gpu23_v2" if seed == 43
        else f"medgemma_dualread_seed{seed}_2gpu_prospective1"
    )
    return {
        "features": EXP / "medgemma_probe/dualread_runs" / tag / "features",
        "samples": EXP / f"medgemma_probe/self_consistency/medgemma_rlvr_seed{seed}_sc8_v1/samples",
        "loader": "medgemma",
    }


def load(paths: dict, split: str):
    """Return (stats, targets, rows) for one split, whichever cache format."""
    root = paths["features"] / ("validation" if split == "slake_validation" else split)
    if paths["loader"] == "qwen":
        features, rows = N.load_features(root)
        return features["stats"], features["z"].astype(np.int64), rows
    from medgemma_probe.fit_eval_dualread_medgemma import load_features as mg_load

    batch, rows = mg_load(root)
    return batch.stats, np.asarray(batch.targets, dtype=np.int64), rows


def run_seed(paths: dict) -> dict:
    train_stats, train_z, train_rows = load(paths, "train")
    calibration = np.flatnonzero(
        np.asarray([B.is_calibration_image(str(r["image_id"])) for r in train_rows])
    )
    _, train_logits = likelihood_scores(train_stats)
    temperature, _ = B.fit_temperature(
        train_logits[calibration], train_z[calibration].astype(np.float64)
    )

    validation_stats, validation_z, validation_rows = load(paths, "slake_validation")
    slope, intercept, _ = fit_platt(
        semantic_scores(validation_rows, load_samples(paths["samples"], "slake_validation")),
        validation_z.astype(np.float64),
    )

    out: dict = {}
    for split in SPLITS:
        stats, targets, rows = load(paths, split)
        _, logits = likelihood_scores(stats)
        semantic = apply_platt(
            semantic_scores(rows, load_samples(paths["samples"], split)), slope, intercept
        )
        out[split] = {
            "sequence_likelihood": metric_block(N.sigmoid(logits / temperature), targets),
            "semantic_uncertainty": metric_block(semantic, targets),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path,
        default=EXP / "artifacts/natural_visual_verifier/probe_family_extra_v1/result.json",
    )
    args = parser.parse_args()

    per_seed = {"qwen": {}, "medgemma": {}}
    for backbone, resolver in (("qwen", qwen_paths), ("medgemma", medgemma_paths)):
        for seed in SEEDS:
            try:
                per_seed[backbone][str(seed)] = run_seed(resolver(seed))
                print(f"[ok] {backbone} seed{seed}", flush=True)
            except Exception as error:  # noqa: BLE001
                per_seed[backbone][str(seed)] = {"error": f"{type(error).__name__}: {error}"}
                print(f"[MISSING] {backbone} seed{seed}: {error}", flush=True)

    aggregate: dict = {}
    for backbone in per_seed:
        aggregate[backbone] = {}
        usable = [s for s in SEEDS if "error" not in per_seed[backbone][str(s)]]
        for split in SPLITS:
            aggregate[backbone][split] = {}
            for arm in ("sequence_likelihood", "semantic_uncertainty"):
                block = {}
                for metric in ("auroc", "brier", "ece15", "aurc_tie_aware"):
                    values = [per_seed[backbone][str(s)][split][arm][metric] for s in usable]
                    block[metric] = {
                        "mean": st.mean(values) if values else None,
                        "std_sample": st.stdev(values) if len(values) > 1 else None,
                        "values": values,
                        "seeds": list(usable),
                    }
                aggregate[backbone][split][arm] = block

    payload = {
        "schema": "probe_family_extra_v1",
        "analysis_class": "POSTHOC_FROM_FROZEN_CACHES",
        "definitions": {
            "semantic_uncertainty": (
                "discrete semantic entropy over K frozen samples, meaning classes "
                "given by the shared grader's canonical answer form; reported as "
                "Platt-calibrated 1 - H/log K fitted on SLAKE-validation only"
            ),
            "sequence_likelihood": (
                "geometric-mean answer-token probability, temperature scaled on the "
                "frozen calibration-image subset of the training split"
            ),
            "no_new_actor_inference": True,
        },
        "aggregate": aggregate,
        "per_seed": per_seed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
