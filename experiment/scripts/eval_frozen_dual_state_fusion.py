#!/usr/bin/env python3
"""Evaluate the preregistered equal-logit dual-state natural verifier."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from scripts.compare_locked_reliability_systems import metrics, core_metrics  # noqa: E402


def load(path: Path) -> dict[str, dict]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = str(row["qa_id"])
        if key in rows:
            raise ValueError(f"duplicate QA: {key}")
        rows[key] = row
    return rows


def logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
    return np.log(clipped) - np.log1p(-clipped)


def sigmoid(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-value))


def bootstrap(
    treatment_c: np.ndarray,
    treatment_z: np.ndarray,
    control_c: np.ndarray,
    control_z: np.ndarray,
    image_ids: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict:
    images = np.unique(image_ids)
    by_image = {image: np.flatnonzero(image_ids == image) for image in images}
    rng = np.random.default_rng(seed)
    names = ("accuracy", "auroc", "brier", "aurc_tie_aware")
    samples = {name: [] for name in names}
    for _ in range(n_boot):
        drawn = rng.choice(images, size=len(images), replace=True)
        index = np.concatenate([by_image[image] for image in drawn])
        tz, cz = treatment_z[index], control_z[index]
        if len(np.unique(tz)) < 2 or len(np.unique(cz)) < 2:
            continue
        left = core_metrics(treatment_c[index], tz)
        right = core_metrics(control_c[index], cz)
        for name in names:
            samples[name].append(left[name] - right[name])
    left = core_metrics(treatment_c, treatment_z)
    right = core_metrics(control_c, control_z)
    return {
        name: {
            "point": float(left[name] - right[name]),
            "ci_low": float(np.quantile(array := np.asarray(values), 0.025)),
            "ci_high": float(np.quantile(array, 0.975)),
            "valid_replicates": int(len(array)),
        }
        for name, values in samples.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pik-root", type=Path, required=True)
    parser.add_argument("--bicr-root", type=Path)
    parser.add_argument("--pvisual-test", type=Path, required=True)
    parser.add_argument("--pvisual-vqarad", type=Path, required=True)
    parser.add_argument("--rlcr-test", type=Path, required=True)
    parser.add_argument("--rlcr-vqarad", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260717 + 73000)
    args = parser.parse_args()

    split_paths = {
        "slake_test": {
            "pik": args.pik_root / "slake_test_predictions.jsonl",
            "p_visual": args.pvisual_test,
            "rlcr": args.rlcr_test,
        },
        "vqa_rad_600": {
            "pik": args.pik_root / "vqa_rad_600_predictions.jsonl",
            "p_visual": args.pvisual_vqarad,
            "rlcr": args.rlcr_vqarad,
        },
    }
    if args.bicr_root is not None:
        split_paths["slake_test"]["bicr"] = args.bicr_root / "slake_test_predictions.jsonl"
        split_paths["vqa_rad_600"]["bicr"] = args.bicr_root / "vqa_rad_600_predictions.jsonl"
    result = {
        "schema": "frozen_equal_logit_dual_state_verifier_v1",
        "analysis_class": "POST_OOD_DEVELOPMENT_FROZEN_BEFORE_PIK_RESULTS",
        "definition": {
            "epsilon": 1e-6,
            "formula": "sigmoid(0.5*(logit(p_visual)+logit(pik_temperature_scaled)))",
            "fit_parameters": 0,
            # The fusion consumes already-cached scores and adds no actor call.
            # End-to-end offline feature extraction is a separate stage: it uses
            # one greedy generation plus a deterministic teacher-forced replay.
            # Keep these scopes explicit so this artifact cannot be misread as a
            # measured single-forward latency claim.
            "fusion_stage_additional_actor_forwards": 0,
            "additional_stochastic_actor_samples": 0,
            "offline_feature_extraction_teacher_replay": True,
        },
        "evaluations": {},
    }
    for offset, (split, paths) in enumerate(split_paths.items()):
        rows = {name: load(path) for name, path in paths.items()}
        keys = sorted(rows["p_visual"])
        if any(set(payload) != set(keys) for payload in rows.values()):
            raise ValueError(f"key mismatch on {split}")
        image_ids = np.asarray(
            [str(rows["p_visual"][key]["image_id"]) for key in keys], dtype=object
        )
        rlvr_z = np.asarray([int(rows["p_visual"][key]["z"]) for key in keys], dtype=np.int64)
        rlcr_z = np.asarray([int(rows["rlcr"][key]["z"]) for key in keys], dtype=np.int64)
        p_visual = np.asarray(
            [float(rows["p_visual"][key]["p_visual"]) for key in keys], dtype=np.float64
        )
        pik = np.asarray(
            [float(rows["pik"][key]["pik_temperature_scaled"]) for key in keys], dtype=np.float64
        )
        rlcr = np.asarray([float(rows["rlcr"][key]["c"]) for key in keys], dtype=np.float64)
        dual = sigmoid(0.5 * (logit(p_visual) + logit(pik)))
        systems = {
            "dual_state": (dual, rlvr_z),
            "p_visual": (p_visual, rlvr_z),
            "pik": (pik, rlvr_z),
            "rlcr": (rlcr, rlcr_z),
        }
        if "bicr" in rows:
            bicr = np.asarray(
                [float(rows["bicr"][key]["bicr_temperature_scaled"]) for key in keys],
                dtype=np.float64,
            )
            systems["bicr"] = (bicr, rlvr_z)
        comparisons = {}
        controls = ["rlcr", "p_visual", "pik"] + (["bicr"] if "bicr" in systems else [])
        for pair_index, control in enumerate(controls):
            comparisons[f"dual_state_minus_{control}"] = bootstrap(
                dual, rlvr_z, systems[control][0], systems[control][1], image_ids,
                args.n_boot, args.seed + 10 * offset + pair_index,
            )
        result["evaluations"][split] = {
            "metrics": {name: metrics(confidence, z) for name, (confidence, z) in systems.items()},
            "image_cluster_bootstrap": comparisons,
        }
        prediction_path = args.output.parent / f"{split}_predictions.jsonl"
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_prediction = prediction_path.with_suffix(".tmp")
        with temporary_prediction.open("w", encoding="utf-8") as handle:
            for index, key in enumerate(keys):
                handle.write(json.dumps({
                    "qa_id": key,
                    "image_id": str(image_ids[index]),
                    "z": int(rlvr_z[index]),
                    "dual_state": float(dual[index]),
                    "p_visual": float(p_visual[index]),
                    "pik": float(pik[index]),
                }, sort_keys=True) + "\n")
        os.replace(temporary_prediction, prediction_path)

    per_split = {}
    for split, payload in result["evaluations"].items():
        difference = payload["image_cluster_bootstrap"]["dual_state_minus_rlcr"]
        checks = {
            "accuracy_point_higher": difference["accuracy"]["point"] > 0.0,
            "auroc_point_higher": difference["auroc"]["point"] > 0.0,
            "brier_point_lower": difference["brier"]["point"] < 0.0,
            "aurc_point_lower": difference["aurc_tie_aware"]["point"] < 0.0,
        }
        checks["all_four_point_metrics_beat_rlcr"] = all(checks.values())
        per_split[split] = checks
    result["engineering_gate"] = {
        "per_split": per_split,
        "decision": (
            "GO" if all(item["all_four_point_metrics_beat_rlcr"] for item in per_split.values())
            else "NO_GO"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps({
        "gate": result["engineering_gate"],
        "evaluations": result["evaluations"],
    }, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
