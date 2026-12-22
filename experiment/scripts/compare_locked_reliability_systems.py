#!/usr/bin/env python3
"""Compare the locked RLVR+verifier system with locked RLCR.

The report uses an exact expected-random-order AURC within confidence ties.  This
prevents constant or binary confidence from inheriting arbitrary dataset row order.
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

from scripts import train_eval_confidence_heads as H  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402


SEED = 20260717 + 39001


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def tie_aware_aurc(c: np.ndarray, z: np.ndarray) -> float:
    """Expected AURC under a uniform random ordering inside each score tie."""
    c = np.asarray(c, dtype=np.float64)
    z = np.asarray(z, dtype=np.int64)
    errors = 1 - z
    total_risk = 0.0
    prior_n = 0
    prior_errors = 0.0
    for score in np.sort(np.unique(c))[::-1]:
        group = errors[c == score]
        group_n = len(group)
        group_errors = float(group.sum())
        for position in range(1, group_n + 1):
            expected_errors = prior_errors + position * group_errors / group_n
            total_risk += expected_errors / (prior_n + position)
        prior_n += group_n
        prior_errors += group_errors
    return float(total_risk / len(z))


def metrics(c: np.ndarray, z: np.ndarray) -> dict:
    values, counts = np.unique(c, return_counts=True)
    ta_aurc = tie_aware_aurc(c, z)
    return {
        "n": len(z),
        "accuracy": float(z.mean()),
        "brier": float(M.brier(c, z)),
        "auroc": float(M.auroc(c, z)),
        "aurc_tie_aware": ta_aurc,
        "eaurc_tie_aware": float(ta_aurc - M.aurc_optimal(z)),
        "aurc_order_sensitive_reference_only": float(M.aurc(c, z)),
        "ece15_equal_width": float(H.ece(c, z, 15)),
        "confidence_mean": float(c.mean()),
        "confidence_std": float(c.std()),
        "unique_confidence_values": int(len(values)),
        "largest_tie_mass": float(counts.max() / len(c)),
        "endpoint_mass": float(np.mean((c <= 0.0) | (c >= 1.0))),
    }


def core_metrics(c: np.ndarray, z: np.ndarray) -> dict:
    return {
        "accuracy": float(z.mean()),
        "brier": float(M.brier(c, z)),
        "auroc": float(M.auroc(c, z)),
        "aurc_tie_aware": tie_aware_aurc(c, z),
    }


def bootstrap(
    verifier_c: np.ndarray, verifier_z: np.ndarray,
    rlcr_c: np.ndarray, rlcr_z: np.ndarray, image_ids: np.ndarray,
    *, n_boot: int,
) -> dict:
    unique = np.unique(image_ids)
    by_image = {image: np.flatnonzero(image_ids == image) for image in unique}
    rng = np.random.default_rng(SEED)
    names = ("accuracy", "brier", "auroc", "aurc_tie_aware")
    distributions = {name: [] for name in names}
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([by_image[image] for image in sampled])
        vz, rz = verifier_z[index], rlcr_z[index]
        if len(np.unique(vz)) < 2 or len(np.unique(rz)) < 2:
            continue
        verifier = core_metrics(verifier_c[index], vz)
        rlcr = core_metrics(rlcr_c[index], rz)
        for name in names:
            distributions[name].append(verifier[name] - rlcr[name])
    verifier_point = metrics(verifier_c, verifier_z)
    rlcr_point = metrics(rlcr_c, rlcr_z)
    output = {}
    for name, values in distributions.items():
        array = np.asarray(values, dtype=np.float64)
        output[name] = {
            "point": float(verifier_point[name] - rlcr_point[name]),
            "ci_low": float(np.quantile(array, 0.025)),
            "ci_high": float(np.quantile(array, 0.975)),
            "valid_replicates": len(values),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verifier-predictions", type=Path, required=True)
    parser.add_argument("--rlcr-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-name", required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()

    verifier_rows = load_jsonl(args.verifier_predictions)
    rlcr_by_key = {str(row["qa_id"]): row for row in load_jsonl(args.rlcr_predictions)}
    if {str(row["qa_id"]) for row in verifier_rows} != set(rlcr_by_key):
        raise ValueError("verifier and RLCR QA key sets differ")
    rlcr_rows = [rlcr_by_key[str(row["qa_id"])] for row in verifier_rows]
    for verifier, rlcr in zip(verifier_rows, rlcr_rows):
        if str(verifier["image_id"]) != str(rlcr["image_id"]):
            raise ValueError(f"image alignment failure: {verifier['qa_id']}")

    scopes = {
        "overall": np.ones(len(verifier_rows), dtype=bool),
        "open": np.asarray([row["answer_type"] == "open" for row in verifier_rows]),
        "closed": np.asarray([row["answer_type"] == "closed" for row in verifier_rows]),
    }
    verifier_c = np.asarray([row["p_visual"] for row in verifier_rows], dtype=np.float64)
    verifier_z = np.asarray([row["z"] for row in verifier_rows], dtype=np.int64)
    rlcr_c = np.asarray([row["c"] for row in rlcr_rows], dtype=np.float64)
    rlcr_z = np.asarray([row["z"] for row in rlcr_rows], dtype=np.int64)
    image_ids = np.asarray([str(row["image_id"]) for row in verifier_rows], dtype=object)
    result = {
        "schema": "locked_verifier_vs_rlcr_v1",
        "analysis_class": "FINAL_LOCKED_EVALUATION",
        "split": args.split_name,
        "tie_policy": (
            "AURC is the exact expectation over uniform random permutations within equal-confidence groups."
        ),
        "systems": {},
        "verifier_minus_rlcr_image_cluster_bootstrap": {},
    }
    for name, mask in scopes.items():
        if not mask.any():
            continue
        result["systems"][name] = {
            "rlvr_plus_p_visual": metrics(verifier_c[mask], verifier_z[mask]),
            "rlcr": metrics(rlcr_c[mask], rlcr_z[mask]),
        }
        result["verifier_minus_rlcr_image_cluster_bootstrap"][name] = bootstrap(
            verifier_c[mask], verifier_z[mask], rlcr_c[mask], rlcr_z[mask], image_ids[mask],
            n_boot=args.n_boot,
        )
    discordant = (verifier_z != rlcr_z)
    result["accuracy_discordance"] = {
        "verifier_correct_rlcr_wrong": int(np.sum((verifier_z == 1) & (rlcr_z == 0))),
        "verifier_wrong_rlcr_correct": int(np.sum((verifier_z == 0) & (rlcr_z == 1))),
        "total_discordant": int(discordant.sum()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps({
        "split": args.split_name,
        "overall": result["systems"]["overall"],
        "differences": result["verifier_minus_rlcr_image_cluster_bootstrap"]["overall"],
        "accuracy_discordance": result["accuracy_discordance"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
