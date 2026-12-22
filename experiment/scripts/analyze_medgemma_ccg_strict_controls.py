#!/usr/bin/env python3
"""Cached strict CCG controls for MedGemma RLVR, DCPO, and VL-Calibration.

No inference or fitting is performed.  Each method is evaluated on its own
actor-defined decisive set, and then on the subset whose real/hard-negative
generated answers are canonically identical.  The RLVR block additionally
provides the same-actor DualRead-versus-verbalized paired contrast.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from src.data.correct_v2 import canonicalize, normalize_text  # noqa: E402


SEEDS = (43, 17, 29)


def rows(path: Path) -> dict[str, dict]:
    return {
        str(row["qa_id"]): row
        for row in (
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def paired(real_path: Path, hard_path: Path) -> tuple[list[dict], list[dict]]:
    real, hard = rows(real_path), rows(hard_path)
    keys = sorted(set(real) & set(hard))
    if not keys:
        raise ValueError(f"empty overlap: {real_path} / {hard_path}")
    rr, hh = [real[key] for key in keys], [hard[key] for key in keys]
    for left, right in zip(rr, hh):
        if left["question"] != right["question"]:
            raise ValueError(f"question mismatch: {left['qa_id']}")
        if left["image_id"] == right["image_id"]:
            raise ValueError(f"unchanged image: {left['qa_id']}")
    return rr, hh


def comparison(real: np.ndarray, hard: np.ndarray) -> np.ndarray:
    return (real > hard).astype(float) + 0.5 * (real == hard).astype(float)


def cluster_mean(
    values: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict:
    unique = np.unique(clusters)
    by_cluster = {key: np.flatnonzero(clusters == key) for key in unique}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([by_cluster[key] for key in sampled])
        draws.append(float(values[index].mean()))
    array = np.asarray(draws)
    return {
        "point": float(values.mean()),
        "ci_low": float(np.quantile(array, 0.025)),
        "ci_high": float(np.quantile(array, 0.975)),
        "rows": int(len(values)),
        "clusters": int(len(unique)),
        "bootstrap_unit": "source_image_id",
        "replicates": int(n_boot),
    }


def answer(row: dict) -> str:
    return str(row.get("parsed_answer", row.get("pred", "")))


def summarize(
    rr: list[dict],
    hh: list[dict],
    *,
    fields: dict[str, str],
    n_boot: int,
    seed: int,
) -> dict:
    real_z = np.asarray([int(row["z"]) for row in rr])
    hard_z = np.asarray([int(row["z"]) for row in hh])
    decisive = (real_z == 1) & (hard_z == 0)
    real_canon = np.asarray(
        [canonicalize(answer(row), row.get("answer_type")) for row in rr], dtype=object
    )
    hard_canon = np.asarray(
        [canonicalize(answer(row), row.get("answer_type")) for row in hh], dtype=object
    )
    real_norm = np.asarray([normalize_text(answer(row)) for row in rr], dtype=object)
    hard_norm = np.asarray([normalize_text(answer(row)) for row in hh], dtype=object)
    masks = {
        "natural_decisive": decisive,
        "same_canonical_answer_decisive": decisive
        & (real_canon != "")
        & (real_canon == hard_canon),
        "same_normalized_answer_decisive": decisive
        & (real_norm != "")
        & (real_norm == hard_norm),
    }
    sources = np.asarray([str(row["image_id"]) for row in rr], dtype=object)
    donors = np.asarray([str(row["image_id"]) for row in hh], dtype=object)
    result = {
        "counterfactual_rows": int(len(rr)),
        "subsets": {},
    }
    per_item: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for subset_index, (subset, mask) in enumerate(masks.items()):
        block = {
            "rows": int(mask.sum()),
            "source_images": int(len(set(sources[mask].tolist()))),
            "donor_images": int(len(set(donors[mask].tolist()))),
            "systems": {},
        }
        for field_index, (system, field) in enumerate(fields.items()):
            real_c = np.asarray([float(row[field]) for row in rr])[mask]
            hard_c = np.asarray([float(row[field]) for row in hh])[mask]
            ccg = comparison(real_c, hard_c)
            per_item[subset][system] = ccg
            block["systems"][system] = {
                "ccg": cluster_mean(
                    ccg,
                    sources[mask],
                    n_boot=n_boot,
                    seed=seed + subset_index * 100 + field_index,
                ),
                "mean_confidence_drop": cluster_mean(
                    real_c - hard_c,
                    sources[mask],
                    n_boot=n_boot,
                    seed=seed + subset_index * 100 + 20 + field_index,
                ),
                "tie_rate": float(np.mean(real_c == hard_c)) if len(real_c) else None,
            }
        if "dualread" in fields and "verbalized_confidence" in fields:
            delta = (
                per_item[subset]["dualread"]
                - per_item[subset]["verbalized_confidence"]
            )
            block["paired_delta_dualread_minus_token"] = cluster_mean(
                delta,
                sources[mask],
                n_boot=n_boot,
                seed=seed + subset_index * 100 + 50,
            )
        block["powered_at_30_source_and_donor_images"] = (
            block["source_images"] >= 30 and block["donor_images"] >= 30
        )
        result["subsets"][subset] = block
    return result


def mean_std(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "std_sample": float(array.std(ddof=1)),
        "values": [float(value) for value in array],
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=EXP / "medgemma_probe/grounding_hardneg/strict_controls_v1",
    )
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()

    configurations = {
        "rlvr": {
            "fields": {
                "dualread": "dualread",
                "p_natural": "p_natural",
                "p_visual": "p_visual",
                "pik": "pik",
                "verbalized_confidence": "verbalized_confidence",
            },
            "path": lambda seed, condition: (
                EXP
                / "medgemma_probe/grounding_hardneg/medgemma_exact2gpu_3seed_v1"
                / f"seed{seed}/{condition}_predictions.jsonl"
            ),
        },
        "dcpo": {
            "fields": {"dcpo_token": "c"},
            "path": lambda seed, condition: (
                EXP
                / "medgemma_probe/trackb_eval/ccg/dcpo"
                / f"seed{seed}/{condition}/predictions.jsonl"
            ),
        },
        "vl_calibration": {
            "fields": {"vl_calibration_token": "c"},
            "path": lambda seed, condition: (
                EXP
                / "medgemma_probe/trackb_eval/ccg/vl_calibration"
                / f"seed{seed}/{condition}/predictions.jsonl"
            ),
        },
    }
    output = {
        "schema": "medgemma_cached_ccg_strict_controls_v1",
        "analysis_class": "CACHED_CONTROL_NO_INFERENCE_NO_FITTING",
        "definitions": {
            "decisive": "z_real=1 and z_hardneg=0",
            "same_canonical_answer": "non-empty correct_v2 canonical answers match",
            "comparison_boundary": (
                "RLVR DualRead/token is a same-actor paired contrast. "
                "DCPO and VL-Calibration have their own actor-defined denominators."
            ),
        },
        "per_method": {},
        "aggregate": {},
    }
    for method_index, (method, config) in enumerate(configurations.items()):
        output["per_method"][method] = {}
        for seed_index, actor_seed in enumerate(SEEDS):
            real_path = config["path"](actor_seed, "real")
            hard_path = config["path"](actor_seed, "hardneg")
            rr, hh = paired(real_path, hard_path)
            output["per_method"][method][str(actor_seed)] = summarize(
                rr,
                hh,
                fields=config["fields"],
                n_boot=args.n_boot,
                seed=20260724 + method_index * 10_000 + seed_index * 1_000,
            )
        aggregate = {}
        for subset in (
            "natural_decisive",
            "same_canonical_answer_decisive",
            "same_normalized_answer_decisive",
        ):
            aggregate[subset] = {}
            for system in config["fields"]:
                aggregate[subset][system] = mean_std([
                    output["per_method"][method][str(actor_seed)]["subsets"][subset][
                        "systems"
                    ][system]["ccg"]["point"]
                    for actor_seed in SEEDS
                ])
            if method == "rlvr":
                aggregate[subset]["dualread_minus_token"] = mean_std([
                    output["per_method"][method][str(actor_seed)]["subsets"][subset][
                        "paired_delta_dualread_minus_token"
                    ]["point"]
                    for actor_seed in SEEDS
                ])
        output["aggregate"][method] = aggregate

    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "result.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, target)

    lines = [
        "# MedGemma strict cached CCG controls",
        "",
        "No actor inference or probe fitting was performed.",
        "",
        "| Method/interface | Natural decisive CCG | Same-answer CCG | Rows per seed (same-answer) |",
        "|---|---:|---:|---|",
    ]
    display = (
        ("rlvr", "dualread", "RLVR + DualRead"),
        ("rlvr", "verbalized_confidence", "RLVR token"),
        ("dcpo", "dcpo_token", "DCPO token"),
        ("vl_calibration", "vl_calibration_token", "VL-Calibration token"),
    )
    for method, system, label in display:
        natural = output["aggregate"][method]["natural_decisive"][system]
        strict = output["aggregate"][method]["same_canonical_answer_decisive"][system]
        counts = "/".join(
            str(
                output["per_method"][method][str(seed)]["subsets"][
                    "same_canonical_answer_decisive"
                ]["rows"]
            )
            for seed in SEEDS
        )
        lines.append(
            f"| {label} | {natural['mean']:.3f}±{natural['std_sample']:.3f} | "
            f"{strict['mean']:.3f}±{strict['std_sample']:.3f} | {counts} |"
        )
    delta = output["aggregate"]["rlvr"]["same_canonical_answer_decisive"][
        "dualread_minus_token"
    ]
    lines.extend([
        "",
        f"Same-actor strict paired delta (DualRead - RLVR token): "
        f"{delta['mean']:.3f}±{delta['std_sample']:.3f}.",
        "",
    ])
    (args.output / "RESULT.md").write_text("\n".join(lines))
    print(json.dumps({"result": str(target), "aggregate": output["aggregate"]}, indent=2))


if __name__ == "__main__":
    main()
