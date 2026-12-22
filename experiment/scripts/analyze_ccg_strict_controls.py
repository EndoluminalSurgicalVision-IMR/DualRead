#!/usr/bin/env python3
"""Strict, cached controls for hard-negative Counterfactual Confidence Grounding.

This analysis performs no actor inference and no head fitting.  It reuses the
frozen three-seed Qwen CCG artifacts and asks two narrower questions:

1. Does the CCG result survive when the real and hard-negative generations have
   the same canonical answer (and, as a sensitivity, the same normalized answer
   surface)?
2. How does the frozen BICR comparator score on exactly the same actor-defined
   decisive-evidence sets?

The same-answer control removes answer identity as an explanation, but it does
not hold the preceding reasoning trajectory fixed.  The latter requires the
separate answer-fixed replay experiment and is deliberately not claimed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(EXP))

from scripts.finalize_qwen_hardneg_ccg import (  # noqa: E402
    cluster_mean,
    comparison,
    score_pik,
)
from src.data.correct_v2 import canonicalize, normalize_text  # noqa: E402


SEEDS = (43, 17, 29)
SYSTEMS = (
    "verbalized_confidence",
    "p_natural",
    "p_visual",
    "pik",
    "dualread",
    "bicr",
)


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def paired_rows(real_path: Path, hard_path: Path) -> tuple[list[dict], list[dict]]:
    real = {str(row["qa_id"]): row for row in read_jsonl(real_path)}
    hard = {str(row["qa_id"]): row for row in read_jsonl(hard_path)}
    if set(real) != set(hard):
        raise ValueError(
            f"real/hard QA sets differ: real-only={len(set(real) - set(hard))}, "
            f"hard-only={len(set(hard) - set(real))}"
        )
    keys = sorted(real)
    rr = [dict(real[key]) for key in keys]
    hh = [dict(hard[key]) for key in keys]
    for left, right in zip(rr, hh):
        if left["question"] != right["question"]:
            raise ValueError(f"question mismatch for {left['qa_id']}")
        if left["image_id"] == right["image_id"]:
            raise ValueError(f"counterfactual image is unchanged for {left['qa_id']}")
        if canonicalize(left["gold"], left.get("answer_type")) == canonicalize(
            right["gold"], right.get("answer_type")
        ):
            raise ValueError(f"counterfactual gold is unchanged for {left['qa_id']}")
    return rr, hh


def attach_bicr(
    rr: list[dict],
    hh: list[dict],
    *,
    real_features: Path,
    hard_features: Path,
    checkpoint: Path,
) -> None:
    real_scores = score_pik(real_features, checkpoint)
    hard_scores = score_pik(hard_features, checkpoint)
    for condition, rows, scores in (("real", rr, real_scores), ("hard", hh, hard_scores)):
        for row in rows:
            key = str(row["qa_id"])
            if key not in scores:
                raise ValueError(f"BICR {condition} score missing for {key}")
            row["bicr"] = float(scores[key]["pik_temperature_scaled"])
            if int(scores[key]["z"]) != int(row["z"]):
                raise ValueError(f"BICR cached-label mismatch for {key} ({condition})")


def summarize_subset(
    rr: list[dict],
    hh: list[dict],
    mask: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict:
    source = np.asarray([str(row["image_id"]) for row in rr], object)
    donor = np.asarray([str(row["image_id"]) for row in hh], object)
    selected_source = source[mask]
    selected_donor = donor[mask]
    result = {
        "rows": int(mask.sum()),
        "source_images": len(set(selected_source.tolist())),
        "donor_images": len(set(selected_donor.tolist())),
        "systems": {},
    }
    per_item: dict[str, np.ndarray] = {}
    for offset, system in enumerate(SYSTEMS):
        real_c = np.asarray([float(row[system]) for row in rr], float)[mask]
        hard_c = np.asarray([float(row[system]) for row in hh], float)[mask]
        concordance = comparison(real_c, hard_c)
        per_item[system] = concordance
        result["systems"][system] = {
            "ccg": cluster_mean(
                concordance,
                selected_source,
                n_boot=n_boot,
                seed=seed + offset,
            ),
            "mean_confidence_drop": cluster_mean(
                real_c - hard_c,
                selected_source,
                n_boot=n_boot,
                seed=seed + 20 + offset,
            ),
            "tie_rate": float(np.mean(real_c == hard_c)) if len(real_c) else None,
        }
    for offset, comparator in enumerate(("verbalized_confidence", "bicr")):
        delta = per_item["dualread"] - per_item[comparator]
        result[f"paired_delta_dualread_minus_{comparator}"] = cluster_mean(
            delta,
            selected_source,
            n_boot=n_boot,
            seed=seed + 100 + offset,
        )
    result["powered_at_30_source_and_donor_images"] = (
        result["source_images"] >= 30 and result["donor_images"] >= 30
    )
    return result


def evaluate_seed(
    rr: list[dict],
    hh: list[dict],
    *,
    n_boot: int,
    seed: int,
) -> tuple[dict, list[dict]]:
    real_z = np.asarray([int(row["z"]) for row in rr], int)
    hard_z = np.asarray([int(row["z"]) for row in hh], int)
    decisive = (real_z == 1) & (hard_z == 0)
    real_canon = np.asarray(
        [canonicalize(row.get("parsed_answer"), row.get("answer_type")) for row in rr],
        object,
    )
    hard_canon = np.asarray(
        [canonicalize(row.get("parsed_answer"), row.get("answer_type")) for row in hh],
        object,
    )
    real_norm = np.asarray([normalize_text(row.get("parsed_answer")) for row in rr], object)
    hard_norm = np.asarray([normalize_text(row.get("parsed_answer")) for row in hh], object)
    same_canonical = decisive & (real_canon != "") & (real_canon == hard_canon)
    same_normalized_surface = decisive & (real_norm != "") & (real_norm == hard_norm)

    subsets = {
        "natural_decisive": decisive,
        "same_canonical_answer_decisive": same_canonical,
        "same_normalized_answer_decisive": same_normalized_surface,
    }
    result = {
        "all_counterfactual_rows": len(rr),
        "decisive_rows": int(decisive.sum()),
        "same_canonical_answer_rows": int(same_canonical.sum()),
        "same_normalized_answer_rows": int(same_normalized_surface.sum()),
        "same_canonical_share_of_decisive": (
            float(same_canonical.sum() / decisive.sum()) if decisive.any() else None
        ),
        "same_normalized_share_of_decisive": (
            float(same_normalized_surface.sum() / decisive.sum()) if decisive.any() else None
        ),
        "subsets": {},
    }
    for offset, (name, mask) in enumerate(subsets.items()):
        result["subsets"][name] = summarize_subset(
            rr,
            hh,
            mask,
            n_boot=n_boot,
            seed=seed + offset * 1000,
        )

    item_rows = []
    for index, (real, hard) in enumerate(zip(rr, hh)):
        if not decisive[index]:
            continue
        item = {
            "qa_id": str(real["qa_id"]),
            "question": real["question"],
            "family": real.get("family"),
            "answer_type": real.get("answer_type"),
            "source_image_id": str(real["image_id"]),
            "donor_image_id": str(hard["image_id"]),
            "source_gold": real["gold"],
            "donor_gold": hard["gold"],
            "source_answer": real.get("parsed_answer"),
            "donor_answer": hard.get("parsed_answer"),
            "same_canonical_answer": bool(same_canonical[index]),
            "same_normalized_answer": bool(same_normalized_surface[index]),
        }
        for system in SYSTEMS:
            real_value = float(real[system])
            hard_value = float(hard[system])
            item[f"{system}_real"] = real_value
            item[f"{system}_hardneg"] = hard_value
            item[f"{system}_drop"] = real_value - hard_value
            item[f"{system}_ccg_item"] = float(
                comparison(np.asarray([real_value]), np.asarray([hard_value]))[0]
            )
        item_rows.append(item)
    return result, item_rows


def mean_std(values: list[float]) -> dict:
    array = np.asarray(values, float)
    return {
        "mean": float(array.mean()),
        "std_sample": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "values": [float(value) for value in array],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ccg-root",
        type=Path,
        default=EXP / "artifacts/natural_visual_verifier/qwen_hardneg_ccg_fourgpu_3seed_v1",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=EXP / "artifacts/natural_visual_verifier/ccg_strict_controls_v1",
    )
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260722)
    args = parser.parse_args()

    configurations = {
        43: {
            "real_features": EXP / "artifacts/natural_visual_verifier/bicr_features_v1/slake_test",
            "hard_features": EXP / "medgemma_probe/grounding_pilot/qwen_seed43/hardneg_prompt_features_seed43/slake_test",
            "checkpoint": EXP / "artifacts/natural_visual_verifier/bicr_baseline_v1/bicr/best_model.pt",
        },
        17: {
            "real_features": EXP / "artifacts/natural_visual_verifier/bicr_features_seed17_v1/slake_test",
            "hard_features": EXP / "medgemma_probe/grounding_pilot/qwen_seed43/hardneg_prompt_features_seed17/slake_test",
            "checkpoint": EXP / "artifacts/natural_visual_verifier/bicr_baseline_seed17_v1/bicr/best_model.pt",
        },
        29: {
            "real_features": EXP / "artifacts/natural_visual_verifier/bicr_features_seed29_v1/slake_test",
            "hard_features": EXP / "medgemma_probe/grounding_pilot/qwen_seed43/hardneg_prompt_features_seed29/slake_test",
            "checkpoint": EXP / "artifacts/natural_visual_verifier/bicr_baseline_seed29_v1/bicr/best_model.pt",
        },
    }
    for seed in SEEDS:
        for name, path in configurations[seed].items():
            if not path.exists():
                raise FileNotFoundError(f"seed {seed} {name}: {path}")

    args.output.mkdir(parents=True, exist_ok=True)
    per_seed = {}
    input_hashes = {}
    for index, seed in enumerate(SEEDS):
        real_path = args.ccg_root / f"seed{seed}_real.jsonl"
        hard_path = args.ccg_root / f"seed{seed}_hardneg.jsonl"
        if not real_path.is_file() or not hard_path.is_file():
            raise FileNotFoundError(f"missing cached CCG rows for seed {seed}")
        input_hashes[f"seed{seed}_real"] = sha256(real_path)
        input_hashes[f"seed{seed}_hardneg"] = sha256(hard_path)
        input_hashes[f"seed{seed}_bicr_head"] = sha256(configurations[seed]["checkpoint"])
        rr, hh = paired_rows(real_path, hard_path)
        attach_bicr(rr, hh, **configurations[seed])
        result, items = evaluate_seed(
            rr,
            hh,
            n_boot=args.n_bootstrap,
            seed=args.seed + index * 10_000,
        )
        per_seed[str(seed)] = result
        write_jsonl(args.output / f"seed{seed}_decisive_items.jsonl", items)

    aggregate = {}
    for subset in (
        "natural_decisive",
        "same_canonical_answer_decisive",
        "same_normalized_answer_decisive",
    ):
        aggregate[subset] = {}
        for system in SYSTEMS:
            aggregate[subset][f"{system}_ccg"] = mean_std([
                per_seed[str(seed)]["subsets"][subset]["systems"][system]["ccg"]["point"]
                for seed in SEEDS
            ])
        aggregate[subset]["paired_delta_dualread_minus_verbalized_confidence"] = mean_std([
            per_seed[str(seed)]["subsets"][subset][
                "paired_delta_dualread_minus_verbalized_confidence"
            ]["point"]
            for seed in SEEDS
        ])
        aggregate[subset]["paired_delta_dualread_minus_bicr"] = mean_std([
            per_seed[str(seed)]["subsets"][subset]["paired_delta_dualread_minus_bicr"]["point"]
            for seed in SEEDS
        ])

    result = {
        "schema": "qwen_ccg_strict_cached_controls_v1",
        "analysis_class": "CACHED_CONFIRMATORY_CONTROL_NO_INFERENCE_NO_FITTING",
        "actor_seeds": list(SEEDS),
        "counterfactual": "same_question_different_natural_image_different_gold",
        "definitions": {
            "decisive": "z_real=1 and z_hardneg=0 under natural generation",
            "same_canonical_answer": "correct_v2 canonicalized generated answers are non-empty and equal",
            "same_normalized_answer": "normalized generated answer surfaces are non-empty and equal",
            "scope_limit": "same-answer controls answer identity, not preceding reasoning or generation dynamics",
            "bicr": "frozen official-style BICR head applied to prompt-final real/hard-negative states",
        },
        "statistics": {
            "bootstrap": "paired source-image-cluster bootstrap",
            "n_bootstrap": args.n_bootstrap,
            "seed": args.seed,
            "power_flag": "at least 30 source and 30 donor images",
        },
        "per_seed": per_seed,
        "aggregate": aggregate,
        "input_hashes": input_hashes,
    }
    result_path = args.output / "result.json"
    temporary = result_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, result_path)

    lines = [
        "# Strict cached controls for CCG-AUC",
        "",
        "No actor inference or head fitting was performed. Same-answer CCG controls answer identity but not reasoning text; answer-fixed replay is a separate experiment.",
        "",
        "| subset | rows (43/17/29) | DualRead | RLVR token | BICR | Dual-token | Dual-BICR |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for subset in aggregate:
        value = aggregate[subset]
        row_counts = "/".join(str(per_seed[str(seed)]["subsets"][subset]["rows"]) for seed in SEEDS)
        def show(name: str) -> str:
            metric = value[name]
            return f"{metric['mean']:.3f}+-{metric['std_sample']:.3f}"
        lines.append(
            f"| {subset} | {row_counts} | {show('dualread_ccg')} | "
            f"{show('verbalized_confidence_ccg')} | {show('bicr_ccg')} | "
            f"{show('paired_delta_dualread_minus_verbalized_confidence')} | "
            f"{show('paired_delta_dualread_minus_bicr')} |"
        )
    lines.extend(["", "## Per-seed same-canonical-answer control", ""])
    lines.append("| seed | rows | source images | donor images | DualRead [95% CI] | token | BICR [95% CI] | powered |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---|")
    for seed in SEEDS:
        subset = per_seed[str(seed)]["subsets"]["same_canonical_answer_decisive"]
        dual = subset["systems"]["dualread"]["ccg"]
        token = subset["systems"]["verbalized_confidence"]["ccg"]
        bicr = subset["systems"]["bicr"]["ccg"]
        lines.append(
            f"| {seed} | {subset['rows']} | {subset['source_images']} | {subset['donor_images']} | "
            f"{dual['point']:.3f} [{dual['ci']['lo']:.3f},{dual['ci']['hi']:.3f}] | "
            f"{token['point']:.3f} | {bicr['point']:.3f} [{bicr['ci']['lo']:.3f},{bicr['ci']['hi']:.3f}] | "
            f"{subset['powered_at_30_source_and_donor_images']} |"
        )
    (args.output / "RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"result": str(result_path), "aggregate": aggregate}, indent=2))


if __name__ == "__main__":
    main()
