#!/usr/bin/env python3
"""Analyze paired OOD CCG runs with frozen SLAKE-fitted readers.

The input evaluation manifest contains matched ``::real`` and ``::hard``
conditions generated with the same actor prompt and decoder.  CCG is evaluated
only where that actor is correct on the real image and incorrect on the hard
negative.  Strict CCG additionally requires the same non-empty canonical
answer in both conditions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiment"
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(ROOT))

from scripts.ood_reliability_metrics import (  # noqa: E402
    Dataset,
    standard_hidden_scores,
)
from src.data.correct_v2 import canonicalize  # noqa: E402

SEEDS = (43, 17, 29)
METHODS = (
    "base",
    "rlvr",
    "rlcr",
    "dcpo",
    "vl_calibration",
    "bicr",
    "p_visual",
    "dualread",
)
METHOD_NAMES = {
    "base": "Base",
    "rlvr": "RLVR",
    "rlcr": "RLCR",
    "dcpo": "DCPO",
    "vl_calibration": "VL-Cal.",
    "bicr": "BICR",
    "p_visual": "P-Visual",
    "dualread": "DualRead",
}
DATASET_NAMES = {
    "pathvqa": "PathVQA",
    "vqamed2019": "VQA-Med 2019",
    "vqa_rad": "VQA-RAD",
}


def read_jsonl(path: Path) -> list[dict]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    qa_ids = [str(row["qa_id"]) for row in rows]
    if len(qa_ids) != len(set(qa_ids)):
        raise ValueError(f"duplicate qa_id in {path}")
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_confidence(row: dict, field: str, valid_field: str) -> float:
    if not bool(row.get(valid_field, False)):
        return 0.5
    value = float(row[field])
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        return 0.5
    return value


def load_verbalized(
    evaluation_root: Path,
    backbone: str,
    method: str,
    seed: int,
) -> dict[str, dict]:
    path = (
        evaluation_root
        / backbone
        / "main"
        / method
        / f"seed{seed}"
        / "predictions.jsonl"
    )
    rows = read_jsonl(path)
    result = {}
    for row in rows:
        result[str(row["qa_id"])] = {
            "confidence": valid_confidence(row, "c", "conf_valid"),
            "z": int(row["z"]),
            "answer": str(row.get("pred", "")),
            "source": str(path.resolve()),
            "source_sha256": sha256_file(path),
        }
    return result


def load_hidden(
    evaluation_root: Path,
    backbone: str,
    seed: int,
) -> dict[str, dict[str, dict]]:
    dataset = Dataset(
        slug="ood_ccg_paired",
        title="OOD CCG paired",
        kind="standard",
        root=evaluation_root,
        tag="main",
    )
    bicr, p_visual, dualread, metadata, feature_root = standard_hidden_scores(
        dataset,
        backbone,
        seed,
    )
    qa_ids = [str(row["qa_id"]) for row in metadata]
    z = [int(row["z"]) for row in metadata]
    answers = [str(row.get("parsed_answer", "")) for row in metadata]
    token = [
        valid_confidence(row, "verbalized_confidence", "confidence_valid")
        for row in metadata
    ]
    arrays = {
        "rlvr": np.asarray(token, dtype=np.float64),
        "bicr": np.asarray(bicr, dtype=np.float64),
        "p_visual": np.asarray(p_visual, dtype=np.float64),
        "dualread": np.asarray(dualread, dtype=np.float64),
    }
    source_files = sorted(feature_root.glob("shard_*_of_*/chunk_*.jsonl"))
    source_hash = hashlib.sha256(
        "\n".join(
            f"{path.resolve()}:{sha256_file(path)}" for path in source_files
        ).encode("utf-8")
    ).hexdigest()
    result: dict[str, dict[str, dict]] = {}
    for method, values in arrays.items():
        if len(values) != len(metadata):
            raise ValueError(f"{method} hidden-score length mismatch")
        result[method] = {
            qa_id: {
                "confidence": float(values[index]),
                "z": z[index],
                "answer": answers[index],
                "source": str(feature_root.resolve()),
                "source_sha256": source_hash,
            }
            for index, qa_id in enumerate(qa_ids)
        }
    return result


def pair_index(manifest_rows: list[dict]) -> dict[str, dict[str, dict]]:
    index: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in manifest_rows:
        pair_id = str(row["pair_qa_id"])
        condition = str(row["condition"])
        if condition not in {"real", "hard_negative"}:
            raise ValueError(f"unexpected condition: {condition}")
        if condition in index[pair_id]:
            raise ValueError(f"duplicate pair condition: {pair_id}/{condition}")
        index[pair_id][condition] = row
    incomplete = [
        pair_id
        for pair_id, conditions in index.items()
        if set(conditions) != {"real", "hard_negative"}
    ]
    if incomplete:
        raise ValueError(f"incomplete pairs: {incomplete[:3]}")
    return dict(index)


def canonical_answer(answer: str, answer_type: str) -> str:
    return canonicalize(answer, answer_type).strip()


def bootstrap_cluster_ci(
    values: np.ndarray,
    clusters: np.ndarray,
    *,
    seed: int,
    draws: int,
) -> list[float] | None:
    if len(values) == 0:
        return None
    unique = np.asarray(sorted(set(str(value) for value in clusters)))
    sums = np.asarray(
        [values[clusters == cluster].sum() for cluster in unique],
        dtype=np.float64,
    )
    counts = np.asarray(
        [(clusters == cluster).sum() for cluster in unique],
        dtype=np.int64,
    )
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(unique), size=(draws, len(unique)))
    estimates = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return [
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    ]


def evaluate(
    predictions: dict[str, dict],
    pairs: dict[str, dict[str, dict]],
    *,
    dataset: str,
    bootstrap_seed: int,
    bootstrap_draws: int,
) -> tuple[dict, list[dict]]:
    details: list[dict] = []
    expected_pair_ids = [
        pair_id
        for pair_id, conditions in pairs.items()
        if str(conditions["real"]["dataset_slug"]) == dataset
    ]
    for pair_id in expected_pair_ids:
        conditions = pairs[pair_id]
        real_qid = str(conditions["real"]["qa_id"])
        hard_qid = str(conditions["hard_negative"]["qa_id"])
        if real_qid not in predictions or hard_qid not in predictions:
            raise KeyError(f"prediction pair missing: {pair_id}")
        real = predictions[real_qid]
        hard = predictions[hard_qid]
        decisive = int(real["z"]) == 1 and int(hard["z"]) == 0
        answer_type = str(conditions["real"]["answer_type"])
        real_answer = canonical_answer(real["answer"], answer_type)
        hard_answer = canonical_answer(hard["answer"], answer_type)
        strict = decisive and bool(real_answer) and real_answer == hard_answer
        difference = float(real["confidence"]) - float(hard["confidence"])
        value = 1.0 if difference > 0 else (0.5 if difference == 0 else 0.0)
        details.append(
            {
                "dataset": dataset,
                "pair_qa_id": pair_id,
                "source_image_id": str(
                    conditions["real"]["source_image_id"]
                ),
                "answer_type": answer_type,
                "z_real": int(real["z"]),
                "z_hard": int(hard["z"]),
                "decisive": decisive,
                "strict_same_answer": strict,
                "answer_real": real_answer,
                "answer_hard": hard_answer,
                "confidence_real": float(real["confidence"]),
                "confidence_hard": float(hard["confidence"]),
                "confidence_drop": difference,
                "ccg_pair_value": value,
            }
        )

    result = {
        "candidate_pairs": len(details),
        "candidate_source_images": len(
            {row["source_image_id"] for row in details}
        ),
    }
    for scope, flag in (
        ("natural", "decisive"),
        ("strict", "strict_same_answer"),
    ):
        selected = [row for row in details if row[flag]]
        values = np.asarray(
            [row["ccg_pair_value"] for row in selected],
            dtype=np.float64,
        )
        drops = np.asarray(
            [row["confidence_drop"] for row in selected],
            dtype=np.float64,
        )
        clusters = np.asarray(
            [row["source_image_id"] for row in selected],
            dtype=str,
        )
        result[scope] = {
            "n": len(selected),
            "source_images": len(set(clusters.tolist())),
            "ccg_auc": float(values.mean()) if len(values) else None,
            "ccg_auc_cluster_ci95": bootstrap_cluster_ci(
                values,
                clusters,
                seed=bootstrap_seed + (0 if scope == "natural" else 1),
                draws=bootstrap_draws,
            ),
            "mean_confidence_drop": (
                float(drops.mean()) if len(drops) else None
            ),
            "mean_confidence_drop_cluster_ci95": bootstrap_cluster_ci(
                drops,
                clusters,
                seed=bootstrap_seed + (2 if scope == "natural" else 3),
                draws=bootstrap_draws,
            ),
        }
    return result, details


def aggregate_method(per_seed: dict[str, dict]) -> dict:
    result: dict[str, dict | int] = {"seeds": len(per_seed)}
    for scope in ("natural", "strict"):
        values = [
            row[scope]["ccg_auc"]
            for row in per_seed.values()
            if row[scope]["ccg_auc"] is not None
        ]
        sizes = [row[scope]["n"] for row in per_seed.values()]
        images = [row[scope]["source_images"] for row in per_seed.values()]
        result[scope] = {
            "ccg_auc_mean": float(statistics.mean(values)) if values else None,
            "ccg_auc_std": (
                float(statistics.stdev(values)) if len(values) > 1 else None
            ),
            "n_mean": float(statistics.mean(sizes)) if sizes else 0.0,
            "n_range": [min(sizes), max(sizes)] if sizes else [0, 0],
            "source_images_mean": (
                float(statistics.mean(images)) if images else 0.0
            ),
            "source_images_range": (
                [min(images), max(images)] if images else [0, 0]
            ),
        }
    return result


def paired_delta_vs_rlvr(
    detail_by_method: dict[str, dict[str, list[dict]]],
    *,
    draws: int,
    seed: int,
) -> dict:
    output = {}
    for method in ("bicr", "p_visual", "dualread"):
        seed_rows = {}
        for seed_text in detail_by_method[method]:
            ours = {
                row["pair_qa_id"]: row
                for row in detail_by_method[method][seed_text]
            }
            token = {
                row["pair_qa_id"]: row
                for row in detail_by_method["rlvr"][seed_text]
            }
            for scope, flag in (
                ("natural", "decisive"),
                ("strict", "strict_same_answer"),
            ):
                selected = [
                    pair_id
                    for pair_id, row in ours.items()
                    if row[flag] and token[pair_id][flag]
                ]
                values = np.asarray(
                    [
                        ours[pair_id]["ccg_pair_value"]
                        - token[pair_id]["ccg_pair_value"]
                        for pair_id in selected
                    ],
                    dtype=np.float64,
                )
                clusters = np.asarray(
                    [ours[pair_id]["source_image_id"] for pair_id in selected],
                    dtype=str,
                )
                seed_rows.setdefault(seed_text, {})[scope] = {
                    "n": len(selected),
                    "delta_ccg_auc": (
                        float(values.mean()) if len(values) else None
                    ),
                    "cluster_ci95": bootstrap_cluster_ci(
                        values,
                        clusters,
                        seed=seed + int(seed_text) + (0 if scope == "natural" else 1),
                        draws=draws,
                    ),
                }
        output[method] = seed_rows
    return output


def metric_text(block: dict) -> str:
    mean = block["ccg_auc_mean"]
    std = block["ccg_auc_std"]
    if mean is None:
        return "--"
    if std is None:
        return f"{mean:.3f}"
    return f"{mean:.3f}_{{\\pm{std:.3f}}}"


def latex_table(dataset: str, backbone_results: dict) -> str:
    lines = [
        "\\begin{table}[!t]",
        "\\centering\\footnotesize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\renewcommand{\\arraystretch}{1.04}",
        "\\begin{tabular}{@{}lcc@{}}",
        "\\toprule",
        "Method & Natural CCG-AUC$\\uparrow$ & Strict CCG-AUC$\\uparrow$\\\\",
        "\\midrule",
    ]
    for backbone, title in (
        ("qwen", "Qwen3VL-2B"),
        ("medgemma", "MedGemma1.5-4B"),
    ):
        lines.append(
            f"\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{{title}}}}}\\\\"
        )
        available = backbone_results[backbone]
        natural_values = {
            method: available[method]["aggregate"]["natural"]["ccg_auc_mean"]
            for method in METHODS
            if method in available
        }
        strict_values = {
            method: available[method]["aggregate"]["strict"]["ccg_auc_mean"]
            for method in METHODS
            if method in available
        }
        natural_best = max(
            (value for value in natural_values.values() if value is not None),
            default=None,
        )
        strict_best = max(
            (value for value in strict_values.values() if value is not None),
            default=None,
        )
        for method in METHODS:
            if method not in available:
                continue
            natural = metric_text(available[method]["aggregate"]["natural"])
            strict = metric_text(available[method]["aggregate"]["strict"])
            if (
                natural_best is not None
                and natural_values[method] is not None
                and abs(natural_values[method] - natural_best) < 5e-7
            ):
                natural = f"\\mathbf{{{natural}}}"
            if (
                strict_best is not None
                and strict_values[method] is not None
                and abs(strict_values[method] - strict_best) < 5e-7
            ):
                strict = f"\\mathbf{{{strict}}}"
            name = (
                "\\textbf{DualRead}"
                if method == "dualread"
                else METHOD_NAMES[method]
            )
            lines.append(f"{name} & ${natural}$ & ${strict}$\\\\")
        if backbone == "qwen":
            lines.append("\\addlinespace[2pt]")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            (
                "\\caption{OOD counterfactual confidence grounding on "
                f"{DATASET_NAMES[dataset]}. Real and hard-negative conditions "
                "use identical prompts and decoding. Natural CCG is evaluated "
                "on actor-specific decisive pairs; Strict additionally fixes "
                "the canonical answer text. Mean$_{\\pm\\mathrm{std}}$ over "
                "three seeds (Base: one run). Pair counts and clustered "
                "confidence intervals are reported in the supplement text.}"
            ),
            f"\\label{{tab:ccg_{dataset}}}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    args = parser.parse_args()

    manifest_rows = read_jsonl(args.manifest)
    pairs = pair_index(manifest_rows)
    datasets = sorted(
        {str(row["dataset_slug"]) for row in manifest_rows}
    )
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    results = {
        "schema": "ood_ccg_results_v1",
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "evaluation_root": str(args.evaluation_root.resolve()),
        "bootstrap": {
            "draws": args.bootstrap_draws,
            "cluster": "source_image_id",
            "interval": "percentile 95%",
        },
        "datasets": {},
    }
    all_details: list[dict] = []
    for dataset_index, dataset in enumerate(datasets):
        results["datasets"][dataset] = {}
        for backbone_index, backbone in enumerate(("qwen", "medgemma")):
            hidden = {
                seed: load_hidden(args.evaluation_root, backbone, seed)
                for seed in SEEDS
            }
            system_predictions: dict[str, dict[int, dict[str, dict]]] = {
                "base": {
                    43: load_verbalized(
                        args.evaluation_root, backbone, "base", 43
                    )
                }
            }
            for method in ("rlcr", "dcpo", "vl_calibration"):
                system_predictions[method] = {
                    seed: load_verbalized(
                        args.evaluation_root, backbone, method, seed
                    )
                    for seed in SEEDS
                }
            for method in ("rlvr", "bicr", "p_visual", "dualread"):
                system_predictions[method] = {
                    seed: hidden[seed][method] for seed in SEEDS
                }

            backbone_result: dict[str, dict] = {}
            detail_by_method: dict[str, dict[str, list[dict]]] = {}
            for method in METHODS:
                per_seed = {}
                detail_by_method[method] = {}
                for seed, predictions in system_predictions[method].items():
                    block, details = evaluate(
                        predictions,
                        pairs,
                        dataset=dataset,
                        bootstrap_seed=(
                            20260728
                            + dataset_index * 1000
                            + backbone_index * 100
                            + seed
                        ),
                        bootstrap_draws=args.bootstrap_draws,
                    )
                    per_seed[str(seed)] = block
                    detail_by_method[method][str(seed)] = details
                    all_details.extend(
                        {
                            **row,
                            "backbone": backbone,
                            "method": method,
                            "seed": seed,
                        }
                        for row in details
                    )
                backbone_result[method] = {
                    "per_seed": per_seed,
                    "aggregate": aggregate_method(per_seed),
                }
            backbone_result["paired_delta_vs_rlvr"] = paired_delta_vs_rlvr(
                detail_by_method,
                draws=args.bootstrap_draws,
                seed=20260728 + dataset_index * 1000 + backbone_index * 100,
            )
            results["datasets"][dataset][backbone] = backbone_result

    results_path = output_root / "results.json"
    results_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    details_path = output_root / "per_pair.jsonl"
    details_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in all_details
        ),
        encoding="utf-8",
    )
    for dataset in datasets:
        table = latex_table(dataset, results["datasets"][dataset])
        (output_root / f"table_{dataset}.tex").write_text(
            table,
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "results": str(results_path),
                "results_sha256": sha256_file(results_path),
                "per_pair": str(details_path),
                "per_pair_sha256": sha256_file(details_path),
                "datasets": datasets,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
