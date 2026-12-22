#!/usr/bin/env python3
"""Build the frozen SC@K/DualRead compute--reliability Pareto analysis.

No new actor inference or readout fitting is performed.  SC@1/2/4/8 are
prefixes of the already frozen eight completions.  Each SC score receives only
a scalar Platt calibration on SLAKE validation.  The optional hybrid uses the
predeclared equal-logit fusion, so no K-specific stacker is selected on test.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from scripts.compare_locked_reliability_systems import tie_aware_aurc  # noqa: E402
from src.data.correct_v2 import canonicalize  # noqa: E402
from src.data.parser import parse_output  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402

KS = (1, 2, 4, 8)
BASE_SEED = 20260720 + 91000


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def by_key(path: Path) -> dict[str, dict]:
    result = {str(row["qa_id"]): row for row in rows(path)}
    if len(result) != len(rows(path)):
        raise ValueError(f"duplicate QA IDs in {path}")
    return result


def samples(root: Path, split: str) -> dict[str, dict]:
    paths = sorted(root.glob(f"{split}.shard*.jsonl"))
    if len(paths) != 2:
        raise ValueError(f"expected two sample shards for {split}: {paths}")
    output = {}
    for path in paths:
        for row in rows(path):
            key = str(row["qa_id"])
            if key in output or len(row.get("completions", [])) != 8:
                raise ValueError(f"invalid SC row {key} in {path}")
            output[key] = row
    return output


def raw_agreement(greedy: dict[str, dict], sampled: dict[str, dict], k: int) -> np.ndarray:
    if set(greedy) != set(sampled):
        raise ValueError(
            f"greedy/sample mismatch missing={len(set(greedy)-set(sampled))} "
            f"extra={len(set(sampled)-set(greedy))}"
        )
    output = []
    for key in sorted(greedy):
        row = greedy[key]
        answer_type = str(row["answer_type"])
        target = canonicalize(str(row.get("parsed_answer") or ""), answer_type)
        matches = 0
        for completion in sampled[key]["completions"][:k]:
            parsed = parse_output(completion)
            if parsed.answer_valid:
                answer = canonicalize(parsed.answer or "", answer_type)
                matches += int(bool(target) and answer == target)
        output.append(matches / k)
    return np.asarray(output, np.float64)


def raw_logit(value: np.ndarray, k: int) -> np.ndarray:
    epsilon = 1.0 / (2.0 * k)
    clipped = np.clip(value, epsilon, 1.0 - epsilon)
    return np.log(clipped) - np.log1p(-clipped)


def fit_platt(raw: np.ndarray, z: np.ndarray, k: int) -> tuple[float, float, dict]:
    x = raw_logit(raw, k)

    def objective(theta: np.ndarray) -> float:
        slope = float(np.exp(theta[0]))
        logits = slope * x + float(theta[1])
        return float(np.mean(
            np.maximum(logits, 0.0) - logits * z + np.log1p(np.exp(-np.abs(logits)))
        ))

    result = minimize(
        objective, np.asarray([0.0, 0.0]), method="L-BFGS-B",
        bounds=[(-5.0, 5.0), (-10.0, 10.0)],
    )
    if not result.success:
        raise RuntimeError(result.message)
    slope, intercept = float(np.exp(result.x[0])), float(result.x[1])
    return slope, intercept, {
        "slope": slope,
        "intercept": intercept,
        "validation_bce": float(result.fun),
        "rows": int(len(z)),
        "endpoint_clip": 1.0 / (2.0 * k),
    }


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def calibrated(raw: np.ndarray, k: int, slope: float, intercept: float) -> np.ndarray:
    return sigmoid(slope * raw_logit(raw, k) + intercept)


def fuse(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    epsilon = 1e-6
    left = np.clip(left, epsilon, 1.0 - epsilon)
    right = np.clip(right, epsilon, 1.0 - epsilon)
    return sigmoid(0.5 * ((np.log(left)-np.log1p(-left)) + (np.log(right)-np.log1p(-right))))


def metric(c: np.ndarray, z: np.ndarray) -> dict:
    unique, counts = np.unique(c, return_counts=True)
    aurc = tie_aware_aurc(c, z)
    return {
        "n": int(len(z)),
        "accuracy_actor_frozen": float(z.mean()),
        "auroc": float(M.auroc(c, z)),
        "brier": float(M.brier(c, z)),
        "aurc_tie_aware": float(aurc),
        "eaurc_tie_aware": float(aurc - M.aurc_optimal(z)),
        "ece15_equal_width": float(M.ece_10(c, z, n_bins=15)),
        "unique_confidence_values": int(len(unique)),
        "largest_tie_mass": float(counts.max() / len(c)),
    }


def core(c: np.ndarray, z: np.ndarray) -> dict[str, float]:
    return {
        "auroc": float(M.auroc(c, z)),
        "brier": float(M.brier(c, z)),
        "aurc_tie_aware": float(tie_aware_aurc(c, z)),
    }


def bootstrap_diff(
    left: np.ndarray, right: np.ndarray, z: np.ndarray, clusters: np.ndarray, seed: int,
    n_boot: int,
) -> dict:
    unique = np.unique(clusters)
    grouped = {key: np.flatnonzero(clusters == key) for key in unique}
    rng = np.random.default_rng(seed)
    values = {name: [] for name in ("auroc", "brier", "aurc_tie_aware")}
    for _ in range(n_boot):
        sampled = rng.choice(unique, len(unique), replace=True)
        index = np.concatenate([grouped[key] for key in sampled])
        if len(np.unique(z[index])) < 2:
            continue
        l, r = core(left[index], z[index]), core(right[index], z[index])
        for name in values:
            values[name].append(l[name] - r[name])
    l, r = core(left, z), core(right, z)
    return {
        name: {
            "point": float(l[name] - r[name]),
            "ci_low": float(np.quantile(value, 0.025)),
            "ci_high": float(np.quantile(value, 0.975)),
            "valid_replicates": len(value),
        }
        for name, value in ((name, np.asarray(value)) for name, value in values.items())
    }


def qwen_spec(seed: int) -> dict:
    suffix = "v1_1" if seed == 43 else f"seed{seed}_exact4gpu_v1"
    formal = "formal_result_v1_1" if seed == 43 else f"formal_result_seed{seed}_exact4gpu_v1"
    dual = "dual_state_v1" if seed == 43 else f"dual_state_seed{seed}_exact4gpu_v1"
    pik = "bicr_baseline_v1/pik" if seed == 43 else f"pik_seed{seed}_exact4gpu_v1"
    root = EXP / "artifacts/natural_visual_verifier"
    return {
        "name": f"qwen_seed{seed}",
        "samples": root / f"self_consistency_{suffix}/samples",
        "validation_greedy": root / f"{formal}/validation_predictions.jsonl",
        "validation_pik": root / f"{pik}/slake_validation_predictions.jsonl",
        "test_greedy": root / f"self_consistency_{suffix}/slake_test_predictions.jsonl",
        "test_dual": root / f"{dual}/slake_test_predictions.jsonl",
        "ood_greedy": root / f"self_consistency_{suffix}/vqa_rad_600_predictions.jsonl",
        "ood_dual": root / f"{dual}/vqa_rad_600_predictions.jsonl",
    }


def medgemma_spec() -> dict:
    run = EXP / "medgemma_probe/dualread_runs/medgemma_dualread_existing_rlvr_seed43_gpu23_v2"
    sc = EXP / "medgemma_probe/self_consistency/medgemma_rlvr_seed43_sc8_v1"
    return {
        "name": "medgemma_seed43",
        "samples": sc / "samples",
        "validation_greedy": run / "dualread/slake_validation/predictions.jsonl",
        "validation_dual": run / "dualread/slake_validation/predictions.jsonl",
        "test_greedy": run / "dualread/slake_test/predictions.jsonl",
        "test_dual": run / "dualread/slake_test/predictions.jsonl",
        "ood_greedy": run / "dualread/vqa_rad_600/predictions.jsonl",
        "ood_dual": run / "dualread/vqa_rad_600/predictions.jsonl",
    }


def aligned_arrays(path: Path) -> tuple[list[str], dict[str, dict]]:
    data = by_key(path)
    return sorted(data), data


def evaluate(spec: dict, n_boot: int) -> dict:
    val_keys, val = aligned_arrays(spec["validation_greedy"])
    if "validation_dual" in spec:
        val_dual_rows = by_key(spec["validation_dual"])
        val_dual = np.asarray([val_dual_rows[key]["dualread"] for key in val_keys], float)
    else:
        pik = by_key(spec["validation_pik"])
        val_dual = fuse(
            np.asarray([val[key]["p_visual"] for key in val_keys], float),
            np.asarray([pik[key]["pik_temperature_scaled"] for key in val_keys], float),
        )
    val_z = np.asarray([val[key]["z"] for key in val_keys], int)
    val_samples = samples(spec["samples"], "slake_validation")

    calibration = {}
    parameters = {}
    for k in KS:
        raw = raw_agreement(val, val_samples, k)
        slope, intercept, audit = fit_platt(raw, val_z, k)
        parameters[k] = (slope, intercept)
        calibration[str(k)] = audit

    result = {"name": spec["name"], "calibration": calibration, "evaluations": {}}
    for split_offset, (split, greedy_key, dual_key, sample_split) in enumerate((
        ("slake_test", "test_greedy", "test_dual", "slake_test"),
        ("vqa_rad_600", "ood_greedy", "ood_dual", "vqa_rad_600"),
    )):
        greedy = by_key(spec[greedy_key])
        dual_rows = by_key(spec[dual_key])
        keys = sorted(greedy)
        if keys != sorted(dual_rows):
            raise ValueError(f"{spec['name']} {split}: greedy/DualRead mismatch")
        sampled = samples(spec["samples"], sample_split)
        z = np.asarray([greedy[key]["z"] for key in keys], int)
        image_ids = np.asarray([greedy[key]["image_id"] for key in keys], object)
        dual = np.asarray([
            dual_rows[key].get("dualread", dual_rows[key].get("dual_state")) for key in keys
        ], float)
        payload = {"dualread": metric(dual, z), "by_k": {}}
        for k in KS:
            raw = raw_agreement(greedy, sampled, k)
            slope, intercept = parameters[k]
            sc = calibrated(raw, k, slope, intercept)
            hybrid = fuse(dual, sc)
            payload["by_k"][str(k)] = {
                "cost": {
                    "sampled_generations": k,
                    "dualread_natural_generations": 1,
                    "hybrid_total_generations": k + 1,
                    "dualread_teacher_replays": 1,
                },
                "self_consistency": metric(sc, z),
                "equal_logit_hybrid": metric(hybrid, z),
                "paired_dualread_minus_sc": bootstrap_diff(
                    dual, sc, z, image_ids, BASE_SEED + 100*split_offset + k, n_boot
                ),
                "paired_hybrid_minus_sc": bootstrap_diff(
                    hybrid, sc, z, image_ids, BASE_SEED + 1000 + 100*split_offset + k, n_boot
                ),
                "paired_hybrid_minus_dualread": bootstrap_diff(
                    hybrid, dual, z, image_ids, BASE_SEED + 2000 + 100*split_offset + k, n_boot
                ),
            }
        result["evaluations"][split] = payload
    return result


def mean_std(values: list[float]) -> dict:
    array = np.asarray(values, float)
    return {"mean": float(array.mean()), "std_sample": float(array.std(ddof=1)), "values": values}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()
    systems = [evaluate(qwen_spec(seed), args.n_boot) for seed in (43, 17, 29)]
    systems.append(evaluate(medgemma_spec(), args.n_boot))
    qwen = systems[:3]
    aggregate = {}
    for split in ("slake_test", "vqa_rad_600"):
        aggregate[split] = {
            "dualread": {
                metric_name: mean_std([item["evaluations"][split]["dualread"][metric_name] for item in qwen])
                for metric_name in ("auroc", "brier", "aurc_tie_aware")
            },
            "by_k": {},
        }
        for k in KS:
            aggregate[split]["by_k"][str(k)] = {}
            for arm in ("self_consistency", "equal_logit_hybrid"):
                aggregate[split]["by_k"][str(k)][arm] = {
                    metric_name: mean_std([
                        item["evaluations"][split]["by_k"][str(k)][arm][metric_name]
                        for item in qwen
                    ])
                    for metric_name in ("auroc", "brier", "aurc_tie_aware")
                }

    payload = {
        "schema": "frozen_sc_compute_pareto_v1",
        "analysis_class": "POSTHOC_FROM_FROZEN_SC8_COMPLETIONS",
        "contract": {
            "no_new_actor_inference": True,
            "sc_k_is_prefix_of_frozen_sc8": True,
            "platt_only_on_slake_validation": True,
            "hybrid_rule": "equal weight in calibrated log-odds space",
            "test_and_ood_not_used_for_selection": True,
        },
        "systems": systems,
        "qwen_exact4gpu_three_seed_aggregate": aggregate,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    result = args.output / "result.json"
    temporary = result.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, result)
    lines = ["# Frozen SC@K compute--reliability Pareto", ""]
    for item in systems:
        lines.extend([f"## {item['name']}", ""])
        for split, evaluation in item["evaluations"].items():
            d = evaluation["dualread"]
            lines.append(
                f"- {split}: DualRead AUROC={d['auroc']:.4f}, "
                f"Brier={d['brier']:.4f}, AURC={d['aurc_tie_aware']:.4f}."
            )
            for k in KS:
                value = evaluation["by_k"][str(k)]
                s, h = value["self_consistency"], value["equal_logit_hybrid"]
                lines.append(
                    f"  - K={k}: SC {s['auroc']:.4f}/{s['brier']:.4f}/{s['aurc_tie_aware']:.4f}; "
                    f"hybrid {h['auroc']:.4f}/{h['brier']:.4f}/{h['aurc_tie_aware']:.4f}."
                )
        lines.append("")
    (args.output / "RESULT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"result": str(result), "systems": [x["name"] for x in systems]}, indent=2))


if __name__ == "__main__":
    main()
