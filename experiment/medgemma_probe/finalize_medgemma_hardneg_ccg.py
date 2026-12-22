#!/usr/bin/env python3
"""Finalize the frozen three-seed MedGemma hard-negative CCG experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SYSTEMS = ("dualread", "verbalized_confidence", "p_natural", "p_stats", "p_visual", "pik")
BASE_SEED = 20260720 + 131000


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: np.ndarray) -> dict:
    values = np.asarray(values, float)
    return {
        "lo": float(np.quantile(values, 0.025)),
        "hi": float(np.quantile(values, 0.975)),
        "mean": float(values.mean()),
        "n": int(len(values)),
    }


def cluster_mean(values: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int) -> dict:
    values, clusters = np.asarray(values, float), np.asarray(clusters, object)
    unique = list(dict.fromkeys(clusters.tolist()))
    grouped = {key: np.flatnonzero(clusters == key) for key in unique}
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_boot, float)
    for index in range(n_boot):
        chosen = rng.integers(0, len(unique), len(unique))
        row_index = np.concatenate([grouped[unique[item]] for item in chosen])
        estimates[index] = float(values[row_index].mean())
    return {
        "point": float(values.mean()), "ci": percentile(estimates),
        "rows": int(len(values)), "clusters": len(unique),
        "bootstrap_unit": "source_image_id", "seed": seed,
    }


def compare(real: np.ndarray, hard: np.ndarray) -> np.ndarray:
    return (real > hard).astype(float) + 0.5 * (real == hard).astype(float)


def evaluate(real_path: Path, hard_path: Path, n_boot: int, seed: int) -> dict:
    real = {str(row["qa_id"]): row for row in read(real_path)}
    hard = {str(row["qa_id"]): row for row in read(hard_path)}
    if not set(hard).issubset(real):
        raise ValueError("hard-negative QA IDs are absent from real predictions")
    keys = sorted(hard)
    rr, hh = [real[key] for key in keys], [hard[key] for key in keys]
    for left, right in zip(rr, hh):
        if left["question"] != right["question"] or left["image_id"] == right["image_id"]:
            raise ValueError(f"invalid hard-negative pair: {left['qa_id']}")
        if left["gold"] == right["gold"]:
            raise ValueError(f"hard negative has the same gold: {left['qa_id']}")
    rz = np.asarray([row["z"] for row in rr], int)
    hz = np.asarray([row["z"] for row in hh], int)
    source = np.asarray([row["image_id"] for row in rr], object)
    donor = np.asarray([row["image_id"] for row in hh], object)
    decisive = (rz == 1) & (hz == 0)
    if decisive.sum() == 0:
        raise ValueError("CCG decisive denominator is empty")
    actor = {
        "rows": len(keys), "source_images": len(set(source)), "donor_images": len(set(donor)),
        "accuracy_real": float(rz.mean()), "accuracy_hardneg": float(hz.mean()),
        "vrs": cluster_mean(rz-hz, source, n_boot, seed),
        "vbr": cluster_mean(decisive.astype(float), source, n_boot, seed+1),
        "decisive_rows": int(decisive.sum()),
        "decisive_source_images": len(set(source[decisive])),
        "decisive_donor_images": len(set(donor[decisive])),
    }
    systems, ccg_values = {}, {}
    for offset, name in enumerate(SYSTEMS):
        rc = np.asarray([row[name] for row in rr], float)
        hc = np.asarray([row[name] for row in hh], float)
        values = compare(rc[decisive], hc[decisive])
        ccg_values[name] = values
        systems[name] = {
            "ccg": cluster_mean(values, source[decisive], n_boot, seed+10+offset),
            "mean_confidence_drop": cluster_mean(
                rc[decisive]-hc[decisive], source[decisive], n_boot, seed+20+offset
            ),
            "counterfactual_high_confidence_rate_at_0p9": cluster_mean(
                (hc[decisive] >= 0.9).astype(float), source[decisive], n_boot, seed+30+offset
            ),
            "tie_rate": float(np.mean(rc[decisive] == hc[decisive])),
        }
    delta = ccg_values["dualread"] - ccg_values["verbalized_confidence"]
    paired = cluster_mean(delta, source[decisive], n_boot, seed+100)
    dual_lo = systems["dualread"]["ccg"]["ci"]["lo"]
    delta_lo = paired["ci"]["lo"]
    powered = actor["decisive_source_images"] >= 30 and actor["decisive_donor_images"] >= 30
    vrs_positive = actor["vrs"]["ci"]["lo"] > 0
    return {
        "actor": actor, "systems": systems,
        "paired_delta_dualread_minus_token": paired,
        "metric_sanity_controls": {
            "constant_confidence_null": 0.5,
            "correct_orientation_oracle": 1.0,
            "reversed_orientation_control": 0.0,
        },
        "gate": {
            "actor_vrs_lower_ci_gt_0": vrs_positive,
            "dualread_ccg_lower_ci_gt_0p5": dual_lo > 0.5,
            "paired_delta_lower_ci_gt_0": delta_lo > 0,
            "powered_at_30_source_and_donor_images": powered,
            "interface_verdict": "PASS" if dual_lo > 0.5 and delta_lo > 0 and powered else "NO_GO",
            "nested_grounding_verdict": (
                "PASS" if vrs_positive and dual_lo > 0.5 and delta_lo > 0 and powered
                else "ACTOR_VISUAL_EFFECT_NOT_SIGNIFICANT" if not vrs_positive
                else "NO_GO"
            ),
        },
    }


def mean_std(values: list[float]) -> dict:
    array = np.asarray(values, float)
    return {"mean": float(array.mean()), "std_sample": float(array.std(ddof=1)), "values": values}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()
    per_seed = {}
    for offset, seed in enumerate((43, 17, 29)):
        folder = args.root / f"seed{seed}"
        per_seed[str(seed)] = evaluate(
            folder/"real_predictions.jsonl", folder/"hardneg_predictions.jsonl",
            args.n_boot, BASE_SEED + 1000*offset,
        )
    aggregate = {
        "vrs": mean_std([per_seed[str(s)]["actor"]["vrs"]["point"] for s in (43,17,29)]),
        "vbr": mean_std([per_seed[str(s)]["actor"]["vbr"]["point"] for s in (43,17,29)]),
        "dualread_ccg": mean_std([per_seed[str(s)]["systems"]["dualread"]["ccg"]["point"] for s in (43,17,29)]),
        "token_ccg": mean_std([per_seed[str(s)]["systems"]["verbalized_confidence"]["ccg"]["point"] for s in (43,17,29)]),
        "paired_delta": mean_std([per_seed[str(s)]["paired_delta_dualread_minus_token"]["point"] for s in (43,17,29)]),
    }
    payload = {
        "schema": "medgemma_hardnegative_ccg_exact2gpu_three_seed_v1",
        "analysis_class": "FROZEN_CROSS_ARCHITECTURE_CONFIRMATION",
        "estimand": "natural generation on real image versus same-question different-gold natural hard negative",
        "claim_boundary": {
            "behavioural_image_reliance_not_spatial_localization": True,
            "same_actor_primary_comparison": "dualread_minus_verbalized_confidence",
            "different_actor_raw_ccg_not_used_as_primary_paired_test": True,
        },
        "per_seed": per_seed, "aggregate": aggregate,
        "inputs": {
            str(seed): {
                "real_sha256": sha(args.root/f"seed{seed}/real_predictions.jsonl"),
                "hardneg_sha256": sha(args.root/f"seed{seed}/hardneg_predictions.jsonl"),
            } for seed in (43,17,29)
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output/"result.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
    os.replace(temporary,target)
    lines=["# MedGemma hard-negative CCG (three seeds)",""]
    for seed in (43,17,29):
        value=per_seed[str(seed)]
        lines.append(
            f"- seed{seed}: VRS={value['actor']['vrs']['point']:.4f}; "
            f"DualRead CCG={value['systems']['dualread']['ccg']['point']:.4f}; "
            f"token={value['systems']['verbalized_confidence']['ccg']['point']:.4f}; "
            f"delta={value['paired_delta_dualread_minus_token']['point']:.4f}; "
            f"nested gate={value['gate']['nested_grounding_verdict']}."
        )
    lines.append("")
    lines.append(
        f"Aggregate DualRead CCG={aggregate['dualread_ccg']['mean']:.4f}±"
        f"{aggregate['dualread_ccg']['std_sample']:.4f}; token="
        f"{aggregate['token_ccg']['mean']:.4f}±{aggregate['token_ccg']['std_sample']:.4f}."
    )
    (args.output/"RESULT.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({"result":str(target),"aggregate":aggregate},indent=2))


if __name__ == "__main__":
    main()
