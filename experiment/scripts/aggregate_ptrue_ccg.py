#!/usr/bin/env python3
"""Add P(True) as a third CCG grounding comparator, next to DualRead/token.

Reuses the exact eligibility set, CCG scoring rule, and image-cluster
bootstrap already frozen in ``finalize_qwen_hardneg_ccg.py`` (imported, not
reimplemented) so the P(True) number is directly comparable to the existing
DualRead / RLVR-token / PIK / P-visual rows.  Merges in ptrue_seed{seed}_v1/
ccg_{real,hardneg}_predictions.jsonl by qa_id; does not touch or recompute
any existing system's numbers.
"""
from __future__ import annotations

import os

import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(os.environ.get("DUALREAD_EXP", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(EXP))
from scripts.finalize_qwen_hardneg_ccg import cluster_mean, comparison  # noqa: E402

HN_ROOT = EXP / "artifacts/natural_visual_verifier/qwen_hardneg_ccg_fourgpu_3seed_v1"
SEEDS = (43, 17, 29)
N_BOOT = 10_000


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def per_seed(seed: int) -> dict:
    real = {r["qa_id"]: r for r in load(HN_ROOT / f"seed{seed}_real.jsonl")}
    hardneg = {r["qa_id"]: r for r in load(HN_ROOT / f"seed{seed}_hardneg.jsonl")}
    ptrue_real = {
        r["qa_id"]: r["p_true"]
        for r in load(EXP / f"artifacts/natural_visual_verifier/ptrue_seed{seed}_v1/ccg_real_predictions.jsonl")
    }
    ptrue_hard = {
        r["qa_id"]: r["p_true"]
        for r in load(EXP / f"artifacts/natural_visual_verifier/ptrue_seed{seed}_v1/ccg_hardneg_predictions.jsonl")
    }
    keys = sorted(set(real) & set(hardneg) & set(ptrue_real) & set(ptrue_hard))
    missing = (set(real) | set(hardneg)) - set(keys)
    if missing:
        raise ValueError(f"seed{seed}: {len(missing)} qa_ids missing from real/hardneg/ptrue join")

    rr = [real[k] for k in keys]
    hh = [hardneg[k] for k in keys]
    for r, h in zip(rr, hh):
        if r["question"] != h["question"] or r["answer_type"] != h["answer_type"] or r["family"] != h["family"]:
            raise ValueError(f"{r['qa_id']}: hard-negative frozen fields differ")
        if r["image_id"] == h["image_id"] or r["gold"] == h["gold"]:
            raise ValueError(f"{r['qa_id']}: hard negative lacks image/gold contrast")

    real_z = np.asarray([row["z"] for row in rr], int)
    hard_z = np.asarray([row["z"] for row in hh], int)
    source = np.asarray([row["image_id"] for row in rr], object)
    donor = np.asarray([row["image_id"] for row in hh], object)
    decisive = (real_z == 1) & (hard_z == 0)

    ptrue_r = np.asarray([ptrue_real[k] for k in keys], float)[decisive]
    ptrue_h = np.asarray([ptrue_hard[k] for k in keys], float)[decisive]
    token_r = np.asarray([row["verbalized_confidence"] for row in rr], float)[decisive]
    token_h = np.asarray([row["verbalized_confidence"] for row in hh], float)[decisive]

    ccg_ptrue = comparison(ptrue_r, ptrue_h)
    paired_delta = ccg_ptrue - comparison(token_r, token_h)

    return {
        "seed": seed,
        "decisive_rows": int(decisive.sum()),
        "decisive_source_images": len(set(source[decisive].tolist())),
        "decisive_donor_images": len(set(donor[decisive].tolist())),
        "ptrue_ccg": cluster_mean(ccg_ptrue, source[decisive], n_boot=N_BOOT, seed=20260721 + seed),
        "ptrue_mean_confidence_drop": cluster_mean(
            ptrue_r - ptrue_h, source[decisive], n_boot=N_BOOT, seed=20260722 + seed
        ),
        "paired_delta_ptrue_minus_token": cluster_mean(
            paired_delta, source[decisive], n_boot=N_BOOT, seed=20260723 + seed
        ),
    }


def mean_std(values: list[float]) -> dict:
    array = np.asarray(values, float)
    return {"mean": float(array.mean()), "std_sample": float(array.std(ddof=1)), "values": values}


def main() -> None:
    per_seed_results = [per_seed(seed) for seed in SEEDS]
    aggregate = {
        "ptrue_ccg_auc": mean_std([r["ptrue_ccg"]["point"] for r in per_seed_results]),
        "paired_delta_ptrue_minus_token": mean_std(
            [r["paired_delta_ptrue_minus_token"]["point"] for r in per_seed_results]
        ),
    }
    payload = {
        "schema": "ptrue_ccg_extension_v1",
        "analysis_class": "REVIEWER_GAP_CLOSING_COMPARATOR",
        "per_seed": per_seed_results,
        "aggregate_3seed": aggregate,
        "all_seed_ccg_lower_ci_gt_0p5": all(
            r["ptrue_ccg"]["ci"]["lo"] is not None and r["ptrue_ccg"]["ci"]["lo"] > 0.5 for r in per_seed_results
        ),
        "all_seed_delta_lower_ci_gt_0": all(
            r["paired_delta_ptrue_minus_token"]["ci"]["lo"] is not None
            and r["paired_delta_ptrue_minus_token"]["ci"]["lo"] > 0.0
            for r in per_seed_results
        ),
    }
    out_dir = EXP / "artifacts/natural_visual_verifier/ptrue_ccg_3seed_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
