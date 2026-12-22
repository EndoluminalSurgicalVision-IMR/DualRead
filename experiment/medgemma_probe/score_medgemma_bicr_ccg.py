#!/usr/bin/env python3
"""BICR confidence-grounding (CCG) on MedGemma, three actor seeds.

Attaches the frozen official-style BICR head's temperature-scaled score to the
cached MedGemma hard-negative CCG rows and rescores CCG with the *same*
eligibility rule, bootstrap and seeds as the published DualRead/token result.
No actor inference and no head fitting happen here.

BICR deploys a head over the real-image prompt-final state; the black-image view
enters only the training ranking term, so scoring a counterfactual condition
means re-reading that head on the donor-image prompt state.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from scripts.finalize_qwen_hardneg_ccg import score_pik  # noqa: E402
from medgemma_probe.finalize_medgemma_hardneg_ccg import (  # noqa: E402
    BASE_SEED,
    cluster_mean,
    compare,
    read,
)

SEEDS = (43, 17, 29)
CCG_ROOT = EXP / "medgemma_probe/grounding_hardneg/medgemma_exact2gpu_3seed_v1"
BICR_ROOT = EXP / "medgemma_probe/bicr_3seed_v1"


def actor_pairs(seed: int) -> tuple[list[dict], list[dict]]:
    real = {str(r["qa_id"]): r for r in read(CCG_ROOT / f"seed{seed}/real_predictions.jsonl")}
    hard = {str(r["qa_id"]): r for r in read(CCG_ROOT / f"seed{seed}/hardneg_predictions.jsonl")}
    if not set(hard).issubset(real):
        raise ValueError("hard-negative ids absent from real predictions")
    keys = sorted(hard)
    rr, hh = [real[k] for k in keys], [hard[k] for k in keys]
    for left, right in zip(rr, hh):
        if left["question"] != right["question"] or left["image_id"] == right["image_id"]:
            raise ValueError(f"invalid hard-negative pair: {left['qa_id']}")
        if left["gold"] == right["gold"]:
            raise ValueError(f"hard negative has the same gold: {left['qa_id']}")
    return rr, hh


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--output", type=Path, default=BICR_ROOT / "ccg_3seed")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    per_seed: dict[str, dict] = {}
    for offset, seed in enumerate(SEEDS):
        rr, hh = actor_pairs(seed)
        checkpoint = BICR_ROOT / f"seed{seed}/bicr/best_model.pt"
        real_scores = score_pik(BICR_ROOT / f"seed{seed}/features/slake_test", checkpoint)
        hard_scores = score_pik(
            BICR_ROOT / f"seed{seed}/features_hardneg_bicr/slake_test", checkpoint
        )
        for rows, scores, condition in ((rr, real_scores, "real"), (hh, hard_scores, "hardneg")):
            for row in rows:
                key = str(row["qa_id"])
                if key not in scores:
                    raise ValueError(f"BICR {condition} score missing for {key}")
                if int(scores[key]["z"]) != int(row["z"]):
                    raise ValueError(f"BICR cached-label mismatch for {key} ({condition})")
                row["bicr"] = float(scores[key]["pik_temperature_scaled"])

        rz = np.asarray([r["z"] for r in rr], int)
        hz = np.asarray([r["z"] for r in hh], int)
        source = np.asarray([r["image_id"] for r in rr], object)
        decisive = (rz == 1) & (hz == 0)
        if decisive.sum() == 0:
            raise ValueError("empty decisive denominator")

        seed_block: dict = {
            "decisive_rows": int(decisive.sum()),
            "decisive_source_images": int(len(set(source[decisive]))),
            "systems": {},
        }
        per_item: dict[str, np.ndarray] = {}
        for index, name in enumerate(("bicr", "dualread", "verbalized_confidence")):
            rc = np.asarray([r[name] for r in rr], float)
            hc = np.asarray([r[name] for r in hh], float)
            values = compare(rc[decisive], hc[decisive])
            per_item[name] = values
            seed_block["systems"][name] = {
                "ccg": cluster_mean(
                    values, source[decisive], args.n_boot,
                    BASE_SEED + 700 + 10 * offset + index,
                ),
                "tie_rate": float(np.mean(rc[decisive] == hc[decisive])),
            }
        seed_block["paired_delta_dualread_minus_bicr"] = cluster_mean(
            per_item["dualread"] - per_item["bicr"], source[decisive],
            args.n_boot, BASE_SEED + 790 + offset,
        )
        per_seed[str(seed)] = seed_block

    def agg(getter) -> dict:
        values = [getter(per_seed[str(s)]) for s in SEEDS]
        return {"mean": st.mean(values), "std_sample": st.stdev(values), "values": values}

    payload = {
        "schema": "medgemma_bicr_ccg_three_seed_v1",
        "analysis_class": "FROZEN_CROSS_METHOD_COMPARATOR",
        "estimand": (
            "CCG-AUC on decisive hard-negative rows (z_real=1, z_hardneg=0); "
            "identical eligibility, image-cluster bootstrap unit and manifest as "
            "the published MedGemma DualRead/token CCG result"
        ),
        "aggregate": {
            f"{name}_ccg": agg(lambda b, n=name: b["systems"][n]["ccg"]["point"])
            for name in ("bicr", "dualread", "verbalized_confidence")
        }
        | {
            "paired_delta_dualread_minus_bicr": agg(
                lambda b: b["paired_delta_dualread_minus_bicr"]["point"]
            ),
            "bicr_seeds_with_lower_ci_above_half": sum(
                per_seed[str(s)]["systems"]["bicr"]["ccg"]["ci"]["lo"] > 0.5 for s in SEEDS
            ),
            "paired_delta_seeds_with_lower_ci_above_zero": sum(
                per_seed[str(s)]["paired_delta_dualread_minus_bicr"]["ci"]["lo"] > 0
                for s in SEEDS
            ),
        },
        "per_seed": per_seed,
    }
    (args.output / "result.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# MedGemma BICR confidence grounding (CCG), three actor seeds",
        "",
        "| System | CCG-AUC | seeds with lower CI > 0.5 |",
        "|---|---:|---:|",
    ]
    for name, label in (
        ("verbalized_confidence", "RLVR verbalized token"),
        ("bicr", "BICR (state readout, prior work)"),
        ("dualread", "DualRead"),
    ):
        block = payload["aggregate"][f"{name}_ccg"]
        above = sum(per_seed[str(s)]["systems"][name]["ccg"]["ci"]["lo"] > 0.5 for s in SEEDS)
        lines.append(f"| {label} | {block['mean']:.3f}±{block['std_sample']:.3f} | {above}/3 |")
    delta = payload["aggregate"]["paired_delta_dualread_minus_bicr"]
    lines += [
        "",
        f"Paired DualRead$-$BICR delta: {delta['mean']:+.3f}±{delta['std_sample']:.3f} "
        f"({payload['aggregate']['paired_delta_seeds_with_lower_ci_above_zero']}/3 seeds "
        "with lower CI above zero).",
        "",
        "Per-seed CCG:",
        "",
        "| Seed | decisive rows | BICR | DualRead | token |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in SEEDS:
        b = per_seed[str(s)]
        lines.append(
            f"| {s} | {b['decisive_rows']} | {b['systems']['bicr']['ccg']['point']:.3f} "
            f"| {b['systems']['dualread']['ccg']['point']:.3f} "
            f"| {b['systems']['verbalized_confidence']['ccg']['point']:.3f} |"
        )
    (args.output / "RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
