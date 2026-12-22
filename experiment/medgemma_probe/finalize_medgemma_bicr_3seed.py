#!/usr/bin/env python3
"""Freeze seed43 BICR/PIK head parameters and aggregate three MedGemma seeds."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def freeze(root: Path) -> None:
    for arm in ("pik", "bicr"):
        result_path = root / "seed43" / arm / "result.json"
        result = json.loads(result_path.read_text())
        params = result["config"]["best_params"]
        atomic_json(root / f"medgemma_seed43_frozen_{arm}_params.json", params)


def aggregate(root: Path) -> None:
    metrics = (
        "accuracy_actor_frozen",
        "ece15_equal_width",
        "brier",
        "auroc",
        "aurc_tie_aware",
    )
    payload = {
        "schema": "medgemma_bicr_3seed_v1",
        "seeds": [43, 17, 29],
        "hyperparameter_protocol": (
            "50-trial calibration-only search on seed43; frozen seed43 "
            "configuration applied unchanged to actor seeds17/29"
        ),
        "arms": {},
    }
    for arm in ("pik", "bicr"):
        payload["arms"][arm] = {}
        for split in ("slake_test", "vqa_rad_600"):
            payload["arms"][arm][split] = {}
            for view in ("raw", "temperature_scaled"):
                per_seed = {}
                for seed in (43, 17, 29):
                    result = json.loads(
                        (root / f"seed{seed}" / arm / "result.json").read_text()
                    )
                    per_seed[str(seed)] = result["evaluations"][split][view]
                aggregate_metrics = {}
                for metric in metrics:
                    values = [float(per_seed[str(seed)][metric]) for seed in (43, 17, 29)]
                    aggregate_metrics[metric] = {
                        "mean": float(np.mean(values)),
                        "std_sample": float(np.std(values, ddof=1)),
                        "values": values,
                    }
                payload["arms"][arm][split][view] = {
                    "aggregate": aggregate_metrics,
                    "per_seed": per_seed,
                }
    atomic_json(root / "result.json", payload)

    lines = [
        "# MedGemma official-style BICR comparator (three actor seeds)",
        "",
        "Primary values use temperature scaling fitted only on the frozen train calibration split.",
        "",
    ]
    for split in ("slake_test", "vqa_rad_600"):
        lines.extend([
            f"## {split}",
            "",
            "| Arm | Acc | ECE-15 | Brier | AUROC | AURC |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for arm in ("pik", "bicr"):
            metrics_block = payload["arms"][arm][split]["temperature_scaled"]["aggregate"]
            values = []
            for metric in metrics:
                item = metrics_block[metric]
                values.append(f"{item['mean']:.3f}±{item['std_sample']:.3f}")
            lines.append(f"| {arm.upper()} | " + " | ".join(values) + " |")
        lines.append("")
    (root / "RESULT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    if args.freeze_only:
        freeze(args.root)
    else:
        aggregate(args.root)


if __name__ == "__main__":
    main()
