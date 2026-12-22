#!/usr/bin/env python3
"""Evaluate MedGemma SC@8 against the same-actor DualRead confidence."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dualread_portable import load_dualread  # noqa: E402
from medgemma_probe.fit_eval_dualread_medgemma import load_features  # noqa: E402
from scripts.eval_locked_self_consistency import (  # noqa: E402
    apply_platt,
    bootstrap,
    fit_platt,
    load_samples,
    metric_set,
    raw_agreement,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--validation-features", type=Path, required=True)
    parser.add_argument("--test-features", type=Path, required=True)
    parser.add_argument("--vqarad-features", type=Path, required=True)
    parser.add_argument("--dualread-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    readout, metadata = load_dualread(args.dualread_bundle, map_location=args.device)
    roots = {
        "slake_validation": args.validation_features,
        "slake_test": args.test_features,
        "vqa_rad_600": args.vqarad_features,
    }
    loaded = {}
    for split, root in roots.items():
        batch, rows = load_features(root)
        raw, audit = raw_agreement(rows, load_samples(args.samples, split))
        loaded[split] = (batch, rows, raw, audit)

    validation, _, validation_raw, validation_audit = loaded["slake_validation"]
    slope, intercept, calibration = fit_platt(
        validation_raw, np.asarray(validation.targets, dtype=np.float64)
    )
    result = {
        "schema": "medgemma_same_actor_sc8_vs_dualread_v1",
        "analysis_class": "LOCKED_PROTOCOL_MATCHED_BASELINE",
        "definition": {
            "K": 8,
            "deployed_answer": "frozen natural greedy MedGemma actor answer",
            "score": "fraction of sampled canonical answers equal to deployed greedy answer",
            "sampling": {"temperature": 1.0, "top_p": 1.0},
            "additional_generation_passes": 8,
            "dualread_generation_passes": 1,
            "same_actor_and_deployed_answers": True,
        },
        "dualread_bundle_metadata": metadata,
        "calibration": calibration,
        "validation_sampling_audit": validation_audit,
        "evaluations": {},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for offset, split in enumerate(("slake_test", "vqa_rad_600")):
        batch, rows, raw, audit = loaded[split]
        sc = apply_platt(raw, slope, intercept)
        dual = readout.predict(batch, device=args.device)["dualread"]
        z = np.asarray(batch.targets, dtype=np.int64)
        image_ids = np.asarray(batch.image_ids, dtype=object)
        result["evaluations"][split] = {
            "rows": len(rows),
            "images": len(set(batch.image_ids)),
            "sampling_audit": audit,
            "metrics": {
                "dualread": metric_set(dual, z),
                "self_consistency_8": metric_set(sc, z),
            },
            "paired_image_cluster_difference_dualread_minus_sc8": bootstrap(
                dual,
                sc,
                z,
                image_ids,
                n_boot=args.n_boot,
                seed=20260717 + 81_000 + offset,
            ),
        }

    target = args.output / "result.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, target)
    print(json.dumps({
        split: payload["metrics"] for split, payload in result["evaluations"].items()
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
