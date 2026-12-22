#!/usr/bin/env python3
"""Apply the locked natural visual verifier to an untouched feature split."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from scripts import train_eval_natural_visual_verifier as N  # noqa: E402


def model_from_state(state: dict, device: str):
    import torch

    model = torch.nn.Linear(
        int(state["weight"].shape[1]), 1, bias=True, dtype=torch.float32, device=device
    )
    model.load_state_dict(state)
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--formal-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-name", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    import torch

    features, rows = N.load_features(args.features)
    standard = np.load(args.formal_result / "standardization.npz")
    checkpoint = torch.load(
        args.formal_result / "natural_visual_verifier.pt",
        map_location=args.device,
        weights_only=False,
    )
    # A visual-only bundle (fitted with --no-answer-state) stores no base head.
    base_model = (
        None if checkpoint["base"] is None
        else model_from_state(checkpoint["base"], args.device)
    )
    # A two-branch bundle (fitted with --no-decoder-stats) stores no stats head.
    stats_model = (
        None if checkpoint["stats"] is None
        else model_from_state(checkpoint["stats"], args.device)
    )
    visual_model = model_from_state(checkpoint["visual"], args.device)

    base_x = N.transform(features["answer_close"], standard["base_mean"], standard["base_scale"])
    stats_x = N.transform(features["stats"], standard["stats_mean"], standard["stats_scale"])
    visual_x = N.transform(
        N.raw_visual_block(features, np.arange(len(rows))),
        standard["visual_mean"], standard["visual_scale"],
    )
    base_logits = (
        np.zeros(len(rows), dtype=np.float64) if base_model is None
        else N.predict(base_model, base_x, args.device)
    )
    stats_logits = (
        base_logits if stats_model is None
        else base_logits + N.predict(stats_model, stats_x, args.device)
    )
    visual_logits = stats_logits + N.predict(visual_model, visual_x, args.device)
    logits = {
        "p_natural": base_logits,
        "p_stats": stats_logits,
        "p_visual": visual_logits,
    }
    confidences = {
        name: N.sigmoid(values / float(checkpoint["temperatures"][name]["temperature"]))
        for name, values in logits.items()
    }
    verbalized = np.asarray([
        float(row["verbalized_confidence"])
        if row.get("confidence_valid") and row.get("verbalized_confidence") is not None
        else 0.5
        for row in rows
    ], dtype=np.float64)
    confidences["rlvr_verbalized"] = verbalized
    z = features["z"].astype(np.int64)

    args.output.mkdir(parents=True, exist_ok=True)
    N.save_predictions(args.output / "predictions.jsonl", rows, confidences)
    result = {
        "schema": "locked_natural_visual_verifier_evaluation_v1",
        "analysis_class": "FINAL_LOCKED_EVALUATION",
        "split": args.split_name,
        "rows": len(rows),
        "images": len({str(row["image_id"]) for row in rows}),
        "actor_accuracy": float(z.mean()),
        "invalid_answer_spans": int(sum(not bool(row.get("answer_valid")) for row in rows)),
        "invalid_verbal_confidence": int(sum(not bool(row.get("confidence_valid")) for row in rows)),
        "locked_temperatures": {
            name: checkpoint["temperatures"][name] for name in logits
        },
        "metrics": {
            name: N.scoped_metrics(confidence, z, rows)
            for name, confidence in confidences.items()
        },
    }
    result_path = args.output / "result.json"
    temporary = result_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, result_path)
    print(json.dumps({
        "split": args.split_name,
        "rows": len(rows),
        "images": result["images"],
        "overall": {name: value["overall"] for name, value in result["metrics"].items()},
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
