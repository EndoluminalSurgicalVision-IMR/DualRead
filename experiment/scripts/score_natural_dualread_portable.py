#!/usr/bin/env python3
"""Score cached natural MedGemma states with a frozen portable DualRead bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from dualread_portable import load_dualread  # noqa: E402
from medgemma_probe.fit_eval_dualread_medgemma import load_features  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument(
        "--condition",
        choices=("real", "hardneg", "shuffle"),
        required=True,
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    batch, rows = load_features(args.features)
    model, metadata = load_dualread(args.bundle, map_location=args.device)
    predictions = model.predict(batch, device=args.device)
    audit_paths = sorted(args.features.glob("shard_*_of_*/audit.json"))
    feature_audits = [json.loads(path.read_text(encoding="utf-8")) for path in audit_paths]
    expected = metadata.get("actor_identity", {}).get("config_sha256")
    observed = {audit.get("model_config_sha256") for audit in feature_audits}
    observed.discard(None)
    if expected and observed != {expected}:
        raise ValueError(f"actor/bundle mismatch: expected={expected}, observed={observed}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    invalid_verbal = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            verbal_valid = bool(row.get("confidence_valid")) and row.get("verbalized_confidence") is not None
            invalid_verbal += int(not verbal_valid)
            payload = {
                **row,
                "condition": args.condition,
                "verbalized_confidence": (
                    float(row["verbalized_confidence"]) if verbal_valid else 1.0
                ),
                "verbalized_confidence_valid": verbal_valid,
                **{name: float(values[index]) for name, values in predictions.items()},
            }
            handle.write(json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    audit = {
        "schema": "natural_portable_dualread_predictions_v1",
        "condition": args.condition,
        "features": str(args.features.resolve()),
        "feature_audits": feature_audits,
        "bundle": str(args.bundle.resolve()),
        "bundle_sha256": sha256(args.bundle),
        "actor_identity": metadata.get("actor_identity", {}),
        "rows": len(rows),
        "systems": sorted([*predictions, "verbalized_confidence"]),
        "invalid_verbalized_confidence": invalid_verbal,
        "output": str(args.output.resolve()),
        "output_sha256": sha256(args.output),
        "contract": {
            "actor_and_readout_frozen": True,
            "natural_generation_per_condition": True,
            "no_teacher_forced_answer_prefix": True,
            "invalid_verbalized_confidence_fallback": 1.0,
        },
    }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
