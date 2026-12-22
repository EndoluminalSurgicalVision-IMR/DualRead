#!/usr/bin/env python3
"""Run the frozen six-metric final suite for Qwen, MedGemma, or any keyed VLM output."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path


EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from src.evaluation.final_suite import (  # noqa: E402
    DEFAULT_BOOTSTRAP_SEED,
    FinalEvaluationError,
    evaluate_deployment_systems,
    evaluate_mec_systems,
    normalize_deployment,
    normalize_mec,
    read_jsonl,
    sha256,
)


def resolve(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
    os.replace(temporary, path)


def load_systems(
    specs: dict, manifest_rows: list[dict], base: Path, *, mec: bool,
    normalized_dir: Path | None, cohort: str = "",
) -> tuple[dict[str, list[dict]], dict]:
    normalized, provenance = {}, {}
    for name, raw_spec in specs.items():
        if not isinstance(raw_spec, dict) or "predictions" not in raw_spec:
            raise FinalEvaluationError(f"system {name!r} has no predictions")
        if "confidence_field" not in raw_spec:
            raise FinalEvaluationError(f"system {name!r} has no confidence_field")
        prediction_path = resolve(base, str(raw_spec["predictions"]))
        predictions = read_jsonl(prediction_path)
        rows = (
            normalize_mec(manifest_rows, predictions, raw_spec, name=name)
            if mec
            else normalize_deployment(manifest_rows, predictions, raw_spec, name=name)
        )
        normalized[name] = rows
        provenance[name] = {
            "architecture": raw_spec.get("architecture", "unspecified"),
            "checkpoint": raw_spec.get("checkpoint"),
            "predictions": str(prediction_path),
            "predictions_sha256": sha256(prediction_path),
            "confidence_field": raw_spec["confidence_field"],
            "validity_field": raw_spec.get("validity_field"),
            "confidence_scale": float(raw_spec.get("confidence_scale", 1.0)),
            "invalid_confidence_policy": "retain_and_impute_0.5",
        }
        if normalized_dir is not None:
            prefix = f"mec_{cohort}__" if mec else "deployment__"
            atomic_jsonl(normalized_dir / f"{prefix}{name}.jsonl", rows)
    return normalized, provenance


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normalized-dir", type=Path)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    args = parser.parse_args()
    if args.n_boot < 1:
        parser.error("--n-boot must be positive")

    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "final_vlm_reliability_config_v1":
        raise FinalEvaluationError("config schema must be final_vlm_reliability_config_v1")
    base = config_path.parent
    normalized_dir = args.normalized_dir.resolve() if args.normalized_dir else None
    result = {
        "schema": "final_vlm_reliability_result_v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "config": str(config_path),
        "config_sha256": sha256(config_path),
        "bootstrap": {
            "replicates": args.n_boot,
            "seed": args.seed,
            "deployment_unit": "image cluster",
            "mec_unit": "dyadic image node",
            "interval": "percentile_95",
        },
        "frozen_protocol": {
            "headline": ["ACC", "ECE-15", "Brier", "AUROC", "AURC", "MEC-AUC"],
            "directions": {
                "accuracy": "higher",
                "ece_width15": "lower",
                "brier": "lower",
                "auroc": "higher",
                "aurc": "lower",
                "mec_auc": "higher",
            },
            "invalid_confidence": "retain item, set c=0.5, publish parse rate",
            "ece": "15 equal-width bins; empty bins omitted; bin counts published",
            "auroc": "Mann-Whitney with confidence ties receiving 0.5",
            "aurc": "confidence tie blocks kept intact; trapezoidal risk-coverage area",
            "mec": "gold-anchored fixed-answer edge macro; confidence ties receiving 0.5",
        },
    }

    deployment = config.get("deployment")
    if deployment:
        manifest_path = resolve(base, str(deployment["manifest"]))
        manifest_rows = read_jsonl(manifest_path)
        systems, provenance = load_systems(
            deployment["systems"], manifest_rows, base,
            mec=False, normalized_dir=normalized_dir,
        )
        result["deployment"] = {
            "dataset": deployment.get("dataset", manifest_path.stem),
            "manifest": str(manifest_path),
            "manifest_sha256": sha256(manifest_path),
            "systems": provenance,
            "evaluation": evaluate_deployment_systems(
                systems, n_boot=args.n_boot, seed=args.seed
            ),
        }

    cohorts = config.get("mec_cohorts", {})
    result["mec_cohorts"] = {}
    for cohort_index, (cohort_name, cohort) in enumerate(cohorts.items()):
        manifest_path = resolve(base, str(cohort["manifest"]))
        manifest_rows = read_jsonl(manifest_path)
        systems, provenance = load_systems(
            cohort["systems"], manifest_rows, base,
            mec=True, normalized_dir=normalized_dir, cohort=cohort_name,
        )
        expected = int(cohort.get("expected_candidate_contrasts_per_edge", 2))
        if expected not in (1, 2):
            raise FinalEvaluationError("MEC expected contrasts must be 1 or 2")
        result["mec_cohorts"][cohort_name] = {
            "manifest": str(manifest_path),
            "manifest_sha256": sha256(manifest_path),
            "systems": provenance,
            "evaluation": evaluate_mec_systems(
                systems,
                expected_contrasts=expected,
                null_reference=bool(cohort.get("null_reference", False)),
                n_boot=args.n_boot,
                seed=args.seed + 10_000 * (cohort_index + 1),
            ),
        }

    if "deployment" not in result and not result["mec_cohorts"]:
        raise FinalEvaluationError("config contains neither deployment nor MEC cohorts")
    atomic_json(args.output.resolve(), result)
    digest_path = args.output.resolve().with_suffix(args.output.suffix + ".sha256")
    digest_path.write_text(f"{sha256(args.output.resolve())}  {args.output.name}\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output.resolve()),
        "output_sha256": sha256(args.output.resolve()),
        "deployment": "deployment" in result,
        "mec_cohorts": list(result["mec_cohorts"]),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
