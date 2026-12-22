#!/usr/bin/env python3
"""Fit and evaluate the frozen DualRead-v1 recipe on cached MedGemma states."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from dualread_portable import (  # noqa: E402
    DualReadConfig,
    FeatureBatch,
    RECIPE_ID,
    fit_dualread,
    load_dualread,
    save_dualread,
)
from src.evaluation import metrics as M  # noqa: E402

ARRAY_NAMES = (
    "prompt_state", "answer_close", "answer_mean", "visual_mean", "visual_attn", "stats", "z"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_features(root: Path) -> tuple[FeatureBatch, list[dict]]:
    chunks = sorted(root.glob("shard_*_of_*/chunk_*.npz"))
    if not chunks:
        raise FileNotFoundError(f"no DualRead chunks below {root}")
    arrays: dict[str, list[np.ndarray]] = {name: [] for name in ("keys", *ARRAY_NAMES)}
    rows: list[dict] = []
    seen: set[str] = set()
    for path in chunks:
        metadata = [
            json.loads(line)
            for line in path.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        with np.load(path) as payload:
            for name in arrays:
                arrays[name].append(payload[name].copy())
            keys = payload["keys"].astype(str).tolist()
        if len(metadata) != len(keys):
            raise ValueError(f"metadata/feature mismatch: {path}")
        for key, row in zip(keys, metadata):
            if key in seen or key != str(row["qa_id"]):
                raise ValueError(f"duplicate or misaligned key: {key}")
            seen.add(key)
            rows.append(row)
    combined = {name: np.concatenate(parts, axis=0) for name, parts in arrays.items()}
    order = np.argsort(combined["keys"].astype(str), kind="stable")
    combined = {name: value[order] for name, value in combined.items()}
    rows = [rows[index] for index in order]
    if combined["keys"].astype(str).tolist() != [str(row["qa_id"]) for row in rows]:
        raise ValueError("global feature/metadata alignment failed")
    targets = combined["z"].astype(np.int64)
    if not np.array_equal(targets, np.asarray([row["z"] for row in rows], dtype=np.int64)):
        raise ValueError("feature/metadata targets differ")
    batch = FeatureBatch(
        prompt_state=combined["prompt_state"],
        answer_close=combined["answer_close"],
        answer_mean=combined["answer_mean"],
        visual_mean=combined["visual_mean"],
        visual_attn=combined["visual_attn"],
        stats=combined["stats"],
        targets=targets,
        image_ids=[str(row["image_id"]) for row in rows],
    )
    batch.validate()
    return batch, rows


def ece10(confidence: np.ndarray, targets: np.ndarray) -> float:
    return float(M.ece_10(confidence, targets))


def metrics(confidence: np.ndarray, targets: np.ndarray) -> dict:
    unique, counts = np.unique(confidence, return_counts=True)
    # M.aurc is the repository's frozen tie-block implementation.
    aurc = M.aurc(confidence, targets)
    return {
        "n": int(len(targets)),
        "accuracy_actor_frozen": float(targets.mean()),
        "auroc": M.auroc(confidence, targets),
        "brier": float(M.brier(confidence, targets)),
        "aurc_tie_aware": float(aurc),
        "eaurc_tie_aware": float(aurc - M.aurc_optimal(targets)),
        "ece10_equal_width": ece10(confidence, targets),
        "unique_confidence_values": int(len(unique)),
        "largest_tie_mass": float(counts.max() / len(confidence)),
        "confidence_mean": float(confidence.mean()),
        "confidence_std": float(confidence.std()),
    }


def scoped_metrics(confidence: np.ndarray, targets: np.ndarray, rows: list[dict]) -> dict:
    masks = {
        "overall": np.ones(len(rows), dtype=bool),
        "open": np.asarray([row["answer_type"] == "open" for row in rows]),
        "closed": np.asarray([row["answer_type"] == "closed" for row in rows]),
    }
    return {
        name: metrics(confidence[mask], targets[mask])
        for name, mask in masks.items()
        if mask.any()
    }


def save_predictions(
    path: Path, rows: list[dict], predictions: dict[str, np.ndarray]
) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            payload = {
                "qa_id": row["qa_id"],
                "image_id": row["image_id"],
                "answer_type": row["answer_type"],
                "family": row["family"],
                "parsed_answer": row.get("parsed_answer"),
                "z": int(row["z"]),
                **{name: float(value[index]) for name, value in predictions.items()},
            }
            handle.write(json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--validation-features", type=Path, required=True)
    parser.add_argument("--test-features", type=Path, required=True)
    parser.add_argument("--vqarad-features", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--no-decoder-stats", dest="no_decoder_stats", action="store_true",
                         help="Fit the camera-ready two-branch reader (default)")
    variant.add_argument("--with-decoder-stats", dest="no_decoder_stats", action="store_false",
                         help="Reconstruct a historical ablation")
    parser.set_defaults(no_decoder_stats=True)
    parser.add_argument(
        "--no-answer-state",
        action="store_true",
        help=(
            "also skip the answer-state base stage; combined with "
            "--no-decoder-stats the P-visual logit is the visual residual alone"
        ),
    )
    args = parser.parse_args()

    datasets = {
        "train": load_features(args.train_features),
        "slake_validation": load_features(args.validation_features),
        "slake_test": load_features(args.test_features),
        "vqa_rad_600": load_features(args.vqarad_features),
    }
    train_batch, _ = datasets["train"]
    config = DualReadConfig(
        include_decoder_stats=not args.no_decoder_stats,
        include_answer_state=not args.no_answer_state,
    )
    dualread, fit_report = fit_dualread(
        train_batch, config=config, device=args.device
    )

    args.output.mkdir(parents=True, exist_ok=True)
    bundle_path = args.output / "dualread_actor_specific.pt"
    weight_files = sorted(args.model.glob("*.safetensors"))
    actor_identity = {
        "model": str(args.model.resolve()),
        "model_type": "gemma3",
        "config_sha256": sha256(args.model / "config.json"),
        "weight_files": [
            {"name": path.name, "sha256": sha256(path)} for path in weight_files
        ],
    }
    save_dualread(
        bundle_path,
        dualread,
        report=fit_report,
        actor_identity=actor_identity,
    )

    restored, metadata = load_dualread(bundle_path, map_location=args.device)
    results = {}
    max_reload_difference = 0.0
    for split, (batch, rows) in datasets.items():
        direct = dualread.predict(batch, device=args.device)
        reloaded = restored.predict(batch, device=args.device)
        max_reload_difference = max(
            max_reload_difference,
            max(float(np.max(np.abs(direct[name] - reloaded[name]))) for name in direct),
        )
        split_dir = args.output / split
        split_dir.mkdir(exist_ok=True)
        save_predictions(split_dir / "predictions.jsonl", rows, reloaded)
        targets = np.asarray(batch.targets, dtype=np.int64)
        result = {
            "schema": "medgemma_dualread_evaluation_v1",
            "recipe_id": RECIPE_ID,
            "split": split,
            "rows": len(rows),
            "images": len(set(batch.image_ids)),
            "metrics": {
                name: scoped_metrics(confidence, targets, rows)
                for name, confidence in reloaded.items()
            },
        }
        (split_dir / "result.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        results[split] = result

    summary = {
        "schema": "medgemma_dualread_run_v1",
        "recipe_id": RECIPE_ID,
        "actor_identity": actor_identity,
        "bundle": str(bundle_path.resolve()),
        "bundle_sha256": sha256(bundle_path),
        "save_load_max_abs_difference": max_reload_difference,
        "fit_report": fit_report,
        "evaluations": results,
        "metadata_after_reload": metadata,
    }
    summary_path = args.output / "result.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "bundle": str(bundle_path),
        "save_load_max_abs_difference": max_reload_difference,
        "overall": {
            split: result["metrics"]["dualread"]["overall"]
            for split, result in results.items()
        },
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
