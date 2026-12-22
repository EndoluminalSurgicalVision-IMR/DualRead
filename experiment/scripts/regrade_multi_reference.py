#!/usr/bin/env python3
"""Re-grade predictions and feature caches against any accepted reference.

The frozen generators and feature extractors consume the repository's
single-gold manifest contract, so they initially grade against ``gold_raw``.
Datasets such as VQA-Med 2019 provide more than one accepted answer for some
questions. This post-processing step keeps the frozen ``correct_v2`` grader
unchanged and applies it to every accepted reference, updating only ``z``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from src.data.correct_v2 import correct_v2  # noqa: E402


def load_manifest(path: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qa_id = str(row["qa_id"])
        if qa_id in records:
            raise ValueError(f"duplicate qa_id in manifest: {qa_id}")
        answers = [
            str(answer).strip()
            for answer in row.get("accepted_answers_raw", [row["gold_raw"]])
            if str(answer).strip()
        ]
        if not answers:
            raise ValueError(f"no accepted answers for {qa_id}")
        records[qa_id] = {
            "answers": answers,
            "answer_type": row["answer_type"],
        }
    return records


def target(answer: str | None, entry: dict) -> int:
    return int(
        any(
            correct_v2(answer or "", reference, entry["answer_type"])
            for reference in entry["answers"]
        )
    )


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def regrade_predictions(path: Path, manifest: dict[str, dict]) -> dict:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    changed = multi_reference = 0
    for row in rows:
        qa_id = str(row["qa_id"])
        if qa_id not in manifest:
            raise KeyError(f"{qa_id} from {path} is absent from manifest")
        entry = manifest[qa_id]
        multi_reference += int(len(entry["answers"]) > 1)
        new_z = target(row.get("pred"), entry)
        changed += int(new_z != int(row.get("z", -1)))
        row["z"] = new_z
        row["accepted_gold_count"] = len(entry["answers"])
        row["multi_reference_graded"] = True
    atomic_jsonl(path, rows)
    audit = {
        "schema": "multi_reference_regrade_v1",
        "kind": "predictions",
        "path": str(path.resolve()),
        "rows": len(rows),
        "multi_reference_rows": multi_reference,
        "labels_changed": changed,
        "accuracy_after": (
            sum(int(row["z"]) for row in rows) / len(rows) if rows else None
        ),
        "rule": "correct_v2 match against any frozen accepted reference",
    }
    path.with_suffix(".multi_reference_regrade.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return audit


def regrade_feature_root(root: Path, manifest: dict[str, dict]) -> dict:
    total = changed = multi_reference = chunks = 0
    for chunk in sorted(root.glob("shard_*/chunk_*.npz")):
        sidecar = chunk.with_suffix(".jsonl")
        if not sidecar.is_file():
            raise FileNotFoundError(f"missing feature sidecar: {sidecar}")
        rows = [
            json.loads(line)
            for line in sidecar.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        with np.load(chunk) as payload:
            arrays = {name: payload[name].copy() for name in payload.files}
        if "z" not in arrays or len(rows) != len(arrays["z"]):
            raise ValueError(f"feature target/sidecar mismatch: {chunk}")
        if "keys" in arrays:
            keys = [str(value) for value in arrays["keys"]]
            observed = [str(row["qa_id"]) for row in rows]
            if keys != observed:
                raise ValueError(f"feature key/sidecar order mismatch: {chunk}")

        labels = arrays["z"].copy()
        for index, row in enumerate(rows):
            qa_id = str(row["qa_id"])
            if qa_id not in manifest:
                raise KeyError(f"{qa_id} from {sidecar} is absent from manifest")
            entry = manifest[qa_id]
            multi_reference += int(len(entry["answers"]) > 1)
            new_z = target(row.get("parsed_answer"), entry)
            changed += int(new_z != int(labels[index]))
            labels[index] = new_z
            row["z"] = new_z
            row["accepted_gold_count"] = len(entry["answers"])
            row["multi_reference_graded"] = True
        arrays["z"] = labels.astype(arrays["z"].dtype, copy=False)

        temporary = chunk.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(chunk)
        atomic_jsonl(sidecar, rows)
        total += len(rows)
        chunks += 1

    audit = {
        "schema": "multi_reference_regrade_v1",
        "kind": "feature_cache",
        "path": str(root.resolve()),
        "chunks": chunks,
        "rows": total,
        "multi_reference_rows": multi_reference,
        "labels_changed": changed,
        "rule": "correct_v2 match against any frozen accepted reference",
    }
    (root / "multi_reference_regrade.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--lane-root",
        type=Path,
        required=True,
        help=(
            "Backbone/tag artifact root containing method/seed*/predictions.jsonl "
            "and seed*/{dualread,bicr} feature directories."
        ),
    )
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    reports: list[dict] = []
    prediction_paths = sorted(args.lane_root.glob("*/seed*/predictions.jsonl"))
    feature_roots = sorted(
        root
        for seed_root in args.lane_root.glob("seed*")
        for root in (seed_root / "dualread", seed_root / "bicr")
        if root.is_dir()
    )
    if not prediction_paths and not feature_roots:
        raise FileNotFoundError(f"no evaluation artifacts under {args.lane_root}")
    for path in prediction_paths:
        reports.append(regrade_predictions(path, manifest))
    for root in feature_roots:
        reports.append(regrade_feature_root(root, manifest))

    summary = {
        "schema": "multi_reference_lane_regrade_v1",
        "manifest": str(args.manifest.resolve()),
        "lane_root": str(args.lane_root.resolve()),
        "prediction_files": len(prediction_paths),
        "feature_roots": len(feature_roots),
        "rows_processed": sum(report["rows"] for report in reports),
        "labels_changed": sum(report["labels_changed"] for report in reports),
        "reports": reports,
    }
    output = args.lane_root / "multi_reference_regrade.audit.json"
    output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
