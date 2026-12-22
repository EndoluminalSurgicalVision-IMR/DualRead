#!/usr/bin/env python3
"""Freeze one answer file from a paired OOD DualRead feature cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, required=True)
    args = parser.parse_args()

    rows = []
    for path in sorted(args.features.glob("shard_*_of_*/chunk_*.jsonl")):
        rows.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    by_id = {}
    for row in rows:
        qa_id = str(row["qa_id"])
        if qa_id in by_id:
            raise ValueError(f"duplicate qa_id in feature cache: {qa_id}")
        by_id[qa_id] = {
            "qa_id": qa_id,
            "parsed_answer": str(row.get("parsed_answer", "")),
            "z": int(row["z"]),
            "raw_completion": str(row["raw_completion"]),
        }
    if len(by_id) != args.expected_rows:
        raise ValueError(
            f"expected {args.expected_rows} feature rows, found {len(by_id)}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in by_id.values()
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "rows": len(by_id),
                "accuracy": sum(row["z"] for row in by_id.values()) / len(by_id),
                "output": str(args.output.resolve()),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
