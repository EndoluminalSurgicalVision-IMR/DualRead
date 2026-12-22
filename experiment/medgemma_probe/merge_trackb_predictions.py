#!/usr/bin/env python3
"""Fail-closed merge of sharded Track-B greedy predictions."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--outputs", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    expected = {
        str(json.loads(line)["qa_id"])
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    rows: dict[str, dict] = {}
    for path in args.outputs:
        if not path.is_file():
            raise FileNotFoundError(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            qa_id = str(row["qa_id"])
            if qa_id in rows:
                raise RuntimeError(f"duplicate qa_id {qa_id}")
            rows[qa_id] = row
    if set(rows) != expected:
        raise RuntimeError(
            f"coverage mismatch: missing={sorted(expected-set(rows))[:10]} "
            f"extra={sorted(set(rows)-expected)[:10]}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for qa_id in sorted(rows):
            handle.write(json.dumps(rows[qa_id], ensure_ascii=True, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps({
        "rows": len(rows),
        "accuracy": sum(row["z"] for row in rows.values()) / len(rows),
        "answer_valid_rate": sum(row["answer_valid"] for row in rows.values()) / len(rows),
        "confidence_valid_rate": sum(row["conf_valid"] for row in rows.values()) / len(rows),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
