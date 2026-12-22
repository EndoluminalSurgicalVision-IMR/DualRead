#!/usr/bin/env python3
"""Build factual and shuffled-image option-visible MC diagnostic manifests.

The actor sees the original four candidates but is explicitly required to emit
the complete selected option text inside ``<answer>``.  The shuffled control
keeps the question, candidates, gold answer, and QA identity fixed while
applying a deterministic image derangement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


ANSWER_INSTRUCTION = (
    "Select the single best option. In <answer>, write the complete text of "
    "the selected option exactly as shown; do not write only its letter."
)


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "\n".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def visible_question(row: dict, option_count: int) -> str:
    options = row.get("option_letters")
    expected_letters = tuple(chr(ord("A") + index) for index in range(option_count))
    if not isinstance(options, dict) or set(options) != set(expected_letters):
        raise ValueError(
            f"{row.get('qa_id')}: expected exactly {expected_letters} options"
        )
    stem = str(row["question_raw"]).strip()
    # OmniMedVQA already embeds candidates in question_raw; the PMC scoring
    # manifest does not. Avoid duplicating Omni's candidate block.
    if not all(
        f"{letter}." in stem or f"{letter}:" in stem
        for letter in expected_letters
    ):
        stem += "\n" + "\n".join(
            f"{letter}. {options[letter]}" for letter in expected_letters
        )
    return f"{stem}\n\n{ANSWER_INSTRUCTION}"


def derangement(rows: list[dict], seed: int) -> list[int]:
    if len(rows) < 2:
        raise ValueError("a shuffled-image control needs at least two rows")
    original = [str(row["image_path"]) for row in rows]
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    for _ in range(10000):
        rng.shuffle(indices)
        if all(original[i] != original[j] for i, j in enumerate(indices)):
            return list(indices)
    raise RuntimeError("failed to construct an image-path derangement")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--factual-out", type=Path, required=True)
    parser.add_argument("--shuffled-out", type=Path, required=True)
    parser.add_argument("--audit-out", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--option-count", type=int, default=4)
    args = parser.parse_args()

    unfiltered = read_jsonl(args.input)
    expected_letters = {
        chr(ord("A") + index) for index in range(args.option_count)
    }
    source = [
        row
        for row in unfiltered
        if isinstance(row.get("option_letters"), dict)
        and set(row["option_letters"]) == expected_letters
    ]
    if not source:
        raise ValueError("no rows satisfy the requested option count")
    qa_ids = [str(row["qa_id"]) for row in source]
    if len(qa_ids) != len(set(qa_ids)):
        raise ValueError("duplicate qa_id in source manifest")

    factual = []
    for row in source:
        factual.append(
            {
                **row,
                "question_raw": visible_question(row, args.option_count),
                "evaluation_interface": (
                    "option-visible MC; complete selected option text required"
                ),
                "mc_answer_contract": "complete_option_text_not_letter",
                "visual_control": "factual",
            }
        )

    permutation = derangement(factual, args.seed)
    shuffled = []
    image_fields = ("image_id", "image_path", "image_sha256", "modality")
    for index, row in enumerate(factual):
        donor = factual[permutation[index]]
        controlled = dict(row)
        controlled["factual_image_id"] = row.get("image_id")
        controlled["factual_image_path"] = row.get("image_path")
        controlled["shuffled_image_from_qa_id"] = donor["qa_id"]
        for field in image_fields:
            if field in donor:
                controlled[field] = donor[field]
        controlled["visual_control"] = "shuffled_image"
        shuffled.append(controlled)

    write_jsonl(args.factual_out, factual)
    write_jsonl(args.shuffled_out, shuffled)
    audit = {
        "schema": "option_visible_mc_diagnostic_manifest_v1",
        "dataset": args.dataset,
        "source": str(args.input.resolve()),
        "source_sha256": sha256(args.input),
        "factual": str(args.factual_out.resolve()),
        "factual_sha256": sha256(args.factual_out),
        "shuffled": str(args.shuffled_out.resolve()),
        "shuffled_sha256": sha256(args.shuffled_out),
        "rows": len(factual),
        "source_rows": len(unfiltered),
        "rows_excluded_by_option_count": len(unfiltered) - len(source),
        "option_count": args.option_count,
        "unique_qa_ids": len(set(qa_ids)),
        "unique_factual_images": len(
            {str(row["image_path"]) for row in factual}
        ),
        "image_fixed_points": sum(
            factual[i]["image_path"] == shuffled[i]["image_path"]
            for i in range(len(factual))
        ),
        "question_gold_option_identity_preserved": all(
            factual[i]["qa_id"] == shuffled[i]["qa_id"]
            and factual[i]["question_raw"] == shuffled[i]["question_raw"]
            and factual[i]["gold_raw"] == shuffled[i]["gold_raw"]
            and factual[i]["option_letters"] == shuffled[i]["option_letters"]
            for i in range(len(factual))
        ),
        "answer_instruction": ANSWER_INSTRUCTION,
        "seed": args.seed,
    }
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
