#!/usr/bin/env python3
"""Freeze an OmniMedVQA evaluation manifest as a second out-of-distribution set.

OmniMedVQA is multiple choice (two to four options), unlike SLAKE and VQA-RAD
which take a short free-text answer.  We keep every part of the evaluation protocol that the
main table depends on -- the shared prompt template, the ``<reasoning>/<answer>/
<confidence>`` contract, greedy decoding, ``correct_v2`` grading, three seeds --
and carry the dataset's own format in the question text: the four options are
appended to ``question_raw``.  Dropping the options instead would make the task
unanswerable in a comparable way, since the gold strings are dataset-specific
phrasings the model has no way to guess.

Sampling is frozen before any model is run:

* Open-access subset only (the restricted split needs separate credentials).
* Stratified by question type, then round-robin over the 42 source datasets so
  no single source dominates, then a fixed-seed shuffle within each cell.
* One QA per image, so bootstrap image clusters stay meaningful.

Grading note: a model may answer with the option text or with a bare letter.
``option_letters`` in each record lets the scorer substitute the letter before
handing the string to the frozen grader; the grader itself is untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP))

from src.data.correct_v2 import canonicalize, normalize_text  # noqa: E402

# OmniMedVQA question types -> the paper's frozen family vocabulary.
FAMILY = {
    "Modality Recognition": "modality",
    "Anatomy Identification": "organ",
    "Disease Diagnosis": "abnormality",
    "Lesion Grading": "size",
    "Other Biological Attributes": "other",
}
LETTERS = ("A", "B", "C", "D", "E", "F", "G", "H")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=EXP.parent)
    parser.add_argument("--out", type=Path, default=EXP / "manifests/omnimedvqa_1000.jsonl")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument(
        "--sampling", choices=("balanced", "natural"), default="balanced",
        help="balanced: round-robin over (question type x source dataset); "
             "natural: uniform draw preserving the corpus mixture",
    )
    args = parser.parse_args()

    root = args.repo_root / "data/OmniMedVQA"
    records = []
    for path in sorted((root / "QA_information/Open-access").glob("*.json")):
        records.extend(json.loads(path.read_text(encoding="utf-8")))
    print(f"loaded {len(records)} open-access QA from 42 sources", flush=True)

    # One QA per image keeps image-cluster bootstrap meaningful.
    by_image: dict[str, dict] = {}
    for row in records:
        by_image.setdefault(row["image_path"], row)
    pool = list(by_image.values())
    print(f"{len(pool)} unique images", flush=True)

    rng = random.Random(args.seed)
    if args.sampling == "natural":
        # Uniform draw: the subset keeps the corpus mixture, so a reviewer can
        # check that the balanced subset did not manufacture the result.
        chosen = rng.sample(pool, args.n)
    else:
        cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in pool:
            cells[(row.get("question_type", "?"), row["dataset"])].append(row)
        for value in cells.values():
            rng.shuffle(value)
        # Round-robin across (question type, source dataset) cells until the
        # target size is reached, so both axes stay represented.
        order = sorted(cells)
        rng.shuffle(order)
        chosen = []
        exhausted = False
        while len(chosen) < args.n and not exhausted:
            exhausted = True
            for key in order:
                if cells[key]:
                    chosen.append(cells[key].pop())
                    exhausted = False
                    if len(chosen) >= args.n:
                        break

    out_rows = []
    for index, row in enumerate(sorted(chosen, key=lambda r: r["question_id"])):
        # 7.8% of the corpus offers two or three options rather than four.
        present = [(letter, row[f"option_{letter}"]) for letter in LETTERS
                   if row.get(f"option_{letter}")]
        if row["gt_answer"] not in [text for _, text in present]:
            raise ValueError(f"gold not among options: {row['question_id']}")
        rendered = "\n".join(f"{letter}. {text}" for letter, text in present)
        question = f"{row['question']}\n{rendered}"
        image_path = Path("data/OmniMedVQA") / row["image_path"]
        absolute = args.repo_root / image_path
        if not absolute.is_file():
            raise FileNotFoundError(absolute)
        out_rows.append({
            "qa_id": f"omnimedvqa-{index:05d}" if args.sampling == "balanced" else f"omnimedvqa-nat-{index:05d}",
            "image_id": row["image_path"],
            "image_path": str(image_path),
            "image_sha256": sha256_file(absolute),
            "question_raw": question,
            "question_norm": normalize_text(question),
            "gold_raw": row["gt_answer"],
            "gold_norm": canonicalize(row["gt_answer"], "closed"),
            "answer_type": "closed",
            "family": FAMILY.get(row.get("question_type", ""), "other"),
            "modality": row.get("modality_type"),
            "body_region": None,
            "split": "omnimedvqa",
            # Extra fields for the multiple-choice scorer; ignored by ManifestRecord.
            "option_letters": dict(present),
            "source_dataset": row["dataset"],
            "question_type": row.get("question_type"),
        })
        if (index + 1) % 200 == 0:
            print(f"  hashed {index + 1}/{len(chosen)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in out_rows) + "\n",
        encoding="utf-8",
    )
    audit = {
        "schema": "omnimedvqa_manifest_v1",
        "rows": len(out_rows),
        "unique_images": len({r["image_id"] for r in out_rows}),
        "sampling": args.sampling,
        "sampling_rule": ("one QA per image; " + ("round-robin over (question type x source dataset)" if args.sampling == "balanced" else "uniform draw preserving corpus mixture") + "; fixed seed"),
        "seed": args.seed,
        "format": "multiple choice (2-4 options); options appended to question_raw",
        "answer_type": "all closed (constrained answer space)",
        "families": {f: sum(1 for r in out_rows if r["family"] == f) for f in
                     sorted({r["family"] for r in out_rows})},
        "question_types": {q: sum(1 for r in out_rows if r["question_type"] == q) for q in
                           sorted({r["question_type"] for r in out_rows})},
        "source_datasets": len({r["source_dataset"] for r in out_rows}),
        "options_per_question": {str(k): sum(1 for r in out_rows if len(r["option_letters"]) == k)
                                 for k in sorted({len(r["option_letters"]) for r in out_rows})},
        "manifest_sha256": sha256_file(args.out),
    }
    args.out.with_suffix(".audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
