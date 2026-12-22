#!/usr/bin/env python3
"""Freeze paired actor/scoring manifests for choice-hidden PMC-VQA.

PMC-VQA stores four choices for every item, but its official evaluation also
includes an open-ended setting.  This builder creates the stricter interface we
need for transfer evaluation: the actor sees only the image and question, and
must generate the annotated answer text.

The subset is frozen before inference:

* official ``test_clean.csv`` only;
* option-referential or non-answer golds (for example ``Both A and B`` or
  ``not mentioned in the provided text``) are removed;
* stems that explicitly require a hidden option or unavailable caption/text
  are removed;
* one question is selected per image;
* 1,000 distinct images are sampled with a fixed seed;
* no candidate answer or answer label is written to the actor manifest;
* a separate scoring-only manifest retains the original choices for frozen,
  option-aware semantic grading.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
ROOT = EXP.parent
sys.path.insert(0, str(EXP))

from src.data.build_pathvqa_manifest import family_of  # noqa: E402
from src.data.correct_v2 import canonicalize, normalize_text  # noqa: E402


OPTION_REFERENTIAL_GOLD = re.compile(
    r"^(?:(?:both|either|neither)\s+[a-d]"
    r"(?:\s*(?:and|or|,)\s*[a-d])+|"
    r"(?:all|none)\s+of\s+the\s+above|"
    r"option\s+[a-d]\.?)$",
    flags=re.IGNORECASE,
)
NON_ANSWER_GOLD = re.compile(
    r"(?:not (?:mentioned|specified|provided)|"
    r"cannot be (?:determined|identified)|"
    r"insufficient information|"
    r"unknown from (?:the )?(?:image|figure|text|caption))",
    flags=re.IGNORECASE,
)
OPTION_REFERENTIAL_QUESTION = re.compile(
    r"\b(?:option|choice)\s*[a-d]\b",
    flags=re.IGNORECASE,
)
UNAVAILABLE_CONTEXT_QUESTION = re.compile(
    r"\b(?:provided|given|accompanying)\s+(?:text|caption|article|description)\b|"
    r"\baccording to (?:the )?(?:text|article|caption)\b|"
    r"\b(?:image|figure)\s+caption\b",
    flags=re.IGNORECASE,
)
CHOICE_PREFIX = re.compile(r"^\s*[A-D]\s*:\s*", flags=re.IGNORECASE)


def clean(value: object) -> str:
    return " ".join(str(value or "").strip().split())


def choice_text(value: object) -> str:
    return CHOICE_PREFIX.sub("", clean(value)).strip()


def selected_rows(metadata: Path, n: int, seed: int) -> tuple[list[dict], dict]:
    with metadata.open(newline="", encoding="utf-8-sig") as handle:
        source = []
        for source_index, row in enumerate(csv.DictReader(handle)):
            answer_label = clean(row["Answer_label"]).upper()
            choices = {
                letter: choice_text(row[f"Choice {letter}"])
                for letter in "ABCD"
            }
            item = {
                "source_index": source_index,
                "figure_path": Path(clean(row["Figure_path"])).name,
                "question": clean(row["Question"]),
                "answer": clean(row["Answer"]),
                "answer_label": answer_label,
                "option_letters": choices,
            }
            if (
                not item["figure_path"]
                or not item["question"]
                or not item["answer"]
                or answer_label not in choices
                or not all(choices.values())
            ):
                continue
            if canonicalize(item["answer"]) != canonicalize(choices[answer_label]):
                raise ValueError(
                    f"row {source_index}: answer text does not match Answer_label"
                )
            source.append(item)

    rejection_reasons: collections.Counter[str] = collections.Counter()
    usable = []
    for row in source:
        if OPTION_REFERENTIAL_GOLD.search(row["answer"]):
            rejection_reasons["option_referential_gold"] += 1
        elif NON_ANSWER_GOLD.search(row["answer"]):
            rejection_reasons["non_answer_gold"] += 1
        elif OPTION_REFERENTIAL_QUESTION.search(row["question"]):
            rejection_reasons["option_referential_question"] += 1
        elif UNAVAILABLE_CONTEXT_QUESTION.search(row["question"]):
            rejection_reasons["unavailable_context_question"] += 1
        else:
            usable.append(row)
    grouped: dict[str, list[dict]] = collections.defaultdict(list)
    for row in usable:
        grouped[row["figure_path"]].append(row)

    rng = random.Random(seed)
    one_per_image = []
    for figure_path in sorted(grouped):
        candidates = sorted(grouped[figure_path], key=lambda row: row["source_index"])
        one_per_image.append(rng.choice(candidates))
    rng.shuffle(one_per_image)
    if n > len(one_per_image):
        raise ValueError(
            f"requested {n} unique images, but only {len(one_per_image)} are usable"
        )
    chosen = sorted(one_per_image[:n], key=lambda row: row["source_index"])
    audit = {
        "source_rows": len(source),
        "source_unique_images": len({row["figure_path"] for row in source}),
        "rejected_rows": len(source) - len(usable),
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "usable_unique_images": len(grouped),
        "selected_rows": len(chosen),
        "selected_unique_images": len({row["figure_path"] for row in chosen}),
        "seed": seed,
    }
    return chosen, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metadata",
        type=Path,
        default=ROOT / "data/PMC-VQA/test_clean.csv",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=ROOT / "data/PMC-VQA/images",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=EXP / "manifests/pmcvqa_open_1000.jsonl",
    )
    parser.add_argument(
        "--scoring-out",
        type=Path,
        default=EXP / "manifests/pmcvqa_open_1000_scoring.jsonl",
        help="private evaluator manifest retaining the original candidate texts",
    )
    parser.add_argument(
        "--selection-out",
        type=Path,
        default=ROOT / "data/PMC-VQA/pmcvqa_open_1000.selection.json",
    )
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument(
        "--select-only",
        action="store_true",
        help="freeze the selected metadata before downloading images",
    )
    args = parser.parse_args()
    args.images_dir = args.images_dir.resolve()

    chosen, audit = selected_rows(args.metadata, args.n, args.seed)
    source_sha = hashlib.sha256(args.metadata.read_bytes()).hexdigest()
    selection = {
        "schema": "pmcvqa_choice_hidden_selection_v1",
        "source": str(args.metadata),
        "source_sha256": source_sha,
        "sampling": audit,
        "rows": chosen,
    }
    args.selection_out.parent.mkdir(parents=True, exist_ok=True)
    args.selection_out.write_text(
        json.dumps(selection, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, indent=2, sort_keys=True), flush=True)
    print(f"selection: {args.selection_out}", flush=True)
    if args.select_only:
        return

    missing = [
        row["figure_path"]
        for row in chosen
        if not (args.images_dir / row["figure_path"]).is_file()
    ]
    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} selected images are missing from {args.images_dir}; "
            f"first: {preview}"
        )

    actor_rows = []
    scoring_rows = []
    for position, selected in enumerate(chosen):
        image = args.images_dir / selected["figure_path"]
        image_sha = hashlib.sha256(image.read_bytes()).hexdigest()
        gold = selected["answer"]
        answer_type = "closed" if gold.lower() in {"yes", "no"} else "open"
        question = selected["question"]
        common = {
            "qa_id": f"pmcvqa-open-{position:05d}",
            "image_id": image_sha[:16],
            "image_path": str(image.relative_to(ROOT)),
            "image_sha256": image_sha,
            "question_raw": question,
            "question_norm": normalize_text(question),
            "gold_raw": gold,
            "gold_norm": canonicalize(gold, answer_type),
            "answer_type": answer_type,
            "family": family_of(question),
            "modality": "Biomedical figure",
            "body_region": None,
            "split": "pmcvqa_open_test",
            "source_index": selected["source_index"],
        }
        actor_rows.append(
            {
                **common,
                "evaluation_interface": "choice-hidden free-form short answer",
            }
        )
        scoring_rows.append(
            {
                **common,
                "option_letters": selected["option_letters"],
                "answer_label": selected["answer_label"],
                "evaluation_interface": "scoring-only; candidates hidden from actor",
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(
            json.dumps(row, sort_keys=True, ensure_ascii=False)
            for row in actor_rows
        )
        + "\n",
        encoding="utf-8",
    )
    args.scoring_out.parent.mkdir(parents=True, exist_ok=True)
    args.scoring_out.write_text(
        "\n".join(
            json.dumps(row, sort_keys=True, ensure_ascii=False)
            for row in scoring_rows
        )
        + "\n",
        encoding="utf-8",
    )
    if any("option_letters" in row for row in actor_rows):
        raise AssertionError("candidate metadata leaked into actor manifest")
    if any(not row.get("option_letters") for row in scoring_rows):
        raise AssertionError("scoring manifest is missing candidate metadata")
    manifest_sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    scoring_manifest_sha = hashlib.sha256(args.scoring_out.read_bytes()).hexdigest()
    final_audit = {
        "schema": "pmcvqa_choice_hidden_manifest_v1",
        "rows": len(actor_rows),
        "unique_images": len({row["image_id"] for row in actor_rows}),
        "source_sha256": source_sha,
        "manifest_sha256": manifest_sha,
        "scoring_manifest": str(args.scoring_out),
        "scoring_manifest_sha256": scoring_manifest_sha,
        "seed": args.seed,
        "interface": "choice-hidden free-form short answer",
        "candidate_answers_exposed": False,
        "answer_types": dict(
            collections.Counter(row["answer_type"] for row in actor_rows)
        ),
        "families": dict(
            sorted(
                collections.Counter(row["family"] for row in actor_rows).items()
            )
        ),
        "sampling": audit,
    }
    args.out.with_suffix(".audit.json").write_text(
        json.dumps(final_audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(final_audit, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
