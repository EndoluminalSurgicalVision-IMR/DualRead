#!/usr/bin/env python3
"""Freeze a PathVQA evaluation manifest: an OOD set that keeps the answer format.

The other two out-of-distribution sets we added (OmniMedVQA, ReXVQA) change the
*output format* as well as the distribution -- they list options and expect the
actor to pick one.  PathVQA changes the imaging domain about as far as it can go
(pathology microscopy against SLAKE/VQA-RAD radiology) while asking for exactly
the free-form short answer the actor was trained to give.  It therefore
separates two explanations of the degradation we see on the choice sets: a new
answer vocabulary, or simply a new domain.

Sampling is frozen before any model is run:

* Test split only.
* The whole test split by default (``--n 0``, ``--max-per-image 0``): no
  subsampling, so there is no draw to defend.  The sampling options remain for
  reproducing a smaller pilot and are recorded in the audit when used.
* ``answer_type`` follows the repository convention: a yes/no gold is closed,
  everything else is open -- the same split SLAKE and VQA-RAD use.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import random
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP))

from src.data.correct_v2 import canonicalize, normalize_text  # noqa: E402

# PathVQA ships no family labels; these keywords reproduce the frozen family
# vocabulary where the question makes it unambiguous, and abstain otherwise.
FAMILY_RULES = [
    ("presence", ("is there", "are there", "does ", "do ", "is the", "was ")),
    ("modality", ("microscopy", "stain", "magnification", "imaging")),
    ("position", ("where", "located", "location", "which side")),
    ("size", ("how large", "how big", "size", "diameter", "how many")),
    ("abnormality", ("what abnormality", "what disease", "diagnosis", "what condition")),
    ("organ", ("what organ", "which organ", "what tissue", "which tissue")),
]


def family_of(question: str) -> str:
    lowered = question.lower().strip()
    for name, keys in FAMILY_RULES:
        if any(lowered.startswith(k) or k in lowered for k in keys):
            return name
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=EXP.parent)
    parser.add_argument("--out", type=Path, default=EXP / "manifests/pathvqa_test.jsonl")
    parser.add_argument("--n", type=int, default=0, help="0 = keep the whole split")
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument("--max-per-image", type=int, default=0, help="0 = no cap")
    args = parser.parse_args()

    import pyarrow.parquet as pq
    from PIL import Image

    raw_dir = args.repo_root / "data/PathVQA/raw"
    image_dir = args.repo_root / "data/PathVQA/images"
    image_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for path in sorted(raw_dir.glob("test-*.parquet")):
        table = pq.read_table(path).to_pydict()
        for image, question, answer in zip(table["image"], table["question"], table["answer"]):
            records.append((image["bytes"], question, answer))
    print(f"{len(records)} test QA", flush=True)

    # group by image content so the cap and the clusters agree
    by_image: dict[str, list[int]] = collections.defaultdict(list)
    digests = []
    for index, (blob, _, _) in enumerate(records):
        digest = hashlib.sha256(blob).hexdigest()
        digests.append(digest)
        by_image[digest].append(index)
    print(f"{len(by_image)} unique images", flush=True)

    rng = random.Random(args.seed)
    pool: list[int] = []
    for digest in sorted(by_image):
        indices = sorted(by_image[digest])
        if args.max_per_image:
            rng.shuffle(indices)
            indices = indices[: args.max_per_image]
        pool.extend(indices)
    if args.n:
        rng.shuffle(pool)
        chosen = sorted(pool[: args.n])
    else:
        chosen = sorted(pool)
    print(f"{len(chosen)} kept from a pool of {len(pool)}", flush=True)

    rows = []
    written: set[str] = set()
    for position, index in enumerate(chosen):
        blob, question, answer = records[index]
        digest = digests[index]
        relative = Path("data/PathVQA/images") / f"{digest[:16]}.png"
        target = args.repo_root / relative
        if digest not in written and not target.is_file():
            with Image.open(io.BytesIO(blob)) as source:
                source.convert("RGB").save(target, format="PNG")
        written.add(digest)

        gold = str(answer).strip()
        answer_type = "closed" if gold.lower() in ("yes", "no") else "open"
        rows.append({
            "qa_id": f"pathvqa-{position:05d}",
            "image_id": digest[:16],
            "image_path": str(relative),
            "image_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "question_raw": question,
            "question_norm": normalize_text(question),
            "gold_raw": gold,
            "gold_norm": canonicalize(gold, answer_type),
            "answer_type": answer_type,
            "family": family_of(question),
            "modality": "Pathology",
            "body_region": None,
            "split": "pathvqa",
        })
        if (position + 1) % 250 == 0:
            print(f"  {position + 1}/{len(chosen)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    audit = {
        "schema": "pathvqa_manifest_v1",
        "rows": len(rows),
        "unique_images": len({r["image_id"] for r in rows}),
        "sampling": ("complete test split, no subsampling" if not args.n and not args.max_per_image
                     else f"test split; cap {args.max_per_image or 'none'} per image; "
                          f"n={args.n or 'all'}; fixed seed"),
        "seed": args.seed,
        "format": "free-form short answer (same contract as SLAKE / VQA-RAD)",
        "answer_types": dict(collections.Counter(r["answer_type"] for r in rows)),
        "families": dict(sorted(collections.Counter(r["family"] for r in rows).items())),
        "manifest_sha256": digest,
    }
    args.out.with_suffix(".audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
