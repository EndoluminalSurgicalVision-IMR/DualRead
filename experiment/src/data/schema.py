"""Immutable per-record manifest schema.

Every split (train / validation / test / OOD) is materialised as an immutable
JSONL manifest of :class:`ManifestRecord`.  After building, the builder records
row count, unique-image count, open/closed counts, family count and the SHA256 of
the ordered records (see :mod:`src.data.hashing`).

The manifest ordering is itself a frozen invariant: the pair-aware epoch batch
plan is a deterministic function of the manifest order + seed, and every method
shares that single ordering.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Literal

AnswerType = Literal["open", "closed"]
Split = Literal["train", "validation", "test", "OOD"]

# Fixed field order for stable serialization / hashing.
FIELDS = (
    "qa_id",
    "image_id",
    "image_path",
    "image_sha256",
    "question_raw",
    "question_norm",
    "gold_raw",
    "gold_norm",
    "answer_type",
    "family",
    "modality",
    "body_region",
    "split",
)


@dataclass(frozen=True)
class ManifestRecord:
    qa_id: str                    # globally unique QA id
    image_id: str                 # original dataset image id
    image_path: str               # path relative to the dataset root
    image_sha256: str             # hash of the raw image bytes
    question_raw: str             # original English question
    question_norm: str            # conservative normalization of the question
    gold_raw: str                 # original gold answer
    gold_norm: str                # canonicalize(gold) used by correct_v2
    answer_type: AnswerType       # "open" | "closed"
    family: str                   # frozen question family
    modality: str | None          # if available in source
    body_region: str | None       # if available in source
    split: Split

    def to_json_dict(self) -> dict:
        d = asdict(self)
        return {k: d[k] for k in FIELDS}


def write_manifest(records: Iterable[ManifestRecord], path: str | Path) -> int:
    """Write records as JSONL in the given order. Returns the row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r.to_json_dict(), ensure_ascii=True) + "\n")
            n += 1
    return n


def read_manifest(path: str | Path) -> list[ManifestRecord]:
    """Read a JSONL manifest back into records (order preserved)."""
    out: list[ManifestRecord] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out.append(ManifestRecord(**{k: d.get(k) for k in FIELDS}))
    return out


def iter_manifest(path: str | Path) -> Iterator[dict]:
    """Stream a JSONL manifest as raw dicts (for hashing / lightweight passes)."""
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)
