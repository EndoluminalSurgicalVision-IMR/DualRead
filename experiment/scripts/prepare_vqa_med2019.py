#!/usr/bin/env python3
"""Materialize the VQA-Med 2019 test mirror into the repository data contract.

The downloaded Hugging Face mirror stores JPEG bytes inside one parquet file.
This script extracts those bytes without re-encoding, writes a deterministic
JSONL annotation view, records provenance/checksums, and audits image overlap
against named reference directories.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT_ROOT))

from src.data.correct_v2 import canonicalize, normalize_text  # noqa: E402


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
EXPECTED_CATEGORIES = {"abnormality", "modality", "organ", "plane"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dhash64(data: bytes) -> tuple[str, tuple[int, int], str]:
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        original_size = tuple(image.size)
        image_format = str(image.format or "unknown").lower()
        gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.uint8)
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in bits.ravel():
        value = (value << 1) | int(bit)
    return f"{value:016x}", original_size, image_format


def hamming_hex(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def parse_reference(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("reference must have the form NAME=PATH")
    name, raw_path = value.split("=", 1)
    if not name or not raw_path:
        raise argparse.ArgumentTypeError("reference must have the form NAME=PATH")
    return name, Path(raw_path).resolve()


def reference_images(root: Path) -> list[Path]:
    paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    # SLAKE stores one source image and one segmentation mask per case under
    # the same tree.  When that convention is detected, audit source images
    # only; otherwise retain every image file in the reference directory.
    source_images = [path for path in paths if path.name.casefold() == "source.jpg"]
    return source_images or paths


def audit_overlap(
    target_rows: list[dict],
    references: list[tuple[str, Path]],
    near_threshold: int,
) -> dict:
    target_by_sha = {row["image_sha256"]: row for row in target_rows}
    target_hashes = [(row["image_dhash64"], row) for row in target_rows]
    report = {
        "method": {
            "exact": "SHA-256 over encoded image bytes",
            "near_candidate": (
                f"64-bit difference hash Hamming distance <= {near_threshold}; "
                "candidates require visual confirmation"
            ),
        },
        "references": {},
    }
    for name, root in references:
        exact = []
        near = []
        paths = reference_images(root)
        for path in paths:
            data = path.read_bytes()
            digest = sha256_bytes(data)
            if digest in target_by_sha:
                exact.append(
                    {
                        "target_image": target_by_sha[digest]["image_path"],
                        "reference_image": str(path),
                        "sha256": digest,
                    }
                )
                continue
            try:
                ref_hash, _, _ = dhash64(data)
            except Exception:
                continue
            for target_hash, target in target_hashes:
                distance = hamming_hex(ref_hash, target_hash)
                if distance <= near_threshold:
                    near.append(
                        {
                            "target_image": target["image_path"],
                            "reference_image": str(path),
                            "dhash_hamming": distance,
                        }
                    )
        report["references"][name] = {
            "root": str(root),
            "image_files_scanned": len(paths),
            "exact_matches": exact,
            "near_match_candidates": near,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-parquet", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument(
        "--source-repository",
        default="https://huggingface.co/datasets/simwit/vqa-med-2019",
    )
    parser.add_argument(
        "--source-revision",
        default="b82bf4ff3b0439b4071f2c1dba2c4f52c45736db",
    )
    parser.add_argument(
        "--reference",
        action="append",
        default=[],
        type=parse_reference,
        help="Optional overlap audit reference in NAME=PATH form.",
    )
    parser.add_argument("--near-threshold", type=int, default=2)
    args = parser.parse_args()

    source = args.source_parquet.resolve()
    out_root = args.out_root.resolve()
    images_dir = out_root / "images"
    annotations_path = out_root / "annotations/test.jsonl"
    metadata_dir = out_root / "metadata"
    images_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    table = pq.read_table(
        source,
        columns=["image", "question_categories", "question", "answer"],
    )
    source_rows = table.to_pylist()
    if len(source_rows) != 500:
        raise ValueError(f"expected the 500-row official test mirror, got {len(source_rows)}")

    records = []
    seen_names: dict[str, str] = {}
    for index, source_row in enumerate(source_rows):
        image = source_row["image"]
        data = image["bytes"]
        name = Path(image["path"]).name
        if not data or not name or name != image["path"]:
            raise ValueError(f"unsafe or missing embedded image at row {index}")
        category = str(source_row["question_categories"]).strip().lower()
        if category not in EXPECTED_CATEGORIES:
            raise ValueError(f"unexpected category at row {index}: {category}")
        answers = [str(answer).strip() for answer in source_row["answer"] if str(answer).strip()]
        if not answers:
            raise ValueError(f"missing answer at row {index}")

        digest = sha256_bytes(data)
        if name in seen_names and seen_names[name] != digest:
            raise ValueError(f"filename collision with different bytes: {name}")
        seen_names[name] = digest
        target = images_dir / name
        if target.exists():
            if sha256_file(target) != digest:
                raise ValueError(f"existing extracted image differs: {target}")
        else:
            target.write_bytes(data)

        difference_hash, size, image_format = dhash64(data)
        canonical_answers = {answer.casefold().strip() for answer in answers}
        answer_type = "closed" if canonical_answers <= {"yes", "no"} else "open"
        question = str(source_row["question"]).strip()
        accepted_norm = list(
            dict.fromkeys(canonicalize(answer, answer_type) for answer in answers)
        )
        records.append(
            {
                "qa_id": f"vqa-med2019-test-{index:05d}",
                "image_id": Path(name).stem,
                "image_path": f"data/VQA-Med-2019/images/{name}",
                "image_sha256": digest,
                "question_raw": question,
                "question_norm": normalize_text(question),
                "gold_raw": answers[0],
                "gold_norm": accepted_norm[0],
                "answer_type": answer_type,
                "family": category,
                "modality": None,
                "body_region": None,
                "split": "OOD",
                "accepted_answers_raw": answers,
                "accepted_answers_norm": accepted_norm,
                "source_split": "test",
                "source_image_name": name,
                "image_dhash64": difference_hash,
                "image_width": int(size[0]),
                "image_height": int(size[1]),
                "image_format": image_format,
                "source": "ImageCLEF VQA-Med 2019 test via simwit/vqa-med-2019",
            }
        )

    atomic_text(
        annotations_path,
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records),
    )

    summary = {
        "dataset": "ImageCLEF VQA-Med 2019",
        "view": "official test mirror",
        "rows": len(records),
        "unique_qa_ids": len({record["qa_id"] for record in records}),
        "unique_images": len({record["image_sha256"] for record in records}),
        "families": dict(sorted(Counter(record["family"] for record in records).items())),
        "answer_types": dict(
            sorted(Counter(record["answer_type"] for record in records).items())
        ),
        "number_of_acceptable_answers": dict(
            sorted(
                Counter(
                    len(record["accepted_answers_raw"]) for record in records
                ).items(),
                key=lambda item: item[0],
            )
        ),
        "source": {
            "repository": args.source_repository,
            "revision": args.source_revision,
            "parquet_path": str(source),
            "parquet_sha256": sha256_file(source),
            "parquet_rows": table.num_rows,
        },
        "notes": [
            "This mirror contains the 500-row test split only, not the full 15,292-QA release.",
            "The first answer is exposed as gold_raw for legacy consumers; accepted_answers_raw preserves every accepted reference.",
            "No target-domain examples may be used for head fitting or temperature calibration.",
        ],
    }
    overlap = audit_overlap(records, args.reference, args.near_threshold)
    atomic_text(
        metadata_dir / "overlap_audit.json",
        json.dumps(overlap, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
    )

    annotation_paths = [annotations_path]
    vqarad = overlap["references"].get("VQA-RAD")
    if vqarad is not None:
        overlapping_paths = {
            match["target_image"] for match in vqarad["exact_matches"]
        }
        deduplicated = [
            record for record in records if record["image_path"] not in overlapping_paths
        ]
        dedup_path = out_root / "annotations/test_vqarad_dedup.jsonl"
        atomic_text(
            dedup_path,
            "".join(
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                for record in deduplicated
            ),
        )
        annotation_paths.append(dedup_path)
        summary["vqarad_deduplicated_view"] = {
            "path": "annotations/test_vqarad_dedup.jsonl",
            "rows": len(deduplicated),
            "removed_exact_overlap": len(records) - len(deduplicated),
            "families": dict(
                sorted(Counter(record["family"] for record in deduplicated).items())
            ),
            "recommendation": (
                "Use this view when VQA-RAD is also reported, so the two OOD "
                "benchmarks do not share exact images."
            ),
        }

    atomic_text(
        metadata_dir / "dataset_summary.json",
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
    )

    checksum_paths = [
        source,
        *annotation_paths,
        metadata_dir / "dataset_summary.json",
        metadata_dir / "overlap_audit.json",
    ]
    checksum_paths.extend(sorted(images_dir.iterdir()))
    checksum_lines = [
        f"{sha256_file(path)}  {path.relative_to(out_root)}" for path in checksum_paths
    ]
    atomic_text(metadata_dir / "checksums.sha256", "\n".join(checksum_lines) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
