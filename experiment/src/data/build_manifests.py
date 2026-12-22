"""Build the frozen SLAKE / VQA-RAD manifests.

Boundaries:
  * train      = SLAKE official English train  (~4919 QA)
  * validation = SLAKE official English validate (tuning / checkpoint / threshold)
  * test (ID)  = SLAKE official English test    (must be exactly n=1061)
  * OOD        = frozen VQA-RAD subset          (must be exactly n=600)

Data layout on this machine (verified 2026-07-12):
  * SLAKE English QA come from CORE/preliminary/data/slake_splits/{train,test}.json
    (each record already carries content_type / modality / location / answer_type).
    The official *validate* split is not present here; pass --slake-validate-json
    to point at it, else validation is skipped with a warning (build it in Phase 0).
  * SLAKE images: data/SLAKE/images/<img_name>  (img_name like "xmlab1/source.jpg").
  * VQA-RAD:  data/VQA-RAD/"VQA_RAD Dataset Public.json"; images in data/VQA-RAD/images/.

Usage:
    OMP_NUM_THREADS=1 python -m src.data.build_manifests \\
        --repo-root /path/to/dualread-repro \\
        --out-dir experiment/manifests \\
        --slake-train-json  /path/to/slake_splits/train.json \\
        --slake-test-json   /path/to/slake_splits/test.json \\
        [--slake-validate-json /path/to/validate.json] \\
        --vqarad-json "data/VQA-RAD/VQA_RAD Dataset Public.json" \\
        [--vqarad-id-list experiment/manifests/vqa_rad_600_ids.txt]

Every manifest is written with recorded stats (row count, unique images,
open/closed, family count) and a SHA256 in ``<name>.stats.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .correct_v2 import canonicalize
from .family_map import family_for_slake, family_for_vqarad
from .hashing import sha256_jsonl_records
from .image_processing import image_sha256
from .schema import ManifestRecord, write_manifest


def normalize_question(q: str) -> str:
    """Conservative question normalization (proxy for Tier-1 exact-question)."""
    return " ".join((q or "").strip().lower().split())


def _answer_type(raw: str) -> str:
    return "closed" if (raw or "").strip().upper() == "CLOSED" else "open"


# --------------------------------------------------------------------------- #
# SLAKE
# --------------------------------------------------------------------------- #

def build_slake_split(json_path: str, split: str, images_root: str,
                      hash_images: bool = True) -> list[ManifestRecord]:
    with open(json_path, "r", encoding="utf-8") as fh:
        rows = json.load(fh)
    records: list[ManifestRecord] = []
    for r in rows:
        if r.get("q_lang") != "en":
            continue
        img_name = r["img_name"]                      # e.g. "xmlab1/source.jpg"
        image_id = img_name.split("/")[0]
        image_path = os.path.join("data", "SLAKE", "images", img_name)
        abspath = os.path.join(images_root, img_name)
        qnorm = normalize_question(r["question"])
        atype = _answer_type(r.get("answer_type"))
        fam = family_for_slake(r.get("content_type"), qnorm, r.get("modality"))
        records.append(ManifestRecord(
            qa_id=f"slake-{split}-{r.get('qid', len(records))}",
            image_id=image_id,
            image_path=image_path,
            image_sha256=image_sha256(abspath) if hash_images and os.path.exists(abspath) else "",
            question_raw=r["question"],
            question_norm=qnorm,
            gold_raw=str(r["answer"]),
            gold_norm=canonicalize(str(r["answer"]), atype),
            answer_type=atype,
            family=fam,
            modality=r.get("modality"),
            body_region=r.get("location"),
            split=split,
        ))
    return records


# --------------------------------------------------------------------------- #
# VQA-RAD (OOD)
# --------------------------------------------------------------------------- #

def build_vqarad(json_path: str, images_root: str, id_list: list[str] | None,
                 n_target: int = 600, seed: int = 17,
                 hash_images: bool = True) -> list[ManifestRecord]:
    with open(json_path, "r", encoding="utf-8") as fh:
        rows = json.load(fh)

    if id_list is not None:
        keep = set(id_list)
        rows = [r for r in rows if str(r.get("qid")) in keep]
    else:
        # Deterministic frozen selection: stable sort by hash(seed, qid), take n.
        import hashlib

        def key(r):
            payload = f"{seed}|{r.get('qid')}".encode("utf-8")
            return hashlib.sha256(payload).hexdigest()
        rows = sorted(rows, key=key)[:n_target]

    records: list[ManifestRecord] = []
    for r in rows:
        img_name = r["image_name"]
        image_path = os.path.join("data", "VQA-RAD", "images", img_name)
        abspath = os.path.join(images_root, img_name)
        qnorm = normalize_question(r["question"])
        atype = _answer_type(r.get("answer_type"))
        fam = family_for_vqarad(r.get("question_type"), qnorm)
        records.append(ManifestRecord(
            qa_id=f"vqarad-{r.get('qid')}",
            image_id=os.path.splitext(img_name)[0],
            image_path=image_path,
            image_sha256=image_sha256(abspath) if hash_images and os.path.exists(abspath) else "",
            question_raw=r["question"],
            question_norm=qnorm,
            gold_raw=str(r["answer"]),
            gold_norm=canonicalize(str(r["answer"]), atype),
            answer_type=atype,
            family=fam,
            modality=None,
            body_region=r.get("image_organ"),
            split="OOD",
        ))
    return records


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def _stats(records: list[ManifestRecord]) -> dict:
    return {
        "n": len(records),
        "unique_images": len({r.image_id for r in records}),
        "open": sum(1 for r in records if r.answer_type == "open"),
        "closed": sum(1 for r in records if r.answer_type == "closed"),
        "n_families": len({r.family for r in records}),
        "families": sorted({r.family for r in records}),
        "sha256": sha256_jsonl_records([r.to_json_dict() for r in records]),
    }


def _write(records, out_dir, name):
    path = Path(out_dir) / f"{name}.jsonl"
    write_manifest(records, path)
    stats = _stats(records)
    with open(Path(out_dir) / f"{name}.stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    print(f"[{name}] n={stats['n']} open={stats['open']} closed={stats['closed']} "
          f"families={stats['n_families']} sha256={stats['sha256'][:12]}")
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build frozen SLAKE/VQA-RAD manifests")
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-dir", default="experiment/manifests")
    ap.add_argument("--slake-train-json", required=True)
    ap.add_argument("--slake-test-json", required=True)
    ap.add_argument("--slake-validate-json", default=None)
    ap.add_argument("--vqarad-json", required=True)
    ap.add_argument("--vqarad-id-list", default=None)
    ap.add_argument("--no-image-hash", action="store_true",
                    help="skip per-image SHA256 (fast dry-run; NOT for the frozen manifest)")
    args = ap.parse_args(argv)

    slake_images = os.path.join(args.repo_root, "data", "SLAKE", "images")
    vqarad_images = os.path.join(args.repo_root, "data", "VQA-RAD", "images")
    hash_images = not args.no_image_hash
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    train = build_slake_split(args.slake_train_json, "train", slake_images, hash_images)
    _write(train, args.out_dir, "slake_train")

    test = build_slake_split(args.slake_test_json, "test", slake_images, hash_images)
    st = _write(test, args.out_dir, "slake_test")
    assert st["n"] == 1061, f"SLAKE test must be n=1061, got {st['n']}"

    if args.slake_validate_json:
        val = build_slake_split(args.slake_validate_json, "validation", slake_images, hash_images)
        _write(val, args.out_dir, "slake_validation")
    else:
        print("[slake_validation] SKIPPED -- pass --slake-validate-json to build it "
              " (required before checkpoint selection)", file=sys.stderr)

    id_list = None
    if args.vqarad_id_list:
        with open(args.vqarad_id_list) as fh:
            id_list = [ln.strip() for ln in fh if ln.strip()]
    ood = build_vqarad(args.vqarad_json, vqarad_images, id_list, hash_images=hash_images)
    so = _write(ood, args.out_dir, "vqa_rad_600")
    assert so["n"] == 600, f"VQA-RAD OOD must be n=600, got {so['n']}"


if __name__ == "__main__":
    main()
