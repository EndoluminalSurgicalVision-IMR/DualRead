#!/usr/bin/env python3
"""Freeze a ReXVQA evaluation manifest as a third out-of-distribution set.

ReXVQA pairs chest-radiograph studies from ReXGradient-160K with four-way
multiple-choice questions.  We keep the protocol the main table depends on --
shared prompt, ``<reasoning>/<answer>/<confidence>`` contract, greedy decoding,
``correct_v2`` grading, three seeds -- and carry the dataset's own format in the
question text, exactly as for OmniMedVQA.

Sampling is frozen before any model is run:

* Test split only.
* Human-validated items only (``validation_code`` 1), so the labels are the ones
  the dataset authors stand behind.
* One question per study, so bootstrap image clusters stay meaningful.
* Uniform draw over the eligible pool at a fixed seed, preserving the corpus
  mixture of task types rather than rebalancing it.
* One frontal image per study (AP/PA preferred), chosen deterministically.
* ReXGradient's 16-bit PNG is linearly mapped over the nominal uint16 range to
  a frozen 8-bit grayscale cache before any model sees it.  Pillow's direct
  ``I;16 -> RGB`` conversion clips values above 255 and washes out the image.
  The source data are never modified.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP))

from src.data.correct_v2 import canonicalize, normalize_text  # noqa: E402

# ReXVQA task types -> the paper's frozen family vocabulary.
FAMILY = {
    "Presence Assessment": "presence",
    "Negation Assessment": "presence",
    "Differential Diagnosis": "abnormality",
    "Location and Distribution Assessment": "position",
    "Geometric Information Assessment": "size",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_study_image(paths: list[str], views: list[str | None]) -> tuple[str, str]:
    """Choose one study image, preferring a frontal AP/PA view.

    Paths and view labels are parallel arrays in ReXGradient metadata. Unknown
    views are preferable to a known lateral view because the benchmark
    questions overwhelmingly concern frontal-film findings.
    """
    if not paths:
        raise ValueError("study has no image paths")
    padded_views = list(views) + [None] * max(0, len(paths) - len(views))

    def priority(item: tuple[str, str | None]) -> tuple[int, str]:
        path, view = item
        normalized = str(view or "").strip().upper()
        if normalized in {"AP", "PA"}:
            rank = 0
        elif normalized in {"", "UNKNOWN", "N/A", "NONE"}:
            rank = 1
        else:
            rank = 2
        return rank, path

    path, view = min(zip(paths, padded_views), key=priority)
    return path, str(view or "UNKNOWN").strip().upper() or "UNKNOWN"


def render_uint8_cache(source: Path, target: Path) -> tuple[str, bool]:
    """Render a deterministic display-safe 8-bit PNG.

    ReXGradient PNGs use the full nominal uint16 range. Mapping that range
    linearly avoids the catastrophic saturation caused by Pillow
    ``Image.convert("RGB")`` on ``I;16`` while preserving cross-image intensity
    comparability. The cache remains single-channel; every downstream loader
    can then safely perform its usual deterministic grayscale-to-RGB step.
    """
    if target.is_file():
        with Image.open(target) as cached:
            array = np.asarray(cached)
            if cached.mode == "L" and array.dtype == np.uint8:
                return cached.mode, False

    with Image.open(source) as image:
        source_array = np.asarray(image)
        if source_array.ndim != 2:
            raise ValueError(
                f"expected a grayscale ReXGradient PNG, got "
                f"mode={image.mode} shape={source_array.shape}: {source}"
            )
        if source_array.dtype == np.uint16 or image.mode.startswith("I;16"):
            # Exact endpoint-preserving uint16 -> uint8 map:
            # round(value * 255 / 65535), evaluated in uint32.
            rendered = (
                (source_array.astype(np.uint32) * 255 + 32767) // 65535
            ).astype(np.uint8)
        elif source_array.dtype == np.uint8:
            rendered = source_array
        else:
            raise ValueError(
                f"unsupported ReXGradient pixel type "
                f"mode={image.mode} dtype={source_array.dtype}: {source}"
            )

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.stem}.tmp{target.suffix}")
    Image.fromarray(rendered).save(temporary, format="PNG")
    os.replace(temporary, target)
    return "L", True


def image_depth_audit(paths: list[Path]) -> dict:
    """Record how the source images are stored, and refuse to hide a 16-bit set.

    ReXGradient ships 16-bit grayscale PNGs.  Pillow opens those as mode ``I;16``
    and ``convert("RGB")`` *clips* rather than rescales, so most of the frame
    saturates to white and the model is handed a blank image.  That silently
    produced a whole evaluation's worth of wrong numbers here, so the manifest
    now records the modes it saw and flags any that need rescaling before use.
    """
    from PIL import Image

    modes: dict[str, int] = {}
    for path in paths:
        try:
            with Image.open(path) as source:
                modes[source.mode] = modes.get(source.mode, 0) + 1
        except OSError:
            modes["unreadable"] = modes.get("unreadable", 0) + 1
    # anything wider than 8 bits per channel cannot go straight through convert("RGB")
    wide = {m for m in modes if m not in ("L", "RGB", "RGBA", "P", "1")}
    return {
        "modes": dict(sorted(modes.items())),
        "needs_rescale_before_rgb": sorted(wide),
        "safe_for_direct_convert": not wide,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=EXP.parent)
    parser.add_argument("--out", type=Path, default=EXP / "manifests/rexvqa_1000.jsonl")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument("--image-root", type=Path,
                        default=EXP.parent / "data/ReXGradient-160K/deid_png")
    parser.add_argument(
        "--derived-image-root",
        type=Path,
        default=Path("data/ReXGradient-160K/deid_png_uint8_linear"),
        help="non-destructive 8-bit cache; relative paths are resolved from repo root",
    )
    parser.add_argument("--require-image", action="store_true",
                        help="drop rows whose PNG is not on disk yet")
    args = parser.parse_args()

    data = args.repo_root / "data"
    qa = json.loads((data / "ReXVQA/metadata/test_vqa_data.json").read_text(encoding="utf-8"))
    meta = json.loads(
        (
            data
            / "ReXGradient-160K/metadata/test_metadata_view_position.json"
        ).read_text(encoding="utf-8")
    )
    print(f"{len(qa)} test QA over {len(meta)} studies", flush=True)
    source_root = args.image_root
    if not source_root.is_absolute():
        source_root = args.repo_root / source_root
    derived_root = args.derived_image_root
    if not derived_root.is_absolute():
        derived_root = args.repo_root / derived_root
    try:
        derived_relative_root = derived_root.relative_to(args.repo_root)
    except ValueError as error:
        raise ValueError("--derived-image-root must live inside --repo-root") from error

    # Human-validated items only; the field mixes int and str across rows.
    eligible = [
        (key, row) for key, row in qa.items()
        if str(row.get("validation_code")) == "1" and row["study_id"] in meta
    ]
    by_study: dict[str, list] = {}
    for key, row in eligible:
        by_study.setdefault(row["study_id"], []).append((key, row))
    print(f"{len(eligible)} validated QA over {len(by_study)} studies", flush=True)

    rng = random.Random(args.seed)
    studies = sorted(by_study)
    rng.shuffle(studies)

    out_rows = []
    cache_created = 0
    cache_reused = 0
    unavailable_preferred_view_fallbacks = 0
    selected_views: collections.Counter[str] = collections.Counter()
    for study in studies:
        if len(out_rows) >= args.n:
            break
        key, row = sorted(by_study[study])[0]          # deterministic pick
        paths = meta[study].get("ImagePath") or []
        if not paths:
            continue
        preferred, _ = select_study_image(
            paths, meta[study].get("ImageViewPosition") or []
        )
        views = meta[study].get("ImageViewPosition") or []
        if args.require_image:
            available = []
            available_views = []
            for index, candidate in enumerate(paths):
                candidate_relative = candidate.replace("../deid_png/", "")
                if (source_root / candidate_relative).is_file():
                    available.append(candidate)
                    available_views.append(views[index] if index < len(views) else None)
            if not available:
                continue
            selected, selected_view = select_study_image(available, available_views)
            unavailable_preferred_view_fallbacks += int(selected != preferred)
        else:
            selected, selected_view = select_study_image(paths, views)
        relative = selected.replace("../deid_png/", "")
        source_path = source_root / relative
        image_path = derived_relative_root / relative
        absolute = args.repo_root / image_path
        if not source_path.is_file():
            if args.require_image:
                continue
            digest = ""
        else:
            _, created = render_uint8_cache(source_path, absolute)
            cache_created += int(created)
            cache_reused += int(not created)
            digest = sha256_file(absolute)
        selected_views[selected_view] += 1

        letters = {}
        for option in row["options"]:
            label, _, text = option.partition(".")
            letters[label.strip().upper()] = text.strip()
        gold_letter = str(row["correct_answer"]).strip().upper()
        if gold_letter not in letters:
            continue
        gold = letters[gold_letter]
        question = row["question"] + "\n" + "\n".join(row["options"])

        out_rows.append({
            "qa_id": f"rexvqa-{len(out_rows):05d}",
            "image_id": study,
            "image_path": str(image_path),
            "image_sha256": digest,
            "source_image_path": str(
                Path("data/ReXGradient-160K/deid_png") / relative
            ),
            "view_position": selected_view,
            "question_raw": question,
            "question_norm": normalize_text(question),
            "gold_raw": gold,
            "gold_norm": canonicalize(gold, "closed"),
            "answer_type": "closed",
            "family": FAMILY.get(row.get("task_name", ""), "other"),
            "modality": "X-Ray",
            "body_region": "Chest",
            "split": "rexvqa",
            "option_letters": letters,
            "source_key": key,
            "task_name": row.get("task_name"),
            "question_class": row.get("class"),
        })
        if len(out_rows) % 200 == 0:
            print(f"  {len(out_rows)}/{args.n}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in out_rows) + "\n",
        encoding="utf-8",
    )
    audit = {
        "schema": "rexvqa_manifest_v2_uint8",
        "rows": len(out_rows),
        "unique_studies": len({r["image_id"] for r in out_rows}),
        "sampling": "validated test items; one question per study; uniform draw; fixed seed",
        "seed": args.seed,
        "format": "four-way multiple choice; options appended to question_raw",
        "images_present": sum(1 for r in out_rows if r["image_sha256"]),
        "image_storage": image_depth_audit(
            [args.repo_root / r["image_path"] for r in out_rows]
        ),
        "image_rendering": {
            "source": "ReXGradient 16-bit grayscale PNG",
            "derived_root": str(derived_relative_root),
            "derived_mode": "8-bit grayscale PNG (Pillow L)",
            "mapping": "round(uint16 * 255 / 65535), nominal-range linear",
            "cache_created": cache_created,
            "cache_reused": cache_reused,
        },
        "view_selection": "AP/PA first; unknown second; lateral last; path tie-break",
        "unavailable_preferred_view_fallbacks": unavailable_preferred_view_fallbacks,
        "selected_view_positions": dict(sorted(selected_views.items())),
        "task_names": {t: sum(1 for r in out_rows if r["task_name"] == t)
                       for t in sorted({r["task_name"] for r in out_rows})},
        "families": {f: sum(1 for r in out_rows if r["family"] == f)
                     for f in sorted({r["family"] for r in out_rows})},
        "manifest_sha256": sha256_file(args.out),
    }
    args.out.with_suffix(".audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
