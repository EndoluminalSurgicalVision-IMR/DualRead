#!/usr/bin/env python3
"""Freeze CLIP-selected hard-negative manifests for OOD CCG evaluation.

Selection is prediction-independent and performed separately within each
dataset.  A candidate must have the same normalized question and answer type,
come from a different image, and have a different canonical gold answer.  The
candidate with maximum frozen OpenAI CLIP ViT-L/14 image cosine is selected;
exact ties are resolved by ascending QA id.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(EXP))

from src.data.correct_v2 import canonicalize  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    qa_ids = [str(row["qa_id"]) for row in rows]
    if len(qa_ids) != len(set(qa_ids)):
        raise ValueError(f"duplicate qa_id in {path}")
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_gold(row: dict) -> str:
    return canonicalize(str(row["gold_raw"]), str(row["answer_type"]))


def image_path(row: dict) -> Path:
    path = Path(str(row["image_path"]))
    return path if path.is_absolute() else ROOT / path


def candidate_map(rows: list[dict]) -> dict[str, list[dict]]:
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        buckets[(str(row["question_norm"]), str(row["answer_type"]))].append(row)
    result: dict[str, list[dict]] = {}
    for row in rows:
        source_gold = canonical_gold(row)
        result[str(row["qa_id"])] = [
            other
            for other in buckets[
                (str(row["question_norm"]), str(row["answer_type"]))
            ]
            if str(other["image_id"]) != str(row["image_id"])
            and (
                not row.get("image_sha256")
                or not other.get("image_sha256")
                or str(other["image_sha256"]) != str(row["image_sha256"])
            )
            and canonical_gold(other) != source_gold
        ]
    return result


def validate_images(datasets: dict[str, list[dict]]) -> tuple[list[Path], dict]:
    unique: dict[str, Path] = {}
    checked = 0
    for rows in datasets.values():
        for row in rows:
            path = image_path(row).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            expected = str(row.get("image_sha256", "")).strip()
            if expected and sha256_file(path) != expected:
                raise ValueError(f"image hash mismatch: {path}")
            unique[str(path)] = path
            checked += 1
    paths = [unique[key] for key in sorted(unique)]
    return paths, {
        "manifest_image_references_checked": checked,
        "unique_image_files": len(paths),
        "all_present": True,
        "all_provided_sha256_match": True,
    }


def clip_embeddings(
    paths: list[Path],
    model_name: str,
    cache_dir: Path,
    batch_size: int,
) -> tuple[np.ndarray, dict]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    processor = CLIPImageProcessor.from_pretrained(
        model_name,
        cache_dir=str(cache_dir),
        local_files_only=True,
    )
    model = CLIPVisionModelWithProjection.from_pretrained(
        model_name,
        cache_dir=str(cache_dir),
        local_files_only=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    vectors: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            images = [Image.open(path).convert("RGB") for path in batch_paths]
            pixel_values = processor(
                images=images,
                return_tensors="pt",
            )["pixel_values"].to(device)
            encoded = model(pixel_values=pixel_values).image_embeds.float()
            encoded = encoded / encoded.norm(
                dim=-1, keepdim=True
            ).clamp_min(1e-12)
            vectors.append(encoded.cpu().numpy())
    matrix = np.concatenate(vectors, axis=0).astype(np.float32)
    audit = {
        "model": model_name,
        "selection_feature": "CLIPVisionModelWithProjection.image_embeds",
        "device": str(device),
        "dtype_saved": "float32_l2_normalized",
        "n_images": len(paths),
        "embedding_dim": int(matrix.shape[1]),
        "image_order_sha256": hashlib.sha256(
            "\n".join(str(path) for path in paths).encode("utf-8")
        ).hexdigest(),
        "matrix_sha256": hashlib.sha256(
            matrix.astype("<f4").tobytes()
        ).hexdigest(),
    }
    local_model = Path(model_name)
    if local_model.is_dir():
        audit["local_model_directory"] = str(local_model.resolve())
        audit["config_sha256"] = sha256_file(
            local_model / "config.json"
        )
        audit["preprocessor_config_sha256"] = sha256_file(
            local_model / "preprocessor_config.json"
        )
        weights = (
            local_model / "model.safetensors"
            if (local_model / "model.safetensors").is_file()
            else local_model / "pytorch_model.bin"
        )
        audit["weights_file"] = str(weights.resolve())
        audit["weights_sha256"] = sha256_file(weights)
    return matrix, audit


def hardnegative_row(dataset: str, source: dict, donor: dict, cosine: float) -> dict:
    row = dict(source)
    source_image = image_path(source).resolve()
    donor_image = image_path(donor).resolve()
    row.update(
        {
            "dataset_slug": dataset,
            "condition": "hard_negative",
            "source_image_id": source["image_id"],
            "source_image_path": str(source_image),
            "source_image_sha256": source.get("image_sha256"),
            "source_gold_raw": source["gold_raw"],
            "source_gold_norm": canonical_gold(source),
            "donor_qa_id": donor["qa_id"],
            "donor_image_id": donor["image_id"],
            "donor_image_path": str(donor_image),
            "donor_image_sha256": donor.get("image_sha256"),
            "donor_gold_raw": donor["gold_raw"],
            "donor_gold_norm": canonical_gold(donor),
            "hardnegative_clip_cosine": float(cosine),
            "image_id": donor["image_id"],
            "image_path": str(donor_image),
            "image_sha256": donor.get("image_sha256"),
            "gold_raw": donor["gold_raw"],
            "gold_norm": canonical_gold(donor),
        }
    )
    if "accepted_answers_raw" in donor:
        row["accepted_answers_raw"] = donor["accepted_answers_raw"]
        row["accepted_answers_norm"] = donor.get(
            "accepted_answers_norm",
            [canonicalize(answer, donor["answer_type"])
             for answer in donor["accepted_answers_raw"]],
        )
    else:
        row.pop("accepted_answers_raw", None)
        row.pop("accepted_answers_norm", None)
    return row


def paired_evaluation_rows(
    dataset: str,
    source: dict,
    hardnegative: dict,
) -> tuple[dict, dict]:
    """Give the real and hard-negative conditions unique evaluation keys."""
    pair_id = str(source["qa_id"])
    real = dict(source)
    real.update(
        {
            "qa_id": f"{pair_id}::real",
            "pair_qa_id": pair_id,
            "dataset_slug": dataset,
            "condition": "real",
            "source_image_id": source["image_id"],
            "source_image_path": str(image_path(source).resolve()),
            "source_image_sha256": source.get("image_sha256"),
            "source_gold_raw": source["gold_raw"],
            "source_gold_norm": canonical_gold(source),
        }
    )
    hard = dict(hardnegative)
    hard.update(
        {
            "qa_id": f"{pair_id}::hard",
            "pair_qa_id": pair_id,
        }
    )
    return real, hard


def select_dataset(
    dataset: str,
    rows: list[dict],
    candidates: dict[str, list[dict]],
    vector_by_path: dict[str, np.ndarray],
) -> tuple[list[dict], dict]:
    output: list[dict] = []
    candidate_counts: list[int] = []
    eligible_types: Counter[str] = Counter()
    source_images: set[str] = set()
    for source in rows:
        pool = candidates[str(source["qa_id"])]
        candidate_counts.append(len(pool))
        if not pool:
            continue
        eligible_types[str(source["answer_type"])] += 1
        source_images.add(str(source["image_id"]))
        source_vector = vector_by_path[str(image_path(source).resolve())]
        scored = [
            (
                float(np.dot(
                    source_vector,
                    vector_by_path[str(image_path(donor).resolve())],
                )),
                str(donor["qa_id"]),
                donor,
            )
            for donor in pool
        ]
        best_score = max(item[0] for item in scored)
        best = min(item for item in scored if item[0] == best_score)
        donor = best[2]
        result = hardnegative_row(dataset, source, donor, best_score)
        if result["question_norm"] != donor["question_norm"]:
            raise AssertionError("question mismatch")
        if result["answer_type"] != donor["answer_type"]:
            raise AssertionError("answer-type mismatch")
        if str(result["source_image_id"]) == str(result["donor_image_id"]):
            raise AssertionError("same-image donor")
        if (
            result.get("source_image_sha256")
            and result.get("donor_image_sha256")
            and result["source_image_sha256"] == result["donor_image_sha256"]
        ):
            raise AssertionError("byte-identical donor")
        if result["source_gold_norm"] == result["donor_gold_norm"]:
            raise AssertionError("same-gold donor")
        output.append(result)
    counts = np.asarray(candidate_counts, dtype=np.int64)
    audit = {
        "dataset": dataset,
        "n_manifest_rows": len(rows),
        "n_manifest_images": len({str(row["image_id"]) for row in rows}),
        "n_eligible_and_selected": len(output),
        "n_selected_source_images": len(source_images),
        "selected_by_answer_type": dict(sorted(eligible_types.items())),
        "candidate_qas_min": int(counts.min()),
        "candidate_qas_median": float(np.median(counts)),
        "candidate_qas_max": int(counts.max()),
        "eligibility_rule": (
            "same question_norm and answer_type; different image_id and "
            "different image_sha256 when available; "
            "different canonical gold"
        ),
        "selection_rule": (
            "maximum frozen OpenAI CLIP ViT-L/14 image cosine; "
            "exact-score tie by ascending donor qa_id"
        ),
        "prediction_results_read": False,
    }
    return output, audit


def parse_dataset(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected SLUG=MANIFEST")
    slug, raw_path = value.split("=", 1)
    if not slug.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("expected non-empty SLUG=MANIFEST")
    return slug.strip(), Path(raw_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=parse_dataset,
        action="append",
        required=True,
        help="Repeat SLUG=MANIFEST for each independently selected dataset.",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--clip-model",
        default="openai/clip-vit-large-patch14",
    )
    parser.add_argument(
        "--clip-cache",
        type=Path,
        default=EXP / "cache/huggingface",
    )
    parser.add_argument("--clip-batch-size", type=int, default=32)
    args = parser.parse_args()

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifests = {slug: path.resolve() for slug, path in args.dataset}
    if len(manifests) != len(args.dataset):
        raise ValueError("duplicate dataset slug")
    datasets = {slug: read_jsonl(path) for slug, path in manifests.items()}
    all_qa_ids = [
        str(row["qa_id"])
        for rows in datasets.values()
        for row in rows
    ]
    if len(all_qa_ids) != len(set(all_qa_ids)):
        raise ValueError("qa_id collision across datasets")

    paths, image_audit = validate_images(datasets)
    matrix, clip_audit = clip_embeddings(
        paths,
        args.clip_model,
        args.clip_cache.resolve(),
        args.clip_batch_size,
    )
    np.savez_compressed(
        output_root / "clip_image_embeddings.npz",
        image_paths=np.asarray([str(path) for path in paths]),
        embeddings=matrix,
    )
    vector_by_path = {
        str(path): matrix[index] for index, path in enumerate(paths)
    }

    combined: list[dict] = []
    paired: list[dict] = []
    dataset_audits: dict[str, dict] = {}
    for slug, rows in datasets.items():
        selected, audit = select_dataset(
            slug,
            rows,
            candidate_map(rows),
            vector_by_path,
        )
        output = output_root / slug / "hardnegative.jsonl"
        write_jsonl(output, selected)
        audit.update(
            {
                "source_manifest": str(manifests[slug]),
                "source_manifest_sha256": sha256_file(manifests[slug]),
                "hardnegative_manifest": str(output),
                "hardnegative_manifest_sha256": sha256_file(output),
            }
        )
        dataset_audits[slug] = audit
        combined.extend(selected)
        source_by_id = {str(row["qa_id"]): row for row in rows}
        for hardnegative in selected:
            real, hard = paired_evaluation_rows(
                slug,
                source_by_id[str(hardnegative["qa_id"])],
                hardnegative,
            )
            paired.extend((real, hard))

    combined_path = output_root / "combined_hardnegative.jsonl"
    write_jsonl(combined_path, combined)
    paired_path = output_root / "combined_paired_evaluation.jsonl"
    write_jsonl(paired_path, paired)
    audit = {
        "schema": "ood_ccg_hardnegative_manifests_v1",
        "status": "FROZEN_READY",
        "datasets": dataset_audits,
        "image_validation": image_audit,
        "clip": clip_audit,
        "clip_embedding_artifact": str(
            output_root / "clip_image_embeddings.npz"
        ),
        "clip_embedding_artifact_sha256": sha256_file(
            output_root / "clip_image_embeddings.npz"
        ),
        "combined_manifest": str(combined_path),
        "combined_manifest_sha256": sha256_file(combined_path),
        "combined_rows": len(combined),
        "paired_evaluation_manifest": str(paired_path),
        "paired_evaluation_manifest_sha256": sha256_file(paired_path),
        "paired_evaluation_rows": len(paired),
        "prediction_results_read": False,
        "test_metrics_read": False,
    }
    audit_path = output_root / "manifest_audit.json"
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
