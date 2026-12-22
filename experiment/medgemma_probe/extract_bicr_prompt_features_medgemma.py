#!/usr/bin/env python3
"""Extract official-style BICR real/black prompt states for MedGemma.

Both views are recomputed as prompt-only frozen-actor forwards in the same
batched call, exactly matching the Qwen BICR estimand.  The certified DualRead
natural cache supplies only the frozen correctness target and metadata; no
generated answer or label enters either feature forward.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parent
sys.path.insert(0, str(EXP))

from src.data.schema import read_manifest  # noqa: E402

PROMPT_PATH = EXP / "configs" / "prompts" / "shared_prompt.jinja"
PROMPT = PROMPT_PATH.read_text(encoding="utf-8").strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_natural_cache(root: Path) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    paths = sorted(root.glob("shard_*_of_*/chunk_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no natural feature chunks below {root}")
    for path in paths:
        metadata = [
            json.loads(line)
            for line in path.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        with np.load(path) as payload:
            keys = payload["keys"].astype(str).tolist()
            targets = payload["z"].astype(np.int8)
        if not (len(keys) == len(metadata) == len(targets)):
            raise ValueError(f"natural cache alignment failure: {path}")
        for key, target, row in zip(keys, targets, metadata):
            if key in cache or key != str(row["qa_id"]):
                raise ValueError(f"duplicate or misaligned natural key: {key}")
            if int(target) != int(row["z"]):
                raise ValueError(f"target mismatch for {key}")
            cache[key] = {
                "z": int(target),
                "metadata": row,
                "source_chunk": str(path.resolve()),
            }
    return cache


def write_chunk(
    path: Path, arrays: dict[str, np.ndarray], metadata: list[dict]
) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)
    meta_path = path.with_suffix(".jsonl")
    temporary_meta = meta_path.with_suffix(".jsonl.tmp")
    with temporary_meta.open("w", encoding="utf-8") as handle:
        for row in metadata:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
    os.replace(temporary_meta, meta_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--natural-features", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=REPO)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--batch-qa", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        raise ValueError("invalid shard configuration")
    if args.batch_qa < 1 or args.chunk_size < 1:
        raise ValueError("batch and chunk sizes must be positive")
    if not (args.model / "config.json").is_file() or not list(
        args.model.glob("*.safetensors")
    ):
        raise SystemExit(f"incomplete merged model: {args.model}")

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(1)
    processor = AutoProcessor.from_pretrained(args.model, use_fast=False)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(args.device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if model.config.model_type != "gemma3":
        raise ValueError(f"expected gemma3 actor, found {model.config.model_type!r}")
    hidden_size = int(model.config.text_config.hidden_size)

    all_records = read_manifest(args.manifest)
    natural = load_natural_cache(args.natural_features)
    manifest_ids = {record.qa_id for record in all_records}
    missing = [record.qa_id for record in all_records if record.qa_id not in natural]
    extra = sorted(set(natural) - manifest_ids)
    if missing or extra:
        raise ValueError(
            f"manifest/natural mismatch: missing={missing[:5]} ({len(missing)}), "
            f"extra={extra[:5]} ({len(extra)})"
        )

    records = all_records[args.shard :: args.num_shards]
    if args.limit:
        records = records[: args.limit]
    out_dir = args.out_root / f"shard_{args.shard:02d}_of_{args.num_shards:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    completed = chunks_written = 0

    for start in range(0, len(records), args.chunk_size):
        stop = min(start + args.chunk_size, len(records))
        chunk_path = out_dir / f"chunk_{start:06d}_{stop:06d}.npz"
        metadata_path = chunk_path.with_suffix(".jsonl")
        if chunk_path.exists() and metadata_path.exists():
            with np.load(chunk_path) as existing:
                if len(existing["keys"]) != stop - start:
                    raise ValueError(f"incomplete existing chunk: {chunk_path}")
            completed += stop - start
            chunks_written += 1
            print(f"[medgemma BICR shard={args.shard}] resume {chunk_path.name}", flush=True)
            continue

        chunk_records = records[start:stop]
        real_vectors: list[np.ndarray] = []
        blank_vectors: list[np.ndarray] = []
        metadata: list[dict] = []
        for batch_start in range(0, len(chunk_records), args.batch_qa):
            batch = chunk_records[batch_start : batch_start + args.batch_qa]
            messages_batch = []
            opened_images: list[Image.Image] = []
            for record in batch:
                with Image.open(args.repo_root / record.image_path) as source:
                    real = source.convert("RGB")
                blank = Image.new("RGB", real.size, (0, 0, 0))
                opened_images.extend([real, blank])
                question = f"{PROMPT}\n\nQuestion: {record.question_raw}"
                for image in (real, blank):
                    messages_batch.append([{
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": question},
                        ],
                    }])

            rendered = [
                processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                for messages in messages_batch
            ]
            # Gemma3Processor pairs images with text by nesting: one inner list
            # per rendered prompt.  A flat list collapses to a single batch row.
            inputs = processor(
                text=rendered,
                images=[[image] for image in opened_images],
                return_tensors="pt",
                padding=True,
            ).to(args.device)
            with torch.inference_mode():
                hidden = model.model(
                    **inputs, use_cache=False, return_dict=True
                ).last_hidden_state
            mask = inputs["attention_mask"]
            prompt_vectors: list[np.ndarray] = []
            for row_index in range(mask.shape[0]):
                nonpadding = torch.nonzero(mask[row_index], as_tuple=False).flatten()
                if nonpadding.numel() == 0:
                    raise RuntimeError("all-padding BICR prompt")
                position = int(nonpadding[-1].item())
                prompt_vectors.append(
                    hidden[row_index, position].float().cpu().numpy()
                )
            if len(prompt_vectors) != 2 * len(batch):
                raise RuntimeError("real/black BICR view count mismatch")
            real_vectors.extend(prompt_vectors[0::2])
            blank_vectors.extend(prompt_vectors[1::2])
            for image in opened_images:
                image.close()
            del inputs, hidden

        for record in chunk_records:
            cached = natural[record.qa_id]
            row = cached["metadata"]
            metadata.append({
                "qa_id": record.qa_id,
                "image_id": str(row["image_id"]),
                "image_path": record.image_path,
                "family": str(row.get("family", "")),
                "answer_type": str(row.get("answer_type", "")),
                "parsed_answer": row.get("parsed_answer"),
                "z": int(cached["z"]),
                "blank_rgb": [0, 0, 0],
                "target_source": cached["source_chunk"],
            })

        arrays = {
            "keys": np.asarray([record.qa_id for record in chunk_records], dtype=str),
            "h_real": np.asarray(real_vectors, dtype=np.float16),
            "h_blank": np.asarray(blank_vectors, dtype=np.float16),
            "z": np.asarray(
                [natural[record.qa_id]["z"] for record in chunk_records],
                dtype=np.int8,
            ),
        }
        expected = (len(chunk_records), hidden_size)
        if arrays["h_real"].shape != expected or arrays["h_blank"].shape != expected:
            raise RuntimeError(
                f"bad BICR shape real={arrays['h_real'].shape} "
                f"blank={arrays['h_blank'].shape}, expected={expected}"
            )
        write_chunk(chunk_path, arrays, metadata)
        completed += len(chunk_records)
        chunks_written += 1
        print(
            f"[medgemma BICR shard={args.shard}] "
            f"{completed}/{len(records)} -> {chunk_path.name}",
            flush=True,
        )

    audit = {
        "schema": "frozen_bicr_prompt_features_medgemma_v1",
        "analysis_class": "FROZEN_CROSS_ARCHITECTURE_COMPARATOR",
        "model_family": "gemma3",
        "model": str(args.model.resolve()),
        "model_config_sha256": sha256(args.model / "config.json"),
        "prompt": str(PROMPT_PATH.resolve()),
        "prompt_sha256": sha256(PROMPT_PATH),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256(args.manifest),
        "natural_features": str(args.natural_features.resolve()),
        "shard": args.shard,
        "num_shards": args.num_shards,
        "rows": len(records),
        "completed": completed,
        "chunks": chunks_written,
        "hidden_size": hidden_size,
        "feature_contract": {
            "actor_frozen": True,
            "views": [
                "real-image prompt-only forward",
                "same-size black RGB image prompt-only forward"
            ],
            "views_computed_in_same_batch": True,
            "position": "last_nonpadding_prompt_token_final_layer",
            "answer_or_confidence_in_forward": False,
            "gold_used_only_for_frozen_target_join": True,
        },
    }
    audit_path = out_dir / "audit.json"
    temporary = audit_path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, audit_path)
    print(json.dumps(audit, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
