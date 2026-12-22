#!/usr/bin/env python3
"""Extract the frozen BICR real/black prompt-final states.

This comparator deliberately follows BICR's feature estimand rather than our
answer-state verifier: the frozen actor receives the ordinary QA prompt, once
with the real image and once with a same-sized black image, and we cache the
final-layer state at the last non-padding prompt token.  Correctness targets are
joined from the already frozen natural greedy rollout only after feature
construction; no generated answer or label enters either forward pass.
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

from src.data.image_processing import MAX_PIXELS, MIN_PIXELS  # noqa: E402
from src.data.schema import read_manifest  # noqa: E402

PROMPT_PATH = EXP / "configs" / "prompts" / "shared_prompt.jinja"
PROMPT = PROMPT_PATH.read_text(encoding="utf-8").strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_targets(root: Path) -> dict[str, dict]:
    targets: dict[str, dict] = {}
    files = sorted(root.glob("shard_*_of_*/chunk_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no natural feature metadata below {root}")
    for path in files:
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row["qa_id"])
            if key in targets:
                raise ValueError(f"duplicate frozen target: {key}")
            targets[key] = {
                "z": int(row["z"]),
                "image_id": str(row["image_id"]),
                "family": str(row.get("family", "")),
                "answer_type": str(row.get("answer_type", "")),
                "parsed_answer": row.get("parsed_answer"),
            }
    return targets


def write_chunk(path: Path, payload: dict[str, np.ndarray], metadata: list[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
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
    if not (args.model / "config.json").exists() or not list(args.model.glob("*.safetensors")):
        raise SystemExit(f"merged model is incomplete: {args.model}")

    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(1)
    processor = AutoProcessor.from_pretrained(
        args.model, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(args.device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    all_records = read_manifest(args.manifest)
    frozen_targets = load_frozen_targets(args.natural_features)
    missing = [record.qa_id for record in all_records if record.qa_id not in frozen_targets]
    extra = sorted(set(frozen_targets) - {record.qa_id for record in all_records})
    if missing or extra:
        raise ValueError(
            f"manifest/target mismatch: missing={missing[:5]} ({len(missing)}), "
            f"extra={extra[:5]} ({len(extra)})"
        )
    records = all_records[args.shard :: args.num_shards]
    if args.limit:
        records = records[: args.limit]

    out_dir = args.out_root / f"shard_{args.shard:02d}_of_{args.num_shards:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    hidden_size = int(model.config.text_config.hidden_size)
    completed = 0
    chunks_written = 0

    for chunk_start in range(0, len(records), args.chunk_size):
        chunk_stop = min(chunk_start + args.chunk_size, len(records))
        chunk_path = out_dir / f"chunk_{chunk_start:06d}_{chunk_stop:06d}.npz"
        meta_path = chunk_path.with_suffix(".jsonl")
        if chunk_path.exists() and meta_path.exists():
            with np.load(chunk_path) as existing:
                if len(existing["keys"]) != chunk_stop - chunk_start:
                    raise ValueError(f"incomplete existing chunk: {chunk_path}")
            completed += chunk_stop - chunk_start
            chunks_written += 1
            print(f"[bicr shard={args.shard}] resume {chunk_path.name}", flush=True)
            continue

        chunk_records = records[chunk_start:chunk_stop]
        real_vectors: list[np.ndarray] = []
        blank_vectors: list[np.ndarray] = []
        metadata: list[dict] = []

        for batch_start in range(0, len(chunk_records), args.batch_qa):
            batch_records = chunk_records[batch_start : batch_start + args.batch_qa]
            conversations = []
            opened_images: list[Image.Image] = []
            for record in batch_records:
                real = Image.open(args.repo_root / record.image_path).convert("RGB")
                blank = Image.new("RGB", real.size, (0, 0, 0))
                opened_images.extend([real, blank])
                question = f"{PROMPT}\n\nQuestion: {record.question_raw}"
                for image in (real, blank):
                    conversations.append([{
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": question},
                        ],
                    }])

            rendered = [
                processor.apply_chat_template(
                    conversation, tokenize=False, add_generation_prompt=True
                )
                for conversation in conversations
            ]
            image_inputs, video_inputs = process_vision_info(conversations)
            inputs = processor(
                text=rendered,
                images=image_inputs,
                videos=video_inputs,
                return_tensors="pt",
                padding=True,
            ).to(args.device)
            with torch.inference_mode():
                hidden = model.model(
                    **inputs, use_cache=False, return_dict=True
                ).last_hidden_state
            mask = inputs["attention_mask"]
            prompt_vectors = []
            for row_index in range(mask.shape[0]):
                nonpadding = torch.nonzero(mask[row_index], as_tuple=False).flatten()
                if nonpadding.numel() == 0:
                    raise RuntimeError("all-padding prompt row")
                position = int(nonpadding[-1].item())
                prompt_vectors.append(hidden[row_index, position].float().cpu().numpy())
            if len(prompt_vectors) != 2 * len(batch_records):
                raise RuntimeError("real/blank prompt view count mismatch")
            real_vectors.extend(prompt_vectors[0::2])
            blank_vectors.extend(prompt_vectors[1::2])
            for record in batch_records:
                frozen = frozen_targets[record.qa_id]
                metadata.append({
                    "qa_id": record.qa_id,
                    "image_id": frozen["image_id"],
                    "image_path": record.image_path,
                    "family": frozen["family"],
                    "answer_type": frozen["answer_type"],
                    "parsed_answer": frozen["parsed_answer"],
                    "z": frozen["z"],
                    "blank_rgb": [0, 0, 0],
                })
            for image in opened_images:
                image.close()
            del inputs, hidden

        payload = {
            "keys": np.asarray([record.qa_id for record in chunk_records], dtype=str),
            "h_real": np.asarray(real_vectors, dtype=np.float16),
            "h_blank": np.asarray(blank_vectors, dtype=np.float16),
            "z": np.asarray([frozen_targets[record.qa_id]["z"] for record in chunk_records], dtype=np.int8),
        }
        expected = (len(chunk_records), hidden_size)
        if payload["h_real"].shape != expected or payload["h_blank"].shape != expected:
            raise RuntimeError(
                f"bad prompt feature shapes real={payload['h_real'].shape} "
                f"blank={payload['h_blank'].shape}, expected={expected}"
            )
        write_chunk(chunk_path, payload, metadata)
        completed += len(chunk_records)
        chunks_written += 1
        print(
            f"[bicr shard={args.shard}] {completed}/{len(records)} -> {chunk_path.name}",
            flush=True,
        )

    audit = {
        "schema": "frozen_bicr_prompt_features_v1",
        "analysis_class": "FROZEN_COMPARATOR",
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
            "prompt_only_forward": True,
            "position": "last_nonpadding_prompt_token_final_layer",
            "views": ["real_image", "same_size_black_rgb_0_0_0"],
            "answer_or_confidence_in_forward": False,
            "gold_used_only_for_post_extraction_target_join": True,
        },
    }
    audit_path = out_dir / "audit.json"
    temporary = audit_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, audit_path)
    print(json.dumps(audit, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

