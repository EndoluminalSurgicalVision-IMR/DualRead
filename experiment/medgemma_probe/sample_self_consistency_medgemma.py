#!/usr/bin/env python3
"""Sample a protocol-matched SC@8 baseline from a frozen MedGemma actor.

The deployed answer remains the natural greedy answer cached by DualRead.  This
worker only obtains eight stochastic answers per item so that agreement with
that deployed answer can be used as a confidence score.  It intentionally uses
the same prompt and image processing contract as the MedGemma DualRead adapter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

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


def prompt_seed(base_seed: int, qa_id: str) -> int:
    digest = hashlib.sha256(f"{base_seed}|{qa_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def complete_model(path: Path) -> bool:
    return (path / "config.json").is_file() and bool(list(path.glob("*.safetensors")))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=REPO)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if not complete_model(args.model):
        raise SystemExit(f"model is incomplete: {args.model}")
    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        raise ValueError("invalid shard configuration")
    if args.n < 2:
        raise ValueError("SC requires at least two samples")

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
        raise ValueError(f"expected gemma3 model, found {model.config.model_type!r}")

    records = read_manifest(args.manifest)[args.shard :: args.num_shards]
    if args.limit:
        records = records[: args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as handle:
        for index, record in enumerate(records):
            image_path = args.repo_root / record.image_path
            question = f"{PROMPT}\n\nQuestion: {record.question_raw}"
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": question},
                    ],
                }]
                rendered = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = processor(
                    text=[rendered], images=[image], return_tensors="pt", padding=True
                ).to(args.device)

            seed = prompt_seed(args.seed, record.qa_id)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            prompt_length = int(inputs["input_ids"].shape[1])
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    num_return_sequences=args.n,
                )
            completions = processor.batch_decode(
                generated[:, prompt_length:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            payload = {
                "qa_id": record.qa_id,
                "image_id": record.image_id,
                "answer_type": record.answer_type,
                "family": record.family,
                "gold": record.gold_raw,
                "completions": completions,
                "shard": args.shard,
                "base_seed": args.seed,
                "prompt_seed": seed,
                "n_requested": args.n,
                "temperature": 1.0,
                "top_p": 1.0,
            }
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
            if (index + 1) % 25 == 0:
                print(
                    f"[medgemma SC shard={args.shard}] {index+1}/{len(records)}",
                    flush=True,
                )
    os.replace(temporary, args.out)
    print(f"[medgemma SC shard={args.shard}] DONE {len(records)} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
