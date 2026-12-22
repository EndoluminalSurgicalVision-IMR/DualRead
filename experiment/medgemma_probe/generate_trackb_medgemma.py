#!/usr/bin/env python3
"""Greedy MedGemma generator for the DCPO and VL-Calibration Track-B baselines.

This adapter deliberately does *generation only*.  It uses the same Gemma3
processor, image preprocessing, ``correct_v2`` grader, and natural VQA manifests
as the existing MedGemma RLVR/RLCR evaluation.  The only method-dependent pieces
are the output prompt/parser and the confidence readout:

* DCPO: shared three-tag prompt and integer verbalized confidence;
* VL-Calibration: native five-part prompt and the preregistered harmonic mean of
  vision/reasoning confidence.

The script is shardable so a two-GPU evaluation launches one independent process
per GPU and merges the JSONL files on CPU.  Invalid confidence is retained with
``c=0.5`` and a validity flag, matching the frozen MedGemma comparator protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from PIL import Image

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(EXP))

from src.data.correct_v2 import correct_v2  # noqa: E402
from src.data.parser import parse_output, parse_vl_native  # noqa: E402
from src.data.schema import read_manifest  # noqa: E402

PROMPTS = {
    "dcpo": EXP / "configs" / "prompts" / "shared_prompt.jinja",
    "rlcr": EXP / "configs" / "prompts" / "shared_prompt.jinja",
    "vl_calibration": EXP / "configs" / "prompts" / "vl_calibration_native.jinja",
}
DEFAULT_MAX_NEW_TOKENS = {"dcpo": 256, "rlcr": 256, "vl_calibration": 512}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def render_prompt(template_text: str, question: str) -> str:
    """Render the frozen one-variable Jinja prompt without changing its wording."""

    content = f"Question: {question}"
    if "{{ content }}" not in template_text:
        return f"{template_text.strip()}\n\n{content}"
    # The checked-in templates use comments and one scalar substitution only.
    # Keeping this tiny renderer avoids making inference depend on a Jinja package.
    rendered = re.sub(r"\{#.*?#\}", "", template_text, flags=re.DOTALL)
    return rendered.replace("{{ content }}", content).strip()


def parse_completion(method: str, text: str) -> tuple[str | None, float, bool, dict]:
    # RLCR and DCPO both emit the shared <answer>/<confidence> contract; only
    # VL-Calibration uses its native dual-confidence format.
    if method in ("dcpo", "rlcr"):
        parsed = parse_output(text)
        confidence = float(parsed.confidence) if parsed.confidence_valid else 0.5
        extra = {"raw_confidence": parsed.raw_confidence}
    else:
        parsed = parse_vl_native(text)
        confidence = float(parsed.confidence) if parsed.confidence_valid else 0.5
        extra = {
            "vision_confidence": parsed.vision_confidence,
            "reasoning_confidence": parsed.reasoning_confidence,
        }
    return parsed.answer, confidence, bool(parsed.confidence_valid), {
        "answer_valid": bool(parsed.answer_valid),
        **extra,
    }


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=sorted(PROMPTS))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--blank-image", action="store_true",
                        help="replace every image with neutral grey (no-image control)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        raise ValueError("invalid shard configuration")
    if not (args.model / "config.json").is_file() or not list(args.model.glob("*.safetensors")):
        raise SystemExit(f"merged model is incomplete: {args.model}")

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(1)
    prompt_path = args.prompt or PROMPTS[args.method]
    prompt_text = prompt_path.read_text(encoding="utf-8")
    max_new_tokens = args.max_new_tokens or DEFAULT_MAX_NEW_TOKENS[args.method]

    processor = AutoProcessor.from_pretrained(args.model, use_fast=False)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(args.device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    records = read_manifest(args.manifest)[args.shard :: args.num_shards]
    if args.limit:
        records = records[: args.limit]
    rows: list[dict] = []
    for index, record in enumerate(records, start=1):
        image_path = args.repo_root / record.image_path
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            if args.blank_image:
                # Visual-ablation control: same geometry, no visual evidence.
                # Whatever the model still answers correctly it answered from
                # the question text alone.
                image = Image.new("RGB", image.size, (128, 128, 128))
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": render_prompt(prompt_text, record.question_raw)},
                ],
            }]
            rendered = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[rendered], images=[image], return_tensors="pt", padding=True
            ).to(args.device)

        prompt_length = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_return_sequences=1,
            )
        generated_ids = generated[0, prompt_length:]
        raw = processor.decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        answer, confidence, confidence_valid, extra = parse_completion(args.method, raw)
        z = int(correct_v2(answer or "", record.gold_raw, record.answer_type))
        rows.append({
            "qa_id": record.qa_id,
            "image_id": record.image_id,
            "image_path": record.image_path,
            "gold": record.gold_raw,
            "question": record.question_raw,
            "answer_type": record.answer_type,
            "family": record.family,
            "pred": answer,
            "c": confidence,
            "conf_valid": confidence_valid,
            "z": z,
            "raw": raw,
            **extra,
        })
        if index % 32 == 0 or index == len(records):
            print(
                f"[trackb-{args.method} shard={args.shard}] {index}/{len(records)}",
                flush=True,
            )
        del inputs, generated

    atomic_jsonl(args.output, rows)
    audit = {
        "schema": "medgemma_trackb_greedy_v1",
        "method": args.method,
        "model": str(args.model.resolve()),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256(args.manifest),
        "prompt": str(prompt_path.resolve()),
        "prompt_sha256": sha256(prompt_path),
        "decoding": {"do_sample": False, "max_new_tokens": max_new_tokens},
        "shard": args.shard,
        "num_shards": args.num_shards,
        "rows": len(rows),
        "accuracy": sum(row["z"] for row in rows) / len(rows) if rows else None,
        "answer_valid_rate": sum(row["answer_valid"] for row in rows) / len(rows) if rows else None,
        "confidence_valid_rate": sum(row["conf_valid"] for row in rows) / len(rows) if rows else None,
        "invalid_confidence_policy": "c=0.5 and retain conf_valid=false",
    }
    args.output.with_suffix(".audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
