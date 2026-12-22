#!/usr/bin/env python3
"""Mid-layer statement activations for a SAPLMA-style probe.

SAPLMA (Azaria & Mitchell) trains a small feedforward classifier on a language
model's *hidden-layer* activation at the last token of a statement, and reports
that middle layers carry the truthfulness signal better than the final layer.
Every other probe in this paper reads the final layer, so SAPLMA needs its own
extraction.

Cost note: the actor's greedy completion is already frozen in the DualRead
feature cache, so we re-tokenize it and teacher-force one replay forward.  No
generation happens here, and the actor is never updated.

Layer choice is fixed in advance at 0.625 of depth -- the relative position of
the layer SAPLMA reports as best -- and is not searched over.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parent
sys.path.insert(0, str(EXP))

PROMPT = (EXP / "configs" / "prompts" / "shared_prompt.jinja").read_text(encoding="utf-8").strip()
DEPTH_FRACTION = 0.625


def cached_rows(feature_root: Path) -> list[dict]:
    """Frozen per-question metadata, including the actor's own completion."""
    rows: list[dict] = []
    for path in sorted(feature_root.glob("shard_*_of_*/chunk_*.jsonl")):
        rows.extend(
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        )
    if not rows:
        raise FileNotFoundError(f"no cached metadata below {feature_root}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True,
                        help="DualRead feature cache for this split (supplies completions)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=REPO)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(1)
    processor = AutoProcessor.from_pretrained(args.model, use_fast=False)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(args.device).eval()
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    is_gemma3 = model.config.model_type == "gemma3"
    n_layers = int(model.config.text_config.num_hidden_layers)
    # hidden_states[0] is the embedding output, so layer k lives at index k.
    layer_index = max(1, min(n_layers, round(DEPTH_FRACTION * n_layers)))

    rows = cached_rows(args.features)[args.shard :: args.num_shards]
    vectors, metadata = [], []
    for position, row in enumerate(rows):
        with Image.open(args.repo_root / row["image_path"]) as source:
            image = source.convert("RGB")
            question = f"{PROMPT}\n\nQuestion: {row['question']}"
            messages = [{
                "role": "user",
                "content": [{"type": "image", "image": image},
                            {"type": "text", "text": question}],
            }]
            rendered = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[rendered],
                images=[[image]] if is_gemma3 else [image],
                return_tensors="pt",
            ).to(args.device)
            completion_ids = processor.tokenizer(
                row["raw_completion"], add_special_tokens=False, return_tensors="pt"
            )["input_ids"].to(args.device)
            full = torch.cat([inputs["input_ids"], completion_ids], dim=1)
            replay = {"input_ids": full, "attention_mask": torch.ones_like(full),
                      "output_hidden_states": True, "use_cache": False, "return_dict": True}
            for key in ("pixel_values", "image_grid_thw"):
                if key in inputs:
                    replay[key] = inputs[key]
            if is_gemma3 and "token_type_ids" in inputs:
                replay["token_type_ids"] = torch.cat(
                    [inputs["token_type_ids"],
                     torch.zeros_like(completion_ids)], dim=1
                )
            with torch.inference_mode():
                output = model.model(**replay)
            # Last token of the statement, at the pre-committed middle layer.
            vectors.append(
                output.hidden_states[layer_index][0, -1, :].float().cpu().numpy().astype(np.float32)
            )
        metadata.append({
            "qa_id": str(row["qa_id"]), "image_id": str(row["image_id"]),
            "z": int(row["z"]), "answer_type": row.get("answer_type", ""),
        })
        if (position + 1) % 200 == 0:
            print(f"[saplma shard={args.shard}] {position + 1}/{len(rows)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        keys=np.asarray([m["qa_id"] for m in metadata], dtype=str),
        h=np.stack(vectors),
        z=np.asarray([m["z"] for m in metadata], dtype=np.int8),
    )
    args.output.with_suffix(".jsonl").write_text(
        "\n".join(json.dumps(m, sort_keys=True) for m in metadata) + "\n", encoding="utf-8"
    )
    audit = {
        "schema": "saplma_states_v1",
        "model": str(args.model.resolve()),
        "num_hidden_layers": n_layers,
        "layer_index": layer_index,
        "depth_fraction": DEPTH_FRACTION,
        "layer_preregistered_not_searched": True,
        "position": "last token of prompt+completion",
        "completion_source": "frozen DualRead cache (no generation performed)",
        "rows": len(metadata),
    }
    args.output.with_suffix(".audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
