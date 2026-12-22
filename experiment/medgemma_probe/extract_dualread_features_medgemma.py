#!/usr/bin/env python3
"""Extract frozen DualRead-v1 natural states from a MedGemma/Gemma3 actor.

This is the Gemma3 adapter for ``experiment/dualread_portable.py``.  The
scientific feature definitions are unchanged from the Qwen implementation; the
only model-specific behavior here is Gemma3 processing, multimodal token types,
and image-token discovery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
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

from dualread_portable import (  # noqa: E402
    RECIPE_ID,
    TokenPositions,
    decoder_statistics,
    extract_sample_features,
)
from src.data.correct_v2 import correct_v2, normalize_text  # noqa: E402
from src.data.parser import parse_output  # noqa: E402
from src.data.schema import read_manifest  # noqa: E402

PROMPT_PATH = EXP / "configs" / "prompts" / "shared_prompt.jinja"
PROMPT = PROMPT_PATH.read_text(encoding="utf-8").strip()

ANSWER_BLOCK = re.compile(
    r"(<answer>\s*)(.*?)(\s*</answer>)",
    flags=re.IGNORECASE | re.DOTALL,
)
OPTION_SELECTION = re.compile(
    r"^\s*\(?\s*([A-H])\s*[\.\):,]?\s*(.*?)\s*$",
    flags=re.IGNORECASE | re.DOTALL,
)


def load_mc_options(path: Path) -> dict[str, dict[str, str]]:
    options = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        values = row.get("option_letters")
        if isinstance(values, dict):
            options[str(row["qa_id"])] = {
                str(letter).upper(): str(text) for letter, text in values.items()
            }
    return options


def canonical_mc_replay(
    raw_completion: str,
    answer: str | None,
    options: dict[str, str] | None,
) -> tuple[str, str | None, bool]:
    """Replace a selected option label with its full text for MC state replay."""

    if not answer or not options:
        return raw_completion, answer, False
    match = OPTION_SELECTION.fullmatch(answer)
    canonical = None
    if match:
        letter = match.group(1).upper()
        remainder = match.group(2).strip(" .:,)-\t\n")
        if letter in options and (
            not remainder
            or normalize_text(remainder) == normalize_text(options[letter])
        ):
            canonical = options[letter]
    if canonical is None:
        normalized = normalize_text(answer)
        canonical = next(
            (
                text
                for text in options.values()
                if normalized == normalize_text(text)
            ),
            None,
        )
    if canonical is None:
        return raw_completion, answer, False
    replay, count = ANSWER_BLOCK.subn(
        lambda found: f"{found.group(1)}{canonical}{found.group(3)}",
        raw_completion,
        count=1,
    )
    return replay, canonical, bool(count and canonical != answer)


def find_subsequence(sequence: list[int], pattern: list[int], start: int = 0) -> int:
    if not pattern:
        return -1
    limit = len(sequence) - len(pattern) + 1
    for index in range(start, max(start, limit)):
        if sequence[index : index + len(pattern)] == pattern:
            return index
    return -1


def answer_boundaries(tokenizer, generated_ids: list[int]) -> dict:
    """Exact Qwen boundary contract, applied to the Gemma tokenizer."""

    open_ids = tokenizer.encode("<answer", add_special_tokens=False)
    close_ids = tokenizer.encode("</answer", add_special_tokens=False)
    open_at = find_subsequence(generated_ids, open_ids)
    open_tail = open_at + len(open_ids) if open_at >= 0 else -1
    open_tail_text = (
        tokenizer.decode([generated_ids[open_tail]])
        if 0 <= open_tail < len(generated_ids)
        else ""
    )
    after_open = open_tail_text.split(">", 1)[1] if ">" in open_tail_text else ""
    answer_start = (
        open_tail if after_open.strip() else open_tail + 1
    ) if open_tail >= 0 else -1
    close_at = (
        find_subsequence(generated_ids, close_ids, start=open_tail + 1)
        if answer_start >= 0
        else -1
    )
    close_tail = close_at + len(close_ids) if close_at >= 0 else -1
    valid = (
        open_at >= 0
        and close_at > answer_start
        and open_tail < len(generated_ids)
        and close_tail < len(generated_ids)
        and ">" in tokenizer.decode([generated_ids[open_tail]])
        and ">" in tokenizer.decode([generated_ids[close_tail]])
    )
    if not valid:
        try:
            decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
            decode_prefix = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
        except TypeError:
            decoded = tokenizer.decode(generated_ids)
            decode_prefix = tokenizer.decode
        open_char = decoded.find("<answer>")
        answer_char = open_char + len("<answer>") if open_char >= 0 else -1
        close_char = decoded.find("</answer>", answer_char) if answer_char >= 0 else -1
        close_end_char = close_char + len("</answer>") if close_char >= 0 else -1
        if open_char >= 0 and close_char > answer_char:
            ends = [
                len(decode_prefix(generated_ids[: index + 1]))
                for index in range(len(generated_ids))
            ]
            starts = [0, *ends[:-1]]
            mapped_answer = [
                index
                for index, (left, right) in enumerate(zip(starts, ends))
                if right > answer_char and left < close_char
            ]
            mapped_stop = next(
                (index + 1 for index, right in enumerate(ends) if right >= close_end_char),
                -1,
            )
            if mapped_answer and mapped_stop > 0:
                answer_indices = mapped_answer
                prefix_stop = mapped_stop
                close_index = mapped_stop - 1
                reasoning_count = sum(right <= open_char for right in ends)
                valid = True
    if valid:
        if close_at >= 0 and close_tail >= 0:
            answer_indices = list(range(answer_start, close_at))
            prefix_stop = close_tail + 1
            close_index = prefix_stop - 1
            reasoning_count = open_at
    else:
        fallback = max(0, len(generated_ids) - 1)
        answer_indices = [fallback]
        prefix_stop = max(1, len(generated_ids))
        close_index = fallback
        reasoning_count = max(0, fallback)
    return {
        "valid": bool(valid),
        "answer_indices": answer_indices,
        "prefix_stop": prefix_stop,
        "close_index": close_index,
        "reasoning_count": reasoning_count,
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_chunk(path: Path, arrays: dict[str, np.ndarray], rows: list[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)
    metadata_path = path.with_suffix(".jsonl")
    temporary_metadata = metadata_path.with_suffix(".jsonl.tmp")
    with temporary_metadata.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
    os.replace(temporary_metadata, metadata_path)


def _complete_model(path: Path) -> bool:
    return (path / "config.json").is_file() and bool(list(path.glob("*.safetensors")))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=REPO)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--attention-temperature", type=float, default=0.1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--canonicalize-mc-answer",
        action="store_true",
        help="replay the full selected option text instead of an A-H label",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if not _complete_model(args.model):
        raise SystemExit(f"model is incomplete: {args.model}")
    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        raise ValueError("invalid shard configuration")

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(1)
    # Explicit slow processor preserves the processor implementation saved with
    # the frozen MedGemma checkpoint and avoids a future transformers default change.
    processor = AutoProcessor.from_pretrained(args.model, use_fast=False)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(args.device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    if model.config.model_type != "gemma3":
        raise ValueError(f"expected gemma3 model, found {model.config.model_type!r}")
    image_token_id = getattr(model.config, "image_token_id", None)
    if image_token_id is None:
        image_token_id = getattr(model.config, "image_token_index", None)
    if image_token_id is None:
        raise ValueError("Gemma3 config exposes no image token id")
    image_token_id = int(image_token_id)
    expected_visual_tokens = int(model.config.mm_tokens_per_image)
    hidden_size = int(model.config.text_config.hidden_size)

    records = read_manifest(args.manifest)[args.shard :: args.num_shards]
    mc_options = load_mc_options(args.manifest) if args.canonicalize_mc_answer else {}
    if args.limit:
        records = records[: args.limit]
    out_dir = args.out_root / f"shard_{args.shard:02d}_of_{args.num_shards:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    completed = malformed = chunks_written = 0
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
            print(f"[medgemma dualread shard={args.shard}] resume {chunk_path.name}", flush=True)
            continue

        values: dict[str, list] = {
            "keys": [],
            "prompt_state": [],
            "answer_close": [],
            "answer_mean": [],
            "visual_mean": [],
            "visual_attn": [],
            "stats": [],
            "z": [],
        }
        metadata: list[dict] = []

        for record in records[start:stop]:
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

            prompt_length = int(inputs["input_ids"].shape[1])
            prompt_token_types = inputs.get("token_type_ids")
            if prompt_token_types is None:
                raise RuntimeError("Gemma3 processor did not return token_type_ids")
            prompt_image_mask = inputs["input_ids"][0] == image_token_id
            visual_count = int(prompt_image_mask.sum().item())
            if visual_count != expected_visual_tokens:
                raise RuntimeError(
                    f"{record.qa_id}: expected {expected_visual_tokens} image tokens, "
                    f"found {visual_count}"
                )

            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    num_return_sequences=1,
                )
            generated_ids = generated[0, prompt_length:].tolist()
            raw_completion = processor.decode(
                generated_ids, skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            natural_parsed = parse_output(raw_completion)
            replay_completion, canonical_answer, mc_canonicalized = canonical_mc_replay(
                raw_completion,
                natural_parsed.answer,
                mc_options.get(record.qa_id),
            )
            if replay_completion != raw_completion:
                generated_ids = processor.tokenizer.encode(
                    replay_completion, add_special_tokens=False
                )
                generated_prefix = torch.as_tensor(
                    generated_ids,
                    dtype=inputs["input_ids"].dtype,
                    device=inputs["input_ids"].device,
                )
            else:
                generated_prefix = generated[0, prompt_length:]
            parsed = parse_output(replay_completion)
            boundary = answer_boundaries(processor.tokenizer, generated_ids)
            malformed += int(not boundary["valid"] or not parsed.answer_valid)

            prefix_stop = int(boundary["prefix_stop"])
            trimmed_generated = generated_prefix[:prefix_stop]
            full_ids = torch.cat([inputs["input_ids"][0], trimmed_generated], dim=0)[None, :]
            generated_token_types = torch.zeros(
                (1, prefix_stop), dtype=prompt_token_types.dtype, device=args.device
            )
            full_token_types = torch.cat(
                [prompt_token_types, generated_token_types], dim=1
            )
            full_attention = torch.ones_like(full_ids)
            replay_inputs = {
                "input_ids": full_ids,
                "attention_mask": full_attention,
                "token_type_ids": full_token_types,
                "pixel_values": inputs.get("pixel_values"),
                "use_cache": False,
                "return_dict": True,
            }
            replay_inputs = {key: value for key, value in replay_inputs.items() if value is not None}
            with torch.inference_mode():
                hidden = model.model(**replay_inputs).last_hidden_state[0]

            answer_positions = [
                prompt_length + int(index) for index in boundary["answer_indices"]
            ]
            prediction_positions = torch.as_tensor(
                [position - 1 for position in answer_positions],
                dtype=torch.long,
                device=hidden.device,
            )
            answer_token_ids = torch.as_tensor(
                [generated_ids[int(index)] for index in boundary["answer_indices"]],
                dtype=torch.long,
                device=hidden.device,
            )
            with torch.inference_mode():
                answer_logits = model.lm_head(hidden.index_select(0, prediction_positions))
            stats = decoder_statistics(
                answer_logits,
                answer_token_ids,
                reasoning_token_count=int(boundary["reasoning_count"]),
                generated_prefix_token_count=prefix_stop,
                answer_format_valid=bool(boundary["valid"]),
            )
            positions = TokenPositions(
                prompt_last=prompt_length - 1,
                answer_tokens=answer_positions,
                answer_close=prompt_length + int(boundary["close_index"]),
                image_tokens=torch.nonzero(
                    full_ids[0] == image_token_id, as_tuple=False
                ).flatten().tolist(),
            )
            sample = extract_sample_features(
                hidden,
                positions,
                decoder_stats=stats,
                attention_temperature=args.attention_temperature,
            )
            z = int(correct_v2(parsed.answer or "", record.gold_raw, record.answer_type))

            values["keys"].append(record.qa_id)
            for name in (
                "prompt_state", "answer_close", "answer_mean", "visual_mean", "visual_attn", "stats"
            ):
                values[name].append(getattr(sample, name))
            values["z"].append(z)
            metadata.append({
                "qa_id": record.qa_id,
                "image_id": record.image_id,
                "image_path": record.image_path,
                "question": record.question_raw,
                "gold": record.gold_raw,
                "answer_type": record.answer_type,
                "family": record.family,
                "parsed_answer": parsed.answer,
                "natural_parsed_answer": natural_parsed.answer,
                "mc_answer_canonicalized": mc_canonicalized,
                "answer_valid": parsed.answer_valid,
                "confidence_valid": parsed.confidence_valid,
                "verbalized_confidence": parsed.confidence,
                "z": z,
                "raw_completion": raw_completion,
                "replay_completion": replay_completion,
                "visual_tokens": visual_count,
            })
            del inputs, generated, full_ids, hidden, answer_logits

        arrays = {
            "keys": np.asarray(values["keys"], dtype=str),
            "prompt_state": np.asarray(values["prompt_state"], dtype=np.float32),
            "answer_close": np.asarray(values["answer_close"], dtype=np.float32),
            "answer_mean": np.asarray(values["answer_mean"], dtype=np.float32),
            "visual_mean": np.asarray(values["visual_mean"], dtype=np.float32),
            "visual_attn": np.asarray(values["visual_attn"], dtype=np.float32),
            "stats": np.asarray(values["stats"], dtype=np.float32),
            "z": np.asarray(values["z"], dtype=np.int8),
        }
        for name in (
            "prompt_state", "answer_close", "answer_mean", "visual_mean", "visual_attn"
        ):
            if arrays[name].shape != (stop - start, hidden_size):
                raise RuntimeError(f"bad {name} shape: {arrays[name].shape}")
        write_chunk(chunk_path, arrays, metadata)
        completed += stop - start
        chunks_written += 1
        print(
            f"[medgemma dualread shard={args.shard}] "
            f"{completed}/{len(records)} -> {chunk_path.name}",
            flush=True,
        )

    audit = {
        "schema": "medgemma_dualread_natural_features_v1",
        "recipe_id": RECIPE_ID,
        "model_family": "gemma3",
        "model": str(args.model.resolve()),
        "model_config_sha256": sha256(args.model / "config.json"),
        "processor_config_sha256": sha256(args.model / "processor_config.json"),
        "prompt": str(PROMPT_PATH.resolve()),
        "prompt_sha256": sha256(PROMPT_PATH),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256(args.manifest),
        "shard": args.shard,
        "num_shards": args.num_shards,
        "rows": len(records),
        "completed": completed,
        "chunks": chunks_written,
        "malformed_or_missing_answer_span": malformed,
        "hidden_size": hidden_size,
        "image_token_id": image_token_id,
        "visual_tokens_per_image": expected_visual_tokens,
        "attention_temperature": args.attention_temperature,
        "decoding": {"greedy": True, "max_new_tokens": args.max_new_tokens},
        "gemma3_adaptations": {
            "processor": "Gemma3Processor(use_fast=False)",
            "token_type_ids_preserved": True,
            "generated_token_type": 0,
            "image_tokens": "config.image_token_id",
            "decoder_hidden_size": hidden_size,
        },
        "feature_contract": {
            "actor_frozen_during_readout_extraction": True,
            "one_natural_greedy_generation": True,
            "teacher_replay_stops_at_answer_end": True,
            "confidence_tokens_excluded": True,
            "gold_used_only_for_z_after_features": True,
            "pair_or_counterfactual_training_rows": False,
        },
    }
    audit_path = out_dir / "audit.json"
    temporary = audit_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, audit_path)
    print(json.dumps(audit, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
