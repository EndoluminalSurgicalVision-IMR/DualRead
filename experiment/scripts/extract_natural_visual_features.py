#!/usr/bin/env python3
"""Generate final-actor greedy answers and extract natural verifier features.

This is deliberately a *natural-state* extractor.  The frozen actor first produces
one greedy completion from the ordinary medical-VQA prompt.  The exact generated
prefix through ``</answer>`` is then replayed once to collect:

* answer-end and answer-span hidden states;
* final-layer hidden states at image-token positions, pooled without labels;
* decoder likelihood/entropy/margin statistics on the generated answer tokens.

No gold label, pair graph, counterfactual prefix, or confidence token is used to
construct a feature.  Gold is read only after feature extraction to record the
binary correctness target for the frozen verifier.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parent
sys.path.insert(0, str(EXP))

from src.data.correct_v2 import correct_v2, normalize_text  # noqa: E402
from src.data.image_processing import MAX_PIXELS, MIN_PIXELS  # noqa: E402
from src.data.parser import parse_output  # noqa: E402
from src.data.schema import read_manifest  # noqa: E402

PROMPT = (EXP / "configs" / "prompts" / "shared_prompt.jinja").read_text(
    encoding="utf-8"
).strip()

STAT_NAMES = (
    "answer_mean_logprob",
    "answer_min_logprob",
    "answer_mean_entropy",
    "answer_max_entropy",
    "answer_mean_top12_margin",
    "answer_min_top12_margin",
    "answer_token_count",
    "reasoning_token_count",
    "generated_prefix_token_count",
    "answer_format_valid",
)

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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_subsequence(sequence: list[int], pattern: list[int], start: int = 0) -> int:
    if not pattern:
        return -1
    limit = len(sequence) - len(pattern) + 1
    for index in range(start, max(start, limit)):
        if sequence[index : index + len(pattern)] == pattern:
            return index
    return -1


def answer_boundaries(tokenizer, generated_ids: list[int]) -> dict:
    # Qwen's tokenizer may merge the closing ``>`` with following whitespace
    # (e.g. ``</answer>\n``), so matching the complete tag tokenization is not
    # stable.  Match the unambiguous tag prefixes and consume one tail token.
    open_ids = tokenizer.encode("<answer", add_special_tokens=False)
    close_ids = tokenizer.encode("</answer", add_special_tokens=False)
    open_at = find_subsequence(generated_ids, open_ids)
    open_tail = open_at + len(open_ids) if open_at >= 0 else -1
    # BPE can fuse the delimiter and the first answer surface into one atom
    # (Qwen commonly emits a single ``>No`` token).  Such a token is both the
    # opening-tag tail and the first answer token; skipping it silently erased
    # short closed answers and forced the malformed-output fallback.  Include it
    # whenever non-whitespace content follows the first ``>``.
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
        # A second BPE edge case fuses answer punctuation with the closing tag
        # (for example one token decodes to ``.</``).  Exact decoded-character
        # spans are the authoritative fallback.  Prefix decoding maps those
        # spans back to the original generated token indices without re-tokenizing
        # or altering the model trajectory.
        try:
            decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
            decode_prefix = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
        except TypeError:  # minimal tokenizer used by the unit test
            decoded = tokenizer.decode(generated_ids)
            decode_prefix = tokenizer.decode
        open_char = decoded.find("<answer>")
        answer_char = open_char + len("<answer>") if open_char >= 0 else -1
        close_char = decoded.find("</answer>", answer_char) if answer_char >= 0 else -1
        close_end_char = close_char + len("</answer>") if close_char >= 0 else -1
        if open_char >= 0 and close_char > answer_char:
            ends = [len(decode_prefix(generated_ids[: index + 1])) for index in range(len(generated_ids))]
            starts = [0, *ends[:-1]]
            mapped_answer = [
                index for index, (left, right) in enumerate(zip(starts, ends))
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
        # Preserve character-fallback mappings when the token-subsequence path
        # failed; otherwise use its cheaper exact indices.
        if close_at >= 0 and close_tail >= 0:
            answer_indices = list(range(answer_start, close_at))
            prefix_stop = close_tail + 1
            close_index = prefix_stop - 1
            reasoning_count = open_at
    else:
        # Deployment must still receive a score for malformed output.  Use the
        # last generated token as a deterministic fallback and expose the flag.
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


def normalized_attention_pool(torch, answer_state, visual_states, temperature: float):
    query = torch.nn.functional.normalize(answer_state.float(), dim=-1)
    keys = torch.nn.functional.normalize(visual_states.float(), dim=-1)
    scores = keys @ query
    weights = torch.softmax(scores / temperature, dim=0)
    return (weights[:, None] * visual_states.float()).sum(dim=0)


def decoder_statistics(torch, logits, selected_ids: list[int], boundary: dict) -> np.ndarray:
    answer_local = boundary["answer_indices"]
    # ``logits`` is already sliced to the positions predicting answer tokens.
    answer_logits = logits.float()
    selected = torch.as_tensor(
        [selected_ids[index] for index in answer_local],
        device=answer_logits.device,
        dtype=torch.long,
    )
    log_probs = torch.log_softmax(answer_logits, dim=-1)
    selected_log_probs = log_probs.gather(1, selected[:, None]).squeeze(1)
    probabilities = log_probs.exp()
    entropy = -(probabilities * log_probs).sum(dim=-1)
    top2 = torch.topk(answer_logits, k=2, dim=-1).values
    margins = top2[:, 0] - top2[:, 1]
    return np.asarray(
        [
            selected_log_probs.mean().item(),
            selected_log_probs.min().item(),
            entropy.mean().item(),
            entropy.max().item(),
            margins.mean().item(),
            margins.min().item(),
            len(answer_local),
            boundary["reasoning_count"],
            boundary["prefix_stop"],
            float(boundary["valid"]),
        ],
        dtype=np.float32,
    )


def write_chunk(path: Path, arrays: dict[str, np.ndarray], rows: list[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)
    meta = path.with_suffix(".jsonl")
    temporary_meta = meta.with_suffix(".jsonl.tmp")
    with temporary_meta.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
    os.replace(temporary_meta, meta)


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

    if not (args.model / "config.json").exists() or not list(args.model.glob("*.safetensors")):
        raise SystemExit(f"merged model is incomplete: {args.model}")
    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        raise ValueError("invalid shard configuration")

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

    records = read_manifest(args.manifest)[args.shard :: args.num_shards]
    mc_options = load_mc_options(args.manifest) if args.canonicalize_mc_answer else {}
    if args.limit:
        records = records[: args.limit]
    out_dir = args.out_root / f"shard_{args.shard:02d}_of_{args.num_shards:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    image_token_id = int(model.config.image_token_id)
    hidden_size = int(model.config.text_config.hidden_size)
    completed = 0
    malformed = 0
    chunks_written = 0

    for start in range(0, len(records), args.chunk_size):
        stop = min(start + args.chunk_size, len(records))
        chunk_path = out_dir / f"chunk_{start:06d}_{stop:06d}.npz"
        if chunk_path.exists() and chunk_path.with_suffix(".jsonl").exists():
            with np.load(chunk_path) as existing:
                if len(existing["keys"]) != stop - start:
                    raise ValueError(f"incomplete existing chunk: {chunk_path}")
            completed += stop - start
            chunks_written += 1
            print(f"[natural-feature shard={args.shard}] resume {chunk_path.name}", flush=True)
            continue

        values: dict[str, list[np.ndarray | str | int]] = {
            "keys": [],
            "answer_close": [],
            "answer_mean": [],
            "visual_mean": [],
            "visual_attn": [],
            "stats": [],
            "z": [],
        }
        metadata: list[dict] = []

        for rec in records[start:stop]:
            question = f"{PROMPT}\n\nQuestion: {rec.question_raw}"
            image_path = str(args.repo_root / rec.image_path)
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": question},
            ]}]
            rendered = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[rendered], images=image_inputs, videos=video_inputs,
                return_tensors="pt", padding=True,
            ).to(args.device)
            prompt_length = int(inputs["input_ids"].shape[1])
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens,
                    do_sample=False, num_return_sequences=1,
                )
            generated_ids = generated[0, prompt_length:].tolist()
            raw_completion = processor.decode(generated_ids, skip_special_tokens=True)
            natural_parsed = parse_output(raw_completion)
            replay_completion, canonical_answer, mc_canonicalized = canonical_mc_replay(
                raw_completion,
                natural_parsed.answer,
                mc_options.get(rec.qa_id),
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

            trimmed_generated = generated_prefix[: boundary["prefix_stop"]]
            full_ids = torch.cat([inputs["input_ids"][0], trimmed_generated], dim=0)[None, :]
            full_attention = torch.ones_like(full_ids)
            model_inputs = {
                "input_ids": full_ids,
                "attention_mask": full_attention,
                "pixel_values": inputs.get("pixel_values"),
                "pixel_values_videos": inputs.get("pixel_values_videos"),
                "image_grid_thw": inputs.get("image_grid_thw"),
                "video_grid_thw": inputs.get("video_grid_thw"),
                "use_cache": False,
            }
            model_inputs = {key: value for key, value in model_inputs.items() if value is not None}
            with torch.inference_mode():
                hidden = model.model(**model_inputs).last_hidden_state[0]

            answer_positions = torch.as_tensor(
                [prompt_length + index for index in boundary["answer_indices"]],
                device=hidden.device,
            )
            prediction_positions = answer_positions - 1
            with torch.inference_mode():
                answer_logits = model.lm_head(hidden[prediction_positions])
            answer_states = hidden[answer_positions].float()
            answer_mean = answer_states.mean(dim=0)
            answer_close = hidden[prompt_length + boundary["close_index"]].float()
            visual_mask = full_ids[0] == image_token_id
            visual_states = hidden[visual_mask].float()
            if visual_states.ndim != 2 or visual_states.shape[0] == 0:
                raise RuntimeError(f"{rec.qa_id}: no image-token hidden states")
            visual_mean = visual_states.mean(dim=0)
            visual_attn = normalized_attention_pool(
                torch, answer_mean, visual_states, args.attention_temperature
            )
            stats = decoder_statistics(
                torch, answer_logits, generated_ids, boundary
            )
            z = int(correct_v2(parsed.answer or "", rec.gold_raw, rec.answer_type))

            values["keys"].append(rec.qa_id)
            values["answer_close"].append(answer_close.cpu().numpy())
            values["answer_mean"].append(answer_mean.cpu().numpy())
            values["visual_mean"].append(visual_mean.cpu().numpy())
            values["visual_attn"].append(visual_attn.cpu().numpy())
            values["stats"].append(stats)
            values["z"].append(z)
            metadata.append({
                "qa_id": rec.qa_id,
                "image_id": rec.image_id,
                "image_path": rec.image_path,
                "question": rec.question_raw,
                "gold": rec.gold_raw,
                "answer_type": rec.answer_type,
                "family": rec.family,
                "parsed_answer": parsed.answer,
                "natural_parsed_answer": natural_parsed.answer,
                "mc_answer_canonicalized": mc_canonicalized,
                "answer_valid": parsed.answer_valid,
                "confidence_valid": parsed.confidence_valid,
                "verbalized_confidence": parsed.confidence,
                "z": z,
                "raw_completion": raw_completion,
                "replay_completion": replay_completion,
                "visual_tokens": int(visual_states.shape[0]),
            })
            del generated, full_ids, hidden, answer_logits

        arrays = {
            "keys": np.asarray(values["keys"], dtype=str),
            "answer_close": np.asarray(values["answer_close"], dtype=np.float32),
            "answer_mean": np.asarray(values["answer_mean"], dtype=np.float32),
            "visual_mean": np.asarray(values["visual_mean"], dtype=np.float32),
            "visual_attn": np.asarray(values["visual_attn"], dtype=np.float32),
            "stats": np.asarray(values["stats"], dtype=np.float32),
            "z": np.asarray(values["z"], dtype=np.int8),
        }
        for name in ("answer_close", "answer_mean", "visual_mean", "visual_attn"):
            if arrays[name].shape != (stop - start, hidden_size):
                raise RuntimeError(f"bad {name} shape: {arrays[name].shape}")
        write_chunk(chunk_path, arrays, metadata)
        completed += stop - start
        chunks_written += 1
        print(
            f"[natural-feature shard={args.shard}] {completed}/{len(records)} -> {chunk_path.name}",
            flush=True,
        )

    audit = {
        "schema": "final_actor_natural_visual_features_v1",
        "analysis_class": "DEVELOPMENT_VALIDATION_ONLY",
        "model": str(args.model.resolve()),
        "model_config_sha256": sha256(args.model / "config.json"),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256(args.manifest),
        "shard": args.shard,
        "num_shards": args.num_shards,
        "rows": len(records),
        "completed": completed,
        "chunks": chunks_written,
        "malformed_or_missing_answer_span": malformed,
        "hidden_size": hidden_size,
        "stat_names": STAT_NAMES,
        "attention_temperature": args.attention_temperature,
        "decoding": {"greedy": True, "max_new_tokens": args.max_new_tokens},
        "feature_contract": {
            "actor_frozen": True,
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
