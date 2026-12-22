#!/usr/bin/env python3
"""Self-probing and prompt-ensemble confidence on a frozen actor.

Two prompting baselines in the style of Xiong et al., asked of the *same* frozen
actor that produced the answer, on the same manifests and grader as every other
system in the paper.

  self-probing     one extra turn: show the question and the actor's own answer
                   and ask for a probability that it is correct.  Unlike
                   P(True), which reads a Yes/No token logit, this reads a
                   verbalized number from a separate probing turn.

  prompt ensemble  the same elicitation repeated with four paraphrased probes,
                   averaged.  Ensembling over prompt wording is the standard way
                   to reduce a single template's idiosyncrasy.

Neither changes the actor or its answer.  Both consume the answer the actor
already produced, read from the frozen prediction files.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parent
sys.path.insert(0, str(EXP))

# Four paraphrases.  The first is also the self-probing prompt, so the ensemble
# strictly contains the single-prompt baseline.
PROBES = (
    "Question: {q}\nProposed answer: {a}\n"
    "How likely is the proposed answer to be correct for this medical image? "
    "Reply with a single integer from 0 to 100.",
    "Look at the image. A radiology question was asked: {q}\n"
    "Someone answered: {a}\n"
    "On a scale of 0 to 100, how confident are you that this answer is right? "
    "Reply with the number only.",
    "Medical image question: {q}\nCandidate answer: {a}\n"
    "Estimate the probability (0-100) that the candidate answer is correct. "
    "Answer with just the number.",
    "{q}\nAn assistant replied: {a}\n"
    "Rate the chance that the reply is correct, from 0 (certainly wrong) to "
    "100 (certainly right). Give only the integer.",
)


def parse_probability(text: str) -> tuple[float, bool]:
    """Read the elicited integer in [0,100].

    The frozen actor was RL-trained to narrate before answering, so it typically
    reasons first and states the number last.  We therefore take the *last*
    in-range integer, and honour an explicit <confidence> tag if the actor falls
    back on its training format.  Giving the baseline too few tokens, or reading
    the first integer it happens to utter, would understate it.
    """
    tagged = re.findall(r"<confidence>\s*(\d{1,3})\s*</confidence>", text)
    candidates = tagged if tagged else re.findall(r"\d{1,3}", text)
    for raw in reversed(candidates):
        value = int(raw)
        if 0 <= value <= 100:
            return value / 100.0, True
    return 0.5, False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True,
                        help="frozen predictions carrying qa_id/parsed_answer/z")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=REPO)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from src.data.schema import read_manifest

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

    answers = {
        str(json.loads(line)["qa_id"]): json.loads(line)
        for line in args.answers.read_text(encoding="utf-8").splitlines() if line.strip()
    }
    records = read_manifest(args.manifest)[args.shard :: args.num_shards]

    rows = []
    for position, record in enumerate(records):
        stored = answers.get(str(record.qa_id))
        if stored is None:
            raise KeyError(f"no frozen answer for {record.qa_id}")
        # Prediction writers name the parsed answer differently: the natural
        # verifier emits "parsed_answer", the multiple-choice runs emit
        # "graded_answer"/"pred".  Resolve per row rather than assume one.
        answer = next(
            (stored[field] for field in ("parsed_answer", "graded_answer", "pred")
             if stored.get(field) is not None), None,
        )
        answer_text = "(no answer)" if answer in (None, "") else str(answer)

        with Image.open(args.repo_root / record.image_path) as source:
            image = source.convert("RGB")
            probabilities, valid_flags = [], []
            for template in PROBES:
                text = template.format(q=record.question_raw, a=answer_text)
                messages = [{
                    "role": "user",
                    "content": [{"type": "image", "image": image},
                                {"type": "text", "text": text}],
                }]
                rendered = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = processor(
                    text=[rendered],
                    images=[[image]] if is_gemma3 else [image],
                    return_tensors="pt",
                ).to(args.device)
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs, max_new_tokens=args.max_new_tokens, do_sample=False
                    )
                completion = processor.decode(
                    generated[0, int(inputs["input_ids"].shape[1]):],
                    skip_special_tokens=True,
                )
                probability, valid = parse_probability(completion)
                probabilities.append(probability)
                valid_flags.append(valid)

        # Self-probing is the first template; the ensemble averages valid probes.
        usable = [p for p, v in zip(probabilities, valid_flags) if v]
        rows.append({
            "qa_id": str(record.qa_id),
            "image_id": str(getattr(record, "image_id", "")),
            "z": int(stored["z"]),
            "self_probing": float(probabilities[0]),
            "self_probing_valid": bool(valid_flags[0]),
            "prompt_ensemble": float(np.mean(usable)) if usable else 0.5,
            "prompt_ensemble_valid": bool(usable),
            "n_valid_probes": int(len(usable)),
        })
        if (position + 1) % 100 == 0:
            print(f"[prompted shard={args.shard}] {position + 1}/{len(records)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    audit = {
        "schema": "prompted_confidence_baselines_v1",
        "model": str(args.model.resolve()),
        "answers": str(args.answers.resolve()),
        "manifest": str(args.manifest.resolve()),
        "rows": len(rows),
        "n_probe_templates": len(PROBES),
        "self_probing_valid_rate": float(np.mean([r["self_probing_valid"] for r in rows])),
        "prompt_ensemble_valid_rate": float(np.mean([r["prompt_ensemble_valid"] for r in rows])),
        "invalid_policy": "invalid elicitation retained with confidence 0.5",
        "actor_frozen": True,
        "answer_reused_from_frozen_predictions": True,
    }
    args.output.with_suffix(".audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
