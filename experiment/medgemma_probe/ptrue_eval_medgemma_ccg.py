#!/usr/bin/env python3
"""P(True) baseline on the MedGemma CCG hard-negative set (real + hardneg conditions).

Same protocol as ptrue_eval_medgemma.py, applied to
grounding_hardneg/medgemma_exact2gpu_3seed_v1/seed{seed}/{real,hardneg}_predictions.jsonl
(442 rows each; image_path/question/parsed_answer/z already embedded, no manifest join
needed). Produces per-condition P(True) predictions from which CCG-AUC can be computed.

Usage: ptrue_eval_medgemma_ccg.py --seed {17,29,43} --gpu N
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True, choices=(17, 29, 43))
ap.add_argument("--gpu", type=int, required=True)
args = ap.parse_args()

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

import os as _os
from pathlib import Path as _Path

# Repository layout is discovered from this file's location so the tree can live
# anywhere; both values can be overridden with environment variables.
REPO = _os.environ.get("DUALREAD_REPO", str(_Path(__file__).resolve().parents[2]))
EXP = _os.environ.get("DUALREAD_EXP", str(_Path(REPO) / "experiment"))
sys.path.insert(0, EXP)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

from src.evaluation.metrics import auroc, brier, reliability_equal_width  # noqa: E402

SEED = args.seed
_RUN_DIR = "medgemma_rlvr_seed43_2gpu" if SEED == 43 else f"medgemma_rlvr_seed{SEED}_2gpu_prospective1"
MODEL = f"{EXP}/medgemma_probe/runs/{_RUN_DIR}/ckpt/global_step_117/actor/huggingface"
HN_ROOT = f"{EXP}/medgemma_probe/grounding_hardneg/medgemma_exact2gpu_3seed_v1/seed{SEED}"
OUT = f"{EXP}/medgemma_probe/ptrue_medgemma_seed{SEED}_v1"
os.makedirs(OUT, exist_ok=True)

torch.set_num_threads(1)
processor = AutoProcessor.from_pretrained(MODEL, use_fast=False)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL, dtype=torch.bfloat16, attn_implementation="sdpa"
).to("cuda").eval()
for p in model.parameters():
    p.requires_grad_(False)
if model.config.model_type != "gemma3":
    raise ValueError(f"expected gemma3 model, found {model.config.model_type!r}")


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def p_true_one(question: str, answer: str, image_path: str) -> tuple[float, bool]:
    q = (
        f"Question: {question}\nProposed answer: {answer}\n"
        "Is the proposed answer correct for this medical image? "
        "Respond with a single word: Yes or No."
    )
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": q}]}]
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[rendered], images=[image], return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            out = model.generate(
                **inputs, max_new_tokens=1, do_sample=False,
                output_scores=True, return_dict_in_generate=True,
            )
    logits = out.scores[0][0].float()
    logprobs = torch.log_softmax(logits, dim=-1)
    topk = torch.topk(logprobs, 20)
    yes = no = None
    for logp, tid in zip(topk.values.tolist(), topk.indices.tolist()):
        tok = processor.tokenizer.decode([tid]).strip().lower()
        if tok in ("yes", "y", "true"):
            yes = logp if yes is None else max(yes, logp)
        elif tok in ("no", "n", "false"):
            no = logp if no is None else max(no, logp)
    if yes is None and no is None:
        return 0.5, False
    if yes is None:
        yes = no - 10.0
    if no is None:
        no = yes - 10.0
    m = max(yes, no)
    return math.exp(yes - m) / (math.exp(yes - m) + math.exp(no - m)), True


def ece15(c: np.ndarray, z: np.ndarray) -> float:
    return reliability_equal_width(c, z, 15)["ece"]


for condition in ("real", "hardneg"):
    rows = load(f"{HN_ROOT}/{condition}_predictions.jsonl")
    C, Z, recs, valid = [], [], [], 0
    for index, r in enumerate(rows):
        pt, ok = p_true_one(r["question"], r["parsed_answer"], os.path.join(REPO, r["image_path"]))
        valid += int(ok)
        C.append(pt)
        Z.append(int(r["z"]))
        recs.append({"qa_id": r["qa_id"], "p_true": pt, "z": int(r["z"]), "valid": ok, "condition": condition})
        if (index + 1) % 100 == 0:
            print(f"[P(True) medgemma seed{SEED} ccg_{condition}] {index + 1}/{len(rows)}", flush=True)
    C = np.array(C)
    Z = np.array(Z)
    print(
        f"[P(True) medgemma seed{SEED} ccg_{condition}] n={len(C)} valid={valid}/{len(C)} acc={Z.mean():.3f} "
        f"AUROC={auroc(C, Z):.3f} ECE15={ece15(C, Z):.3f} Brier={brier(C, Z):.3f}",
        flush=True,
    )
    with open(f"{OUT}/ccg_{condition}_predictions.jsonl", "w") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")

print("WROTE", OUT, flush=True)
