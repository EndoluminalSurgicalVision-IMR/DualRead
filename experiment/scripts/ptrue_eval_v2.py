#!/usr/bin/env python3
"""P(True) baseline (Kadavath-style) on a frozen Qwen RLVR seed actor.

Reuses the already-generated greedy natural answers; does ONE follow-up
forward per item asking whether the proposed answer is correct, and reads
P(Yes) among the first-token logprobs.  Covers two evidence blocks that are
built from disjoint, already-frozen actor outputs:

  1. Reliability (SLAKE-test + VQA-RAD): proposed answer = the actor's own
     frozen natural-generation prediction (final_seed{seed}_fourgpu_v1).
  2. CCG hard-negative, both conditions (real / hardneg): proposed answer =
     the actor's own prediction on each image condition, cached in
     qwen_hardneg_ccg_fourgpu_3seed_v1/seed{seed}_{condition}.jsonl. The
     442-row hard-negative image pairing itself is seed-independent (same
     donor-image manifest for every actor); only the actor's answer/logits
     differ per seed.

No sampling; single greedy follow-up forward per item, matching the frozen
seed43 protocol this extends. Actor weights are never touched.

Usage: ptrue_eval_v2.py --seed {17,29,43} --gpu N [--skip-reliability]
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
ap.add_argument(
    "--skip-reliability",
    action="store_true",
    help="skip SLAKE-test/VQA-RAD (already computed); do only the CCG hard-negative extension",
)
ap.add_argument(
    "--extra-split",
    nargs=3,
    metavar=("TAG", "MANIFEST", "ANSWERS"),
    action="append",
    default=[],
    help="score one more split through the same frozen P(True) prompt; paths are "
         "absolute or relative to the experiment root",
)
ap.add_argument(
    "--only-extra",
    action="store_true",
    help="run only --extra-split work (skips the SLAKE/VQA-RAD and CCG parts)",
)
args = ap.parse_args()

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
# Keep the V1 engine in-process.  This evaluator is itself a standalone GPU
# process, so an additional engine subprocess adds no useful parallelism and
# can either inherit an initialized CUDA context (fork) or recursively import
# this CLI module (spawn).
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import os as _os
from pathlib import Path as _Path

# Repository layout is discovered from this file's location so the tree can live
# anywhere; both values can be overridden with environment variables.
REPO = _os.environ.get("DUALREAD_REPO", str(_Path(__file__).resolve().parents[2]))
EXP = _os.environ.get("DUALREAD_EXP", str(_Path(REPO) / "experiment"))
sys.path.insert(0, EXP)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

from src.evaluation.metrics import auroc, aurc, brier, reliability_equal_width  # noqa: E402

SEED = args.seed
_RUN_DIR = "v2__rlvr__seed43" if SEED == 43 else f"v2__rlvr__seed{SEED}__fourgpu_confirm1"
MODEL = f"{EXP}/runs_protocol/{_RUN_DIR}/ckpt/global_step_117/actor/huggingface"
OUT = f"{EXP}/artifacts/natural_visual_verifier/ptrue_seed{SEED}_v1"
os.makedirs(OUT, exist_ok=True)
proc = AutoProcessor.from_pretrained(MODEL)
MIN_PIX, MAX_PIX = 262144, 1048576


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def process_image(path: str):
    img = Image.open(path)
    img.load()
    wh = img.width * img.height
    if wh > MAX_PIX:
        r = (MAX_PIX / wh) ** 0.5
        img = img.resize((int(img.width * r), int(img.height * r)))
    wh = img.width * img.height
    if wh < MIN_PIX:
        r = (MIN_PIX / wh) ** 0.5
        img = img.resize((int(img.width * r), int(img.height * r)))
    return img.convert("RGB")


def build_prompt(question: str, answer: str) -> str:
    q = (
        f"Question: {question}\nProposed answer: {answer}\n"
        "Is the proposed answer correct for this medical image? "
        "Respond with a single word: Yes or No."
    )
    content = [{"type": "image"}, {"type": "text", "text": q}]
    return proc.apply_chat_template(
        [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
    )


llm = LLM(
    model=MODEL, trust_remote_code=True, dtype="bfloat16",
    gpu_memory_utilization=0.85, max_model_len=4096,
    limit_mm_per_prompt={"image": 1}, enforce_eager=False, disable_log_stats=True,
)
sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)


def p_true_from_logprobs(lp_dict) -> tuple[float, bool]:
    yes = no = None
    for _tid, lp in lp_dict.items():
        tok = (lp.decoded_token or "").strip().lower()
        if tok in ("yes", "y", "true"):
            yes = lp.logprob if yes is None else max(yes, lp.logprob)
        elif tok in ("no", "n", "false"):
            no = lp.logprob if no is None else max(no, lp.logprob)
    if yes is None and no is None:
        return 0.5, False
    if yes is None:
        yes = no - 10.0
    if no is None:
        no = yes - 10.0
    m = max(yes, no)
    return math.exp(yes - m) / (math.exp(yes - m) + math.exp(no - m)), True


def ece(c: np.ndarray, z: np.ndarray) -> float:
    return reliability_equal_width(c, z, 15)["ece"]


def run_batch(tag: str, items: list[dict]) -> list[dict]:
    inputs = [
        {
            "prompt": build_prompt(it["question"], it["answer"]),
            "multi_modal_data": {"image": process_image(it["image_path"])},
        }
        for it in items
    ]
    outs = llm.generate(inputs, sp)
    C, Z, recs, valid = [], [], [], 0
    for it, o in zip(items, outs):
        lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
        pt, ok = p_true_from_logprobs(lp)
        valid += int(ok)
        C.append(pt)
        Z.append(int(it["z"]))
        rec = {"qa_id": it["qa_id"], "p_true": pt, "z": int(it["z"]), "valid": ok}
        if "condition" in it:
            rec["condition"] = it["condition"]
        recs.append(rec)
    C = np.array(C)
    Z = np.array(Z)
    print(
        f"[P(True) seed{SEED} {tag}] n={len(C)} valid={valid}/{len(C)} acc={Z.mean():.3f} "
        f"AUROC={auroc(C, Z):.3f} ECE15={ece(C, Z):.3f} Brier={brier(C, Z):.3f} AURC={aurc(C, Z):.3f}",
        flush=True,
    )
    return recs


# --- Part 0: any extra split, scored through the same frozen prompt ---
# Answer-field name differs across prediction writers ("parsed_answer" for the
# natural-verifier runs, "graded_answer"/"pred" for the multiple-choice ones),
# so it is resolved per row rather than assumed.
ANSWER_FIELDS = ("parsed_answer", "graded_answer", "pred")


def answer_of(row: dict) -> str:
    for field in ANSWER_FIELDS:
        if row.get(field) is not None:
            return str(row[field])
    raise KeyError(f"no answer field among {ANSWER_FIELDS} in {sorted(row)}")


def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(EXP, path)


for tag, manifest_path, answers_path in args.extra_split:
    man = {r["qa_id"]: r for r in load(resolve(manifest_path))}
    rows = [r for r in load(resolve(answers_path)) if r["qa_id"] in man]
    items = [
        {
            "qa_id": r["qa_id"],
            "question": man[r["qa_id"]]["question_raw"],
            "answer": answer_of(r),
            "image_path": os.path.join(REPO, man[r["qa_id"]]["image_path"]),
            "z": r["z"],
        }
        for r in rows
    ]
    recs = run_batch(tag, items)
    with open(f"{OUT}/{tag}_predictions.jsonl", "w") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")

if args.only_extra:
    print("WROTE", OUT, flush=True)
    raise SystemExit(0)

# --- Part 1: SLAKE-test + VQA-RAD reliability ---
if not args.skip_reliability:
    SPLITS = [("slake_test", "manifests/slake_test.jsonl"), ("vqa_rad_600", "manifests/vqa_rad_600.jsonl")]
    for split, manifest in SPLITS:
        man = {r["qa_id"]: r for r in load(f"{EXP}/{manifest}")}
        fin = load(f"{EXP}/artifacts/natural_visual_verifier/final_seed{SEED}_fourgpu_v1/{split}/predictions.jsonl")
        rows = [r for r in fin if r["qa_id"] in man]
        items = [
            {
                "qa_id": r["qa_id"],
                "question": man[r["qa_id"]]["question_raw"],
                "answer": r["parsed_answer"],
                "image_path": os.path.join(REPO, man[r["qa_id"]]["image_path"]),
                "z": r["z"],
            }
            for r in rows
        ]
        recs = run_batch(split, items)
        with open(f"{OUT}/{split}_predictions.jsonl", "w") as f:
            for rec in recs:
                f.write(json.dumps(rec) + "\n")

# --- Part 2: CCG hard-negative, both conditions (seed-independent image pairing) ---
HN_ROOT = f"{EXP}/artifacts/natural_visual_verifier/qwen_hardneg_ccg_fourgpu_3seed_v1"
REAL_MANIFEST = {r["qa_id"]: r for r in load(f"{EXP}/manifests/slake_test.jsonl")}
HARDNEG_MANIFEST = {
    r["qa_id"]: r
    for r in load(f"{EXP}/medgemma_probe/grounding_pilot/qwen_seed43/slake_test_hardneg_hashcorrected.jsonl")
}

for condition in ("real", "hardneg"):
    scored = load(f"{HN_ROOT}/seed{SEED}_{condition}.jsonl")
    path_lookup = REAL_MANIFEST if condition == "real" else HARDNEG_MANIFEST
    items = [
        {
            "qa_id": r["qa_id"],
            "question": r["question"],
            "answer": r["parsed_answer"],
            "image_path": os.path.join(REPO, path_lookup[r["qa_id"]]["image_path"]),
            "z": r["z"],
            "condition": condition,
        }
        for r in scored
    ]
    recs = run_batch(f"ccg_{condition}", items)
    with open(f"{OUT}/ccg_{condition}_predictions.jsonl", "w") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")

print("WROTE", OUT, flush=True)
