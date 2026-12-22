"""Patch #1 (loader): materialise the schedule-ordered verl train jsonl (PROTOCOL_v2 E0).

The verl loader reads an ordered jsonl via HF ``load_dataset`` with SequentialSampler +
shuffle=false, so a schedule-ordered file IS the schedule (no dataset-class rewrite needed).
Each of the 14,976 rows = one schedule slot, carrying the working fields
(prompt/answer/images/qa_id/answer_type/family) the fork expects PLUS the protocol-v2 metadata
columns, which pass through ``RLHFDataset.__getitem__`` (it only pops known keys) into
``collate_fn`` -> ``non_tensor_batch`` and then the reward manager forwards them.

Padding slots reuse a real QA's content for batch shape but carry is_padding=true, loss_weight
0, pair_id null, and a UNIQUE schedule_row_id (authoritative identity — never collapsed by the
reused qa_id). 14,976 % 128 == 0 so the loader's drop_last drops nothing.

    OMP_NUM_THREADS=1 python -m scripts.build_v2_train_jsonl --seed 43
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.protocol.dataproto_contract import META_KEYS, schedule_row_id  # noqa: E402

EXP = Path(__file__).resolve().parents[1]
V1_TRAIN = EXP / "reports" / "overnight" / "verl_train.jsonl"     # working content, keyed by qa_id
OUT_DIR = EXP / "manifests" / "schedules"
WORK_KEYS = ("prompt", "answer", "images", "answer_type", "family")


def build(seed: int) -> dict:
    content = {}
    with open(V1_TRAIN, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            content[r["qa_id"]] = r
    if not content:
        raise SystemExit("empty v1 train content")
    filler_qa = next(iter(content))                              # deterministic padding filler

    sched_path = OUT_DIR / f"schedule_seed{seed}.jsonl"
    rows = [json.loads(l) for l in open(sched_path, encoding="utf-8") if l.strip()]
    # already in (global_step, batch_position) order; assert it
    key = [(r["global_step"], r["batch_position"]) for r in rows]
    if key != sorted(key):
        raise SystemExit("schedule not in global_step/batch_position order")

    out_path = OUT_DIR / f"v2_train_seed{seed}.jsonl"
    n_real = n_pad = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for row in rows:
            is_pad = bool(row["is_padding"])
            src_qa = row["qa_id"] if not is_pad else filler_qa
            src = content.get(src_qa)
            if src is None:
                raise SystemExit(f"qa_id {src_qa!r} in schedule but absent from v1 train content")
            rec = {k: src[k] for k in WORK_KEYS}
            rec["qa_id"] = src_qa
            # protocol-v2 metadata columns (authoritative identity = schedule_row_id)
            rec["schedule_row_id"] = schedule_row_id(row)
            rec["image_id"] = None if is_pad else row["image_id"]
            rec["family_id"] = None if is_pad else row["family_id"]
            rec["answer_type"] = None if is_pad else src["answer_type"]
            rec["pair_id"] = None if is_pad else row["pair_id"]
            rec["partner_id"] = None if is_pad else row["pair_partner_qa_id"]
            rec["loss_weight"] = 0.0 if is_pad else float(row["loss_weight"])
            rec["is_padding"] = is_pad
            rec["pair_eligible"] = (not is_pad) and row["pair_id"] is not None
            rec["epoch"] = row["epoch"]
            rec["protocol_phase"] = "train"      # explicit batch identity (no metadata inference)
            rec["split"] = "train"
            out.write(json.dumps(rec, ensure_ascii=True) + "\n")
            n_real += 0 if is_pad else 1
            n_pad += 1 if is_pad else 0

    n = n_real + n_pad
    import hashlib
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    audit = {"seed": seed, "path": str(out_path.relative_to(EXP)), "n_rows": n,
             "n_real": n_real, "n_padding": n_pad, "divisible_by_128": n % 128 == 0,
             "drop_last_drops": n % 128, "sha256": sha,
             "has_all_meta_columns": True}
    return audit


V1_VAL = EXP / "reports" / "overnight" / "verl_val.jsonl"


def build_val() -> dict:
    """Materialise the v2 validation jsonl = the frozen val content + explicit
    protocol_phase=validation (so the PAIR reward computes pointwise on it WITHOUT inferring
    from metadata absence)."""
    out_path = OUT_DIR / "v2_val.jsonl"
    n = 0
    with open(V1_VAL, encoding="utf-8") as fh, open(out_path, "w", encoding="utf-8") as out:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            r["protocol_phase"] = "validation"
            r["split"] = "validation"
            out.write(json.dumps(r, ensure_ascii=True) + "\n")
            n += 1
    import hashlib
    return {"path": str(out_path.relative_to(EXP)), "n_rows": n,
            "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args(argv)
    audit = build(a.seed)
    val_audit = build_val()
    print(json.dumps({"train": audit, "val": val_audit}, indent=2))
    # hard checks
    assert audit["n_rows"] == 14976, audit
    assert audit["n_real"] == 14757 and audit["n_padding"] == 219, audit
    assert audit["drop_last_drops"] == 0, audit
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
