"""Reconstruct frozen SLAKE-test pairs or draw fresh same-modality controls."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from experiment.src.data.correct_v2 import canonicalize


def candidates(rows):
    rows = sorted(rows, key=lambda x: x["qa_id"])
    if len({r["qa_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate QA identifiers")
    groups = {}
    for r in rows:
        if not r["modality"]:
            raise ValueError("SLAKE modality is required")
        key = r["question_norm"], r["answer_type"], r["modality"]
        groups.setdefault(key, []).append(r)
    gold = {r["qa_id"]: canonicalize(r["gold_raw"], r["answer_type"]) for r in rows}
    for r in rows:
        key = r["question_norm"], r["answer_type"], r["modality"]
        pool = [d for d in groups[key] if d["image_id"] != r["image_id"]
                and gold[d["qa_id"]] != gold[r["qa_id"]]]
        if pool:
            yield r, pool


def signature(pools):
    ids = [[r["qa_id"], *[d["qa_id"] for d in pool]] for r, pool in pools]
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def pairs(rows, redraw_seed=None):
    pools = list(candidates(rows))
    if redraw_seed is None:
        frozen = json.loads(Path(__file__).with_name("slake_draw.json").read_text())
        if signature(pools) != frozen["pool_sha256"] or len(pools) != len(frozen["indices"]):
            raise ValueError("Candidate pools differ from the frozen SLAKE-test split")
        indices = frozen["indices"]
    else:
        rng = random.Random(redraw_seed)
        indices = [rng.randrange(len(pool)) for _, pool in pools]
    for (src, pool), idx in zip(pools, indices):
        donor = pool[idx]
        # Copy the donor's image, hash AND gold. Keep the source question verbatim.
        hard = dict(donor, question_raw=src["question_raw"], question_norm=src["question_norm"])
        for r, tag in ((src, "real"), (hard, "hard")):
            yield dict(r, qa_id=src["qa_id"] + "::" + tag, pair_qa_id=src["qa_id"],
                       source_image_id=src["image_id"], donor_image_id=donor["image_id"],
                       condition="real" if tag == "real" else "hard_negative")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--redraw-seed", type=int, help="Generate a new diagnostic pairing")
    args = p.parse_args()
    records = [json.loads(s) for s in args.manifest.read_text().splitlines() if s.strip()]
    result = list(pairs(records, args.redraw_seed))
    with args.output.open("x", encoding="utf-8") as f:
        for row in result:
            print(json.dumps(row, ensure_ascii=False), file=f)
    print(f"{len(result)//2} pairs")
