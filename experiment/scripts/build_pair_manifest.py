"""Freeze the Tier-1 pair manifest with REAL rendered prompt token ids (spec II-AIC).

Upgrades the question_norm proxy to token-verified Tier-1: two train QAs form a
Tier-1 edge only if their rendered prompt text tokens are identical (the only
observable difference being the image). Uses the Qwen3-VL tokenizer (pair-vlm env).
Reads ONLY the train manifest. Writes pair_manifests/slake_train_pairs.jsonl +
.meta.json (counts, hash, tier1_basis).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.schema import read_manifest              # noqa: E402
from src.data.pair_manifest import build_pair_manifest  # noqa: E402
from src.data.hashing import sha256_obj                 # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-manifest", default="manifests/slake_train.jsonl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="configs/prompts/shared_prompt.jinja")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", default="pair_manifests/slake_train_pairs")
    a = ap.parse_args()

    from transformers import AutoProcessor
    tok = AutoProcessor.from_pretrained(a.model).tokenizer
    instruction = Path(a.prompt).read_text(encoding="utf-8").strip()

    def render_tokens(rec: dict) -> tuple:
        text = f"{instruction}\n\nQuestion: {rec['question_raw']}"
        return tuple(tok(text, add_special_tokens=False)["input_ids"])

    recs = [r.to_json_dict() for r in read_manifest(a.train_manifest)]
    man = build_pair_manifest(recs, seed=a.seed, render_tokens_fn=render_tokens)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(f"{a.out}.jsonl", "w") as fh:
        for e in man.edges:
            fh.write(json.dumps({"i": e.i, "j": e.j, "qa_i": recs[e.i]["qa_id"],
                                 "qa_j": recs[e.j]["qa_id"], "tier": e.tier,
                                 "dist": e.dist}) + "\n")
    meta = {"seed": a.seed, "n_records": man.n_records, "tier1_basis": man.tier1_basis,
            "counts": man.counts, "manifest_hash": man.manifest_hash,
            "edges_sha256": sha256_obj([(e.i, e.j, e.tier, e.dist) for e in man.edges])}
    Path(f"{a.out}.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({"tier1_basis": man.tier1_basis, "n_edges": man.counts["n_edges"],
                      "counts": man.counts, "hash": man.manifest_hash[:16]}, indent=2))


if __name__ == "__main__":
    main()
