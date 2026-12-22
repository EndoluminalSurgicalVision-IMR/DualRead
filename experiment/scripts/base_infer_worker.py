"""Per-GPU Base inference worker (shard of a manifest). CPU-throttled.

Set CUDA_VISIBLE_DEVICES to the single target GPU before launching; each worker
loads the 2B model on that GPU and processes records [shard::num_shards].
Writes JSONL: {qa_id, image_id, answer_type, family, gold, completions:[...]}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.schema import read_manifest          # noqa: E402
from src.evaluation.hf_engine import HFQwen3VLEngine  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["greedy", "sampled"], default="greedy")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=17, help="base sampling seed (recorded)")
    a = ap.parse_args()

    recs = read_manifest(a.manifest)[a.shard::a.num_shards]
    if a.limit:
        recs = recs[:a.limit]
    greedy = a.mode == "greedy"
    eng = HFQwen3VLEngine(a.model, a.repo_root)

    def prompt_seed(qa_id: str) -> int:
        h = hashlib.sha256(f"{a.seed}|{qa_id}".encode()).digest()
        return int.from_bytes(h[:4], "big")   # deterministic per (base_seed, qa_id)

    n = 1 if greedy else a.n
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for k, r in enumerate(recs):
            comps = eng.generate_one(r.to_json_dict(), n=n, greedy=greedy,
                                     max_new_tokens=a.max_new_tokens,
                                     seed=None if greedy else prompt_seed(r.qa_id))
            fh.write(json.dumps({"qa_id": r.qa_id, "image_id": r.image_id,
                                 "answer_type": r.answer_type, "family": r.family,
                                 "gold": r.gold_raw, "completions": comps,
                                 "shard": a.shard, "base_seed": a.seed,
                                 "n_requested": n}, ensure_ascii=True) + "\n")
            if (k + 1) % 50 == 0:
                print(f"[shard {a.shard}] {k+1}/{len(recs)}", flush=True)
    print(f"[shard {a.shard}] DONE {len(recs)} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
