"""Materialise the frozen shared per-seed batch manifests (PROTOCOL_v2 C/D).

Reads ONLY SLAKE train + the frozen pair manifest; writes manifests/schedules/
  schedule_seed{17,29,43}.jsonl, schedule_registry.json, schedule_audit.json.
Asserts the hard conditions before writing the registry; fail-closed otherwise.

    OMP_NUM_THREADS=1 python -m scripts.build_schedule   # (run from experiment/)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.hashing import sha256_file, sha256_obj                       # noqa: E402
from src.data.schedule import (                                            # noqa: E402
    PROTOCOL_VERSION, DEFAULT_SEEDS, BATCH_SIZE, EPOCHS,
    materialize_seed_schedule, audit_schedule, verify_schedule_order, write_jsonl,
)

EXP = Path(__file__).resolve().parents[1]
TRAIN = EXP / "manifests" / "slake_train.jsonl"
PAIRS = EXP / "pair_manifests" / "slake_train_pairs.jsonl"
PAIRS_META = EXP / "pair_manifests" / "slake_train_pairs.meta.json"
OUT = EXP / "manifests" / "schedules"


def main() -> int:
    train_records = [json.loads(l) for l in open(TRAIN, encoding="utf-8") if l.strip()]
    edges = [(json.loads(l)["qa_i"], json.loads(l)["qa_j"])
             for l in open(PAIRS, encoding="utf-8") if l.strip()]
    meta = json.loads(PAIRS_META.read_text(encoding="utf-8"))
    source_hash = sha256_obj({"train_manifest": sha256_file(TRAIN),
                              "pair_edges": meta.get("edges_sha256")})
    n_train = len(train_records)
    expected_steps = EPOCHS * ((n_train + BATCH_SIZE - 1) // BATCH_SIZE)

    OUT.mkdir(parents=True, exist_ok=True)
    audits, reg_seeds, hashes = {}, {}, {}
    for s in DEFAULT_SEEDS:
        rec = materialize_seed_schedule(train_records, edges, s, protocol_version=PROTOCOL_VERSION,
                                        batch_size=BATCH_SIZE, epochs=EPOCHS, source_hash=source_hash)
        verify_schedule_order(rec, batch_size=BATCH_SIZE)
        a = audit_schedule(rec, train_records, batch_size=BATCH_SIZE, epochs=EPOCHS)
        # hard conditions (fail closed before writing)
        assert a["observed_steps"] == expected_steps, f"seed {s}: steps {a['observed_steps']}!={expected_steps}"
        assert a["batch_size_histogram"] == {BATCH_SIZE: expected_steps}, f"seed {s}: batch sizes {a['batch_size_histogram']}"
        assert a["exposure_histogram"] == {EPOCHS: n_train}, f"seed {s}: exposure {a['exposure_histogram']}"
        assert a["n_missing_qa"] == 0 and a["n_extra_qa"] == 0, f"seed {s}: missing/extra QA"
        assert a["duplicate_within_epoch"] == 0 and a["repeat_slots"] == 0, f"seed {s}: dup/repeat"
        assert a["pair_same_batch_rate"] == 1.0, f"seed {s}: pair same-batch {a['pair_same_batch_rate']}"
        path = OUT / f"schedule_seed{s}.jsonl"
        write_jsonl(rec, path)
        audits[str(s)] = a
        hashes[str(s)] = a["manifest_sha256"]
        reg_seeds[str(s)] = {"path": str(path.relative_to(EXP)), "sha256": a["manifest_sha256"],
                             "n_records": a["n_records"]}
        print(f"seed {s}: steps={a['observed_steps']} exposure={a['exposure_histogram']} "
              f"padding={a['padding_slots']} pairs={a['pair_endpoint_records']//2} "
              f"same_batch={a['pair_same_batch_rate']} sha={a['manifest_sha256'][:12]}")

    # hard condition 7: distinct schedules per seed, identical exposure rule
    assert len(set(hashes.values())) == len(DEFAULT_SEEDS), f"seed schedule hashes not all distinct: {hashes}"

    registry = {
        "protocol_version": PROTOCOL_VERSION, "frozen": True,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "n_train": n_train,
        "expected_steps": expected_steps, "exposure_rule": "exactly-once-per-epoch + tail padding",
        "source_manifest_hash": source_hash,
        "train_manifest_sha256": sha256_file(TRAIN), "pair_edges_sha256": meta.get("edges_sha256"),
        "seeds": reg_seeds,
        "loader_contract": "shuffle=false; consume order verbatim; padding (loss_weight 0) excluded from loss/logging",
    }
    (OUT / "schedule_registry.json").write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n")
    (OUT / "schedule_audit.json").write_text(json.dumps(audits, indent=2, sort_keys=True) + "\n")
    print(f"OK: wrote {OUT}/schedule_seed*.jsonl + schedule_registry.json + schedule_audit.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
