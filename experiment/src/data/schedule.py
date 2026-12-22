"""Shared per-seed training batch manifest — PROTOCOL stage C/D (the keystone).

Materialises, for each experiment seed, ONE immutable ordered training schedule that every
method (RLVR / RLCR / PAIR / controls) reads verbatim. It is the single source of truth for
seed, exposure and PAIR partner co-location, so those cannot silently disagree at runtime.

Frozen construction (all determined by the seed; nothing depends on `data.seed` at runtime):
  * exposure = **strict exactly-once per epoch** (the preferred option): each train QA
    appears once per epoch (3 epochs -> exposure 3), and the batch remainder is filled with
    explicitly-marked PADDING slots (loss_weight 0). No unrecorded drop-last, no repeats.
  * pair-aware batching: per (seed, epoch) a **disjoint matching** is drawn from the frozen
    eligible edge set (greedy over a seed-shuffled edge order -> seed rotation); both
    endpoints of a selected edge carry the same ``pair_id`` and sit in the SAME batch.
  * packing: matched pair-units (size 2) are placed first and stay even-aligned, so a pair
    never straddles a batch boundary; single QAs then fill; the last batch of the epoch is
    padded to full width; finally the epoch's batch ORDER is seed-shuffled.
  * result: exactly ``epochs * ceil(N/B)`` global batches of exactly ``B`` slots each.

Only SLAKE **train** is read. Torch-free; unit-tested on synthetic fixtures + materialised for
seeds {17,29,43}. Downstream loaders MUST set shuffle=false and consume this order verbatim.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

PROTOCOL_VERSION = "protocol_v2"
DEFAULT_SEEDS = (17, 29, 43)
BATCH_SIZE = 128
EPOCHS = 3

RECORD_FIELDS = (
    "protocol_version", "experiment_seed", "epoch", "global_step", "batch_position",
    "qa_id", "image_id", "family_id", "pair_id", "pair_partner_qa_id",
    "is_padding", "is_repeat", "loss_weight", "source_manifest_hash",
)


class ScheduleError(RuntimeError):
    """Fail-closed error for malformed schedule inputs/outputs."""


def derive_epoch_seed(protocol_version: str, experiment_seed: int, epoch: int) -> int:
    """Deterministic per-(seed,epoch) RNG seed. Stable across ranks/PIDs/runs; never uses the
    Python built-in ``hash()``."""
    h = hashlib.sha256(f"{protocol_version}|schedule|{experiment_seed}|{epoch}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def pair_id_for(a: str, b: str) -> str:
    lo, hi = sorted((a, b))
    return "pair-" + hashlib.sha256(f"{lo}|{hi}".encode()).hexdigest()[:16]


def _pad_record(experiment_seed, epoch, global_step, pos, source_hash, protocol_version):
    return {
        "protocol_version": protocol_version, "experiment_seed": experiment_seed,
        "epoch": epoch, "global_step": global_step, "batch_position": pos,
        "qa_id": None, "image_id": None, "family_id": None,
        "pair_id": None, "pair_partner_qa_id": None,
        "is_padding": True, "is_repeat": False, "loss_weight": 0.0,
        "source_manifest_hash": source_hash,
    }


def materialize_seed_schedule(train_records: list[dict], edges: list[tuple[str, str]],
                              experiment_seed: int, *, protocol_version: str = PROTOCOL_VERSION,
                              batch_size: int = BATCH_SIZE, epochs: int = EPOCHS,
                              source_hash: str = "") -> list[dict]:
    """Materialise the ordered slot records for one seed (see module docstring)."""
    by_qa = {r["qa_id"]: r for r in train_records}
    if len(by_qa) != len(train_records):
        raise ScheduleError("duplicate qa_id in train manifest")
    qa_ids = [r["qa_id"] for r in train_records]
    n = len(qa_ids)
    if n == 0:
        raise ScheduleError("empty train manifest")
    steps_per_epoch = math.ceil(n / batch_size)
    slots_per_epoch = steps_per_epoch * batch_size

    out: list[dict] = []
    global_step = 0
    for epoch in range(1, epochs + 1):
        rng = np.random.default_rng(derive_epoch_seed(protocol_version, experiment_seed, epoch))

        # 1. seed-rotated disjoint matching over the frozen eligible edges
        used: set = set()
        pairs: list[tuple[str, str]] = []
        for ei in rng.permutation(len(edges)) if edges else []:
            a, b = edges[int(ei)]
            if a in by_qa and b in by_qa and a not in used and b not in used:
                used.add(a); used.add(b); pairs.append((a, b))
        singles = [q for q in qa_ids if q not in used]

        # 2. seed shuffle within each unit group
        pairs = [pairs[k] for k in rng.permutation(len(pairs))] if pairs else []
        singles = [singles[k] for k in rng.permutation(len(singles))] if singles else []

        # 3. build the real-slot sequence: pair-units (even-aligned) then singles
        pair_of: dict[str, tuple[str, str]] = {}
        seq: list[str] = []
        for a, b in pairs:
            pid = pair_id_for(a, b)
            pair_of[a] = (pid, b)
            pair_of[b] = (pid, a)
            seq.append(a); seq.append(b)
        seq.extend(singles)
        if len(seq) != n:
            raise ScheduleError(f"epoch {epoch}: packed {len(seq)} != N {n} (exactly-once broken)")

        # 4. pad the remainder, chunk into fixed-width batches, seed-shuffle batch order
        slots = seq + [None] * (slots_per_epoch - n)
        batches = [slots[b * batch_size:(b + 1) * batch_size] for b in range(steps_per_epoch)]
        for bi in rng.permutation(steps_per_epoch):
            global_step += 1
            for pos, qa in enumerate(batches[int(bi)]):
                if qa is None:
                    out.append(_pad_record(experiment_seed, epoch, global_step, pos,
                                           source_hash, protocol_version))
                    continue
                r = by_qa[qa]
                pid, partner = pair_of.get(qa, (None, None))
                out.append({
                    "protocol_version": protocol_version, "experiment_seed": experiment_seed,
                    "epoch": epoch, "global_step": global_step, "batch_position": pos,
                    "qa_id": qa, "image_id": r["image_id"], "family_id": r.get("family"),
                    "pair_id": pid, "pair_partner_qa_id": partner,
                    "is_padding": False, "is_repeat": False, "loss_weight": 1.0,
                    "source_manifest_hash": source_hash,
                })
    return out


def verify_schedule_order(records: list[dict], batch_size: int = BATCH_SIZE) -> None:
    """Fail-closed integrity check that the runtime order was NOT reshuffled: global_step is
    non-decreasing, batch_position cycles 0..B-1 within each step, and each step is full."""
    prev_step = 0
    pos_seen: list[int] = []
    for i, r in enumerate(records):
        gs, pos = r["global_step"], r["batch_position"]
        if gs < prev_step:
            raise ScheduleError(f"row {i}: global_step {gs} < previous {prev_step} (reshuffled)")
        if gs == prev_step + 1:
            if pos_seen and pos_seen != list(range(batch_size)):
                raise ScheduleError(f"step {prev_step}: batch_positions {pos_seen[:5]}... not 0..{batch_size-1}")
            pos_seen = []
            prev_step = gs
        elif gs != prev_step:
            raise ScheduleError(f"row {i}: global_step jumped {prev_step}->{gs}")
        pos_seen.append(pos)


def sha256_records(records: list[dict]) -> str:
    payload = "\n".join(json.dumps({k: r[k] for k in RECORD_FIELDS}, sort_keys=True,
                                    ensure_ascii=True) for r in records)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def audit_schedule(records: list[dict], train_records: list[dict], *, batch_size: int = BATCH_SIZE,
                   epochs: int = EPOCHS) -> dict:
    """Per-seed audit (PROTOCOL C/D required fields)."""
    train_by_qa = {r["qa_id"]: r for r in train_records}
    n_train = len(train_by_qa)
    steps_per_epoch = math.ceil(n_train / batch_size)

    real = [r for r in records if not r["is_padding"]]
    pad = [r for r in records if r["is_padding"]]
    exposure = Counter(r["qa_id"] for r in real)
    dup_within_epoch = sum(1 for _, c in Counter((r["epoch"], r["qa_id"]) for r in real).items() if c > 1)
    steps = sorted({r["global_step"] for r in records})
    batch_sizes = Counter(Counter(r["global_step"] for r in records).values())

    # pair endpoints same-batch
    step_of = {}
    for r in real:
        step_of.setdefault(r["qa_id"], set()).add(r["global_step"])
    paired = [r for r in real if r["pair_id"]]
    same_batch = 0
    for r in paired:
        partner = r["pair_partner_qa_id"]
        if partner in step_of and r["global_step"] in step_of[partner]:
            same_batch += 1

    # pairable coverage from the schedule's selected pairs
    fam = {q: train_by_qa[q].get("family") for q in exposure}
    atype = {q: train_by_qa[q].get("answer_type") for q in exposure}
    pairable_qa = {r["qa_id"] for r in paired}
    return {
        "expected_steps": epochs * steps_per_epoch,
        "observed_steps": len(steps),
        "n_records": len(records),
        "unique_qa": len(exposure),
        "unique_image": len({r["image_id"] for r in real}),
        "padding_slots": len(pad),
        "repeat_slots": sum(1 for r in records if r["is_repeat"]),
        "missing_qa": sorted(set(train_by_qa) - set(exposure))[:10],
        "n_missing_qa": len(set(train_by_qa) - set(exposure)),
        "extra_qa": sorted(set(exposure) - set(train_by_qa))[:10],
        "n_extra_qa": len(set(exposure) - set(train_by_qa)),
        "duplicate_within_epoch": dup_within_epoch,
        "exposure_histogram": dict(sorted(Counter(exposure.values()).items())),
        "pair_endpoints_same_batch": same_batch,
        "pair_endpoint_records": len(paired),
        "pair_same_batch_rate": (same_batch / len(paired)) if paired else None,
        "pairable_families": sorted({fam[q] for q in pairable_qa if fam[q]}),
        "pairable_open_qa": sum(1 for q in pairable_qa if atype.get(q) == "open"),
        "pairable_closed_qa": sum(1 for q in pairable_qa if atype.get(q) == "closed"),
        "batch_size_histogram": dict(sorted(batch_sizes.items())),
        "manifest_sha256": sha256_records(records),
    }


def write_jsonl(records: list[dict], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps({k: r[k] for k in RECORD_FIELDS}, ensure_ascii=True) + "\n")
    tmp.replace(p)
