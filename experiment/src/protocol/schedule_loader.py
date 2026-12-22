"""Frozen-schedule loader contract (PROTOCOL A/B #3).

The runtime loader must consume the frozen per-seed schedule byte-for-byte: locate the manifest
for the experiment seed from ``schedule_registry.json``, verify the registry / manifest / source
train / pair-manifest hashes before starting, consume rows in recorded order (shuffle=false, no
sampler reorder, no drop-last), accumulate a running consumption hash, and at the end compare it
to the schedule's expected hash — refusing to accept the run on any mismatch. A per-slot
``schedule_row_id`` is used internally so a QA that legitimately recurs (3 epochs) or a padding
slot is never collapsed by qa-id-based dedup/alignment.

Pure/torch-free: these helpers are what the verl loader wires into; unit-tested standalone.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..data.schema import ManifestRecord  # noqa: F401  (documents the source manifest type)
from ..data.schedule import RECORD_FIELDS, verify_schedule_order, ScheduleError


class ScheduleLoaderError(RuntimeError):
    """Fail-closed error for schedule-loading contract violations."""


def load_registry(registry_path: str | Path) -> dict:
    reg = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    if not reg.get("frozen"):
        raise ScheduleLoaderError("schedule registry is not frozen")
    return reg


def locate_schedule(registry: dict, experiment_seed: int, *, root: str | Path) -> Path:
    seeds = registry.get("seeds", {})
    key = str(experiment_seed)
    if key not in seeds:
        raise ScheduleLoaderError(f"experiment seed {experiment_seed} absent from schedule registry")
    return Path(root) / seeds[key]["path"]


def read_schedule(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def _canon(record: dict) -> str:
    return json.dumps({k: record[k] for k in RECORD_FIELDS}, sort_keys=True, ensure_ascii=True)


def sha256_records(records: list[dict]) -> str:
    return hashlib.sha256("\n".join(_canon(r) for r in records).encode("utf-8")).hexdigest()


def schedule_row_id(record: dict) -> str:
    """Unique per-slot id (never collapses recurring QAs or padding)."""
    return f"s{record['experiment_seed']}:e{record['epoch']}:g{record['global_step']}:p{record['batch_position']}"


def verify_schedule_integrity(registry: dict, experiment_seed: int, records: list[dict],
                              *, train_manifest_sha256: str, pair_edges_sha256: str) -> None:
    """Fail-closed preflight before consuming: seed present, manifest hash matches the registry,
    source train/pair hashes match, order is intact, and every row carries this seed."""
    key = str(experiment_seed)
    if key not in registry.get("seeds", {}):
        raise ScheduleLoaderError(f"experiment seed {experiment_seed} absent from schedule registry")
    reg_hash = registry["seeds"][key]["sha256"]
    got = sha256_records(records)
    if got != reg_hash:
        raise ScheduleLoaderError(f"seed {experiment_seed}: manifest sha {got[:12]} != registry {reg_hash[:12]}")
    if train_manifest_sha256 != registry.get("train_manifest_sha256"):
        raise ScheduleLoaderError("source train-manifest hash does not match the schedule registry")
    if pair_edges_sha256 != registry.get("pair_edges_sha256"):
        raise ScheduleLoaderError("source pair-manifest hash does not match the schedule registry")
    try:
        verify_schedule_order(records, batch_size=registry["batch_size"])
    except ScheduleError as exc:
        raise ScheduleLoaderError(f"schedule order integrity failed: {exc}")
    for i, r in enumerate(records):
        if r["experiment_seed"] != experiment_seed:
            raise ScheduleLoaderError(f"row {i}: experiment_seed {r['experiment_seed']} != run seed {experiment_seed}")


class RuntimeConsumptionHasher:
    """Accumulates the hash of rows as the loader actually yields them; ``finalize`` compares to
    the schedule's expected hash so any runtime reorder / skip / duplication is caught."""

    def __init__(self, expected_sha256: str):
        self._h = hashlib.sha256()
        self._n = 0
        self._expected = expected_sha256
        self._first = True

    def consume(self, record: dict) -> None:
        if not self._first:
            self._h.update(b"\n")
        self._h.update(_canon(record).encode("utf-8"))
        self._first = False
        self._n += 1

    def finalize(self, *, expected_rows: int | None = None) -> str:
        digest = self._h.hexdigest()
        if digest != self._expected:
            raise ScheduleLoaderError(
                f"runtime consumption hash {digest[:12]} != schedule expected {self._expected[:12]} "
                "(loader reordered/skipped/duplicated rows)")
        if expected_rows is not None and self._n != expected_rows:
            raise ScheduleLoaderError(f"consumed {self._n} rows != expected {expected_rows}")
        return digest


def effective_exposure(records: list[dict]) -> dict:
    real = [r for r in records if not r["is_padding"]]
    return {"real_exposure": len(real), "padding_exposure": len(records) - len(real),
            "unique_qa": len({r["qa_id"] for r in real})}
