"""Fail-closed E3 parity evidence for RLCR versus PAIR(lambda=0).

The training driver calls the four ``capture_*`` helpers in order.  Every call
atomically merges one section into ``e3_evidence_step_<step>.json``.  Rows are
identified *only* by the explicit ``(schedule_row_id, rollout_idx)`` pair and
are stored in that stable order.  In particular, rollout indices are never
inferred from encounter order: doing so could make a reordered or duplicated
batch look like valid parity evidence.

This module deliberately has no hard torch/numpy dependency.  Tensor-like
objects are converted by duck-typing ``detach/cpu/tolist`` so its tests and the
offline comparator remain pure CPU utilities.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any


SCHEMA = "e3_parity_evidence_v1"
REPORT_SCHEMA = "e3_parity_report_v1"
PG_LOSS_ABS_TOL = 1e-6
GRAD_NORM_ABS_TOL = 5e-4
GRAD_NORM_REL_TOL = 5e-4

_ROW_SECTIONS = ("completion", "reward", "advantage")
_PG_KEYS = ("actor/pg_loss", "pg_loss")
_GRAD_KEYS = ("actor/grad_norm", "grad_norm")


class EvidenceError(RuntimeError):
    """Evidence is missing, ambiguous, duplicated, or internally inconsistent."""


def evidence_path(out_dir: str | Path, step: int) -> Path:
    """Canonical evidence path for a step."""
    step = _valid_step(step)
    return Path(out_dir) / f"e3_evidence_step_{step:06d}.json"


def _valid_step(step: Any) -> int:
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise EvidenceError(f"step must be a non-negative integer, got {step!r}")
    return step


def _jsonable(value: Any, where: str = "value") -> Any:
    """Convert tensor/numpy-like values to strict, deterministic JSON values."""
    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach()
    if hasattr(value, "cpu") and callable(value.cpu):
        value = value.cpu()
    if hasattr(value, "tolist") and callable(value.tolist):
        value = value.tolist()
    elif hasattr(value, "item") and callable(value.item):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EvidenceError(f"{where} contains non-finite float {value!r}")
        return value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key in sorted(value, key=lambda x: str(x)):
            if not isinstance(key, str):
                raise EvidenceError(f"{where} has non-string mapping key {key!r}")
            out[key] = _jsonable(value[key], f"{where}.{key}")
        return out
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_jsonable(item, f"{where}[{idx}]") for idx, item in enumerate(value)]
    raise EvidenceError(f"{where} has unsupported type {type(value).__name__}")


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        _jsonable(value), sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    ).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Durably write canonical JSON and replace the destination atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        _jsonable(payload), sort_keys=True, indent=2, ensure_ascii=True,
        allow_nan=False,
    ) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
        # Best effort directory fsync: some filesystems do not permit it.
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return path


def _load_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EvidenceError(f"evidence file does not exist: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"cannot read evidence file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise EvidenceError(f"evidence root must be an object: {path}")
    return value


def _batch_parts(batch: Any) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Return tensor and non-tensor mappings from DataProto or a plain test fixture."""
    if hasattr(batch, "batch"):
        tensor = batch.batch
        non_tensor = getattr(batch, "non_tensor_batch", None)
    elif isinstance(batch, Mapping) and "batch" in batch:
        tensor = batch["batch"]
        non_tensor = batch.get("non_tensor_batch")
    elif isinstance(batch, Mapping):
        tensor = batch
        non_tensor = batch.get("non_tensor_batch")
    else:
        raise EvidenceError(f"batch must be DataProto-like or a mapping, got {type(batch).__name__}")
    if not isinstance(tensor, Mapping):
        raise EvidenceError("batch.batch must be a mapping")
    if not isinstance(non_tensor, Mapping):
        raise EvidenceError("batch.non_tensor_batch must be a mapping")
    return tensor, non_tensor


def _as_vector(value: Any, where: str) -> list[Any]:
    value = _jsonable(value, where)
    if not isinstance(value, list):
        raise EvidenceError(f"{where} must be a vector")
    return value


def _row_identities(batch: Any) -> tuple[list[tuple[str, int]], Mapping[str, Any], Mapping[str, Any]]:
    tensor, non_tensor = _batch_parts(batch)
    missing = [key for key in ("schedule_row_id", "rollout_idx") if key not in non_tensor]
    if missing:
        raise EvidenceError(f"missing explicit row identity metadata: {missing}")
    schedule_ids = _as_vector(non_tensor["schedule_row_id"], "schedule_row_id")
    rollout_indices = _as_vector(non_tensor["rollout_idx"], "rollout_idx")
    if len(schedule_ids) != len(rollout_indices):
        raise EvidenceError(
            f"identity length mismatch: schedule_row_id={len(schedule_ids)} "
            f"rollout_idx={len(rollout_indices)}"
        )
    if not schedule_ids:
        raise EvidenceError("evidence batch cannot be empty")
    identities: list[tuple[str, int]] = []
    for idx, (schedule_id, rollout_idx) in enumerate(zip(schedule_ids, rollout_indices)):
        if not isinstance(schedule_id, str) or not schedule_id:
            raise EvidenceError(f"schedule_row_id[{idx}] must be a non-empty string")
        if isinstance(rollout_idx, bool) or not isinstance(rollout_idx, int) or rollout_idx < 0:
            raise EvidenceError(f"rollout_idx[{idx}] must be a non-negative integer")
        identities.append((schedule_id, rollout_idx))
    seen: set[tuple[str, int]] = set()
    duplicates: set[tuple[str, int]] = set()
    for identity in identities:
        if identity in seen:
            duplicates.add(identity)
        seen.add(identity)
    duplicates = sorted(duplicates)
    if duplicates:
        raise EvidenceError(f"duplicate row identities: {duplicates[:8]}")
    return identities, tensor, non_tensor


def _new_evidence(step: int, run_identity: Mapping[str, Any] | None) -> dict[str, Any]:
    identity = {} if run_identity is None else _jsonable(run_identity, "run_identity")
    if not isinstance(identity, dict):
        raise EvidenceError("run_identity must be a mapping")
    return {
        "schema": SCHEMA,
        "step": _valid_step(step),
        "run_identity": identity,
        "rows": [],
        "actor": None,
        "section_hashes": {},
        "complete": False,
    }


def _load_or_new(path: Path, step: int, run_identity: Mapping[str, Any] | None) -> dict[str, Any]:
    expected_identity = {} if run_identity is None else _jsonable(run_identity, "run_identity")
    if path.exists():
        evidence = _load_json(path)
        validate_evidence(evidence, require_complete=False)
        if evidence["step"] != step:
            raise EvidenceError(f"existing evidence step {evidence['step']} != requested {step}")
        # Omitted identity means "keep the already-bound identity", not "erase it".
        if run_identity is not None and evidence["run_identity"] != expected_identity:
            raise EvidenceError("run_identity changed while capturing one step")
        return evidence
    return _new_evidence(step, run_identity)


def _rows_by_identity(evidence: Mapping[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    return {
        (row["schedule_row_id"], row["rollout_idx"]): dict(row)
        for row in evidence.get("rows", [])
    }


def _merge_section(
    evidence: dict[str, Any], identities: list[tuple[str, int]], section: str,
    values: list[Mapping[str, Any]],
) -> None:
    if section not in _ROW_SECTIONS:
        raise EvidenceError(f"unknown row section {section!r}")
    if len(identities) != len(values):
        raise EvidenceError(f"{section} count {len(values)} != identity count {len(identities)}")
    old = _rows_by_identity(evidence)
    incoming = set(identities)
    if old and set(old) != incoming:
        missing = sorted(set(old) - incoming)[:8]
        extra = sorted(incoming - set(old))[:8]
        raise EvidenceError(f"{section} identity set differs; missing={missing}, extra={extra}")
    if not old:
        old = {
            identity: {"schedule_row_id": identity[0], "rollout_idx": identity[1]}
            for identity in identities
        }
    for identity, value in zip(identities, values):
        normalized = _jsonable(value, f"{section}[{identity!r}]")
        if section in old[identity] and old[identity][section] != normalized:
            raise EvidenceError(f"attempted to overwrite {section} for {identity} with different data")
        old[identity][section] = normalized
    evidence["rows"] = [old[key] for key in sorted(old)]
    _refresh(evidence)


def _refresh(evidence: dict[str, Any]) -> None:
    rows = evidence.get("rows", [])
    hashes: dict[str, str] = {}
    for section in _ROW_SECTIONS:
        selected = [
            {
                "schedule_row_id": row["schedule_row_id"],
                "rollout_idx": row["rollout_idx"],
                section: row[section],
            }
            for row in rows if section in row
        ]
        if selected:
            hashes[section] = _sha256(selected)
    if evidence.get("actor") is not None:
        hashes["actor"] = _sha256(evidence["actor"])
    evidence["section_hashes"] = hashes
    evidence["complete"] = bool(rows) and all(
        all(section in row for section in _ROW_SECTIONS) for row in rows
    ) and evidence.get("actor") is not None


def _commit(path: Path, evidence: dict[str, Any]) -> Path:
    """Never publish even a partial artifact unless all present sections validate."""
    validate_evidence(evidence, require_complete=False)
    return _atomic_write_json(path, evidence)


def _masked_rows(values: Any, masks: Any, value_name: str) -> list[list[Any]]:
    value_rows = _as_vector(values, value_name)
    mask_rows = _as_vector(masks, "response_mask")
    if len(value_rows) != len(mask_rows):
        raise EvidenceError(
            f"{value_name}/response_mask row mismatch: {len(value_rows)} != {len(mask_rows)}"
        )
    result: list[list[Any]] = []
    for row_idx, (value_row, mask_row) in enumerate(zip(value_rows, mask_rows)):
        if not isinstance(value_row, list) or not isinstance(mask_row, list):
            raise EvidenceError(f"{value_name}[{row_idx}] and response_mask[{row_idx}] must be vectors")
        if len(value_row) != len(mask_row):
            raise EvidenceError(
                f"{value_name}[{row_idx}]/mask length mismatch: {len(value_row)} != {len(mask_row)}"
            )
        selected = []
        for token_idx, (value, mask) in enumerate(zip(value_row, mask_row)):
            if mask not in (0, 1, False, True):
                raise EvidenceError(f"response_mask[{row_idx}][{token_idx}] is not binary")
            if bool(mask):
                selected.append(value)
        if not selected:
            raise EvidenceError(f"{value_name}[{row_idx}] has no valid response tokens")
        result.append(selected)
    return result


def capture_completion(
    batch: Any, out_dir: str | Path, step: int, *,
    run_identity: Mapping[str, Any] | None = None,
) -> Path:
    """Capture unpadded completion token IDs and their per-row hashes."""
    identities, tensor, _ = _row_identities(batch)
    for key in ("responses", "response_mask"):
        if key not in tensor:
            raise EvidenceError(f"completion capture missing batch[{key!r}]")
    token_rows = _masked_rows(tensor["responses"], tensor["response_mask"], "responses")
    if len(token_rows) != len(identities):
        raise EvidenceError("completion row count does not match identity count")
    values: list[dict[str, Any]] = []
    for row_idx, tokens in enumerate(token_rows):
        if any(isinstance(token, bool) or not isinstance(token, int) for token in tokens):
            raise EvidenceError(f"responses[{row_idx}] contains a non-integer token ID")
        values.append({"tokens": tokens, "sha256": _sha256(tokens)})
    path = evidence_path(out_dir, step)
    evidence = _load_or_new(path, step, run_identity)
    _merge_section(evidence, identities, "completion", values)
    return _commit(path, evidence)


def capture_reward(
    batch: Any, raw_reward_metrics: Mapping[str, Any], out_dir: str | Path, step: int, *,
    run_identity: Mapping[str, Any] | None = None,
) -> Path:
    """Capture every raw reward component for every rollout row."""
    identities, _, _ = _row_identities(batch)
    if not isinstance(raw_reward_metrics, Mapping) or not raw_reward_metrics:
        raise EvidenceError("raw_reward_metrics must be a non-empty mapping")
    columns: dict[str, list[Any]] = {}
    for name in sorted(raw_reward_metrics):
        if not isinstance(name, str) or not name:
            raise EvidenceError(f"invalid reward component name {name!r}")
        column = _as_vector(raw_reward_metrics[name], f"raw_reward_metrics.{name}")
        if len(column) != len(identities):
            raise EvidenceError(
                f"reward component {name!r} has {len(column)} rows; expected {len(identities)}"
            )
        for idx, value in enumerate(column):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EvidenceError(f"reward component {name}[{idx}] must be a numeric scalar")
        columns[name] = column
    values = [{name: columns[name][idx] for name in sorted(columns)} for idx in range(len(identities))]
    path = evidence_path(out_dir, step)
    evidence = _load_or_new(path, step, run_identity)
    _merge_section(evidence, identities, "reward", values)
    return _commit(path, evidence)


def capture_advantage(
    batch: Any, out_dir: str | Path, step: int, *,
    run_identity: Mapping[str, Any] | None = None,
) -> Path:
    """Capture each valid response token's advantage plus the constant row value when defined."""
    identities, tensor, _ = _row_identities(batch)
    for key in ("advantages", "response_mask"):
        if key not in tensor:
            raise EvidenceError(f"advantage capture missing batch[{key!r}]")
    advantage_rows = _masked_rows(tensor["advantages"], tensor["response_mask"], "advantages")
    if len(advantage_rows) != len(identities):
        raise EvidenceError("advantage row count does not match identity count")
    values = []
    for row_idx, tokens in enumerate(advantage_rows):
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in tokens):
            raise EvidenceError(f"advantages[{row_idx}] contains a non-numeric value")
        row_value = tokens[0] if all(value == tokens[0] for value in tokens) else None
        values.append({"tokens": tokens, "row_value": row_value, "sha256": _sha256(tokens)})
    path = evidence_path(out_dir, step)
    evidence = _load_or_new(path, step, run_identity)
    _merge_section(evidence, identities, "advantage", values)
    return _commit(path, evidence)


def _flatten_metric(value: Any, where: str) -> list[int | float]:
    value = _jsonable(value, where)
    flat: list[int | float] = []

    def visit(item: Any, item_where: str) -> None:
        if isinstance(item, list):
            for idx, child in enumerate(item):
                visit(child, f"{item_where}[{idx}]")
            return
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise EvidenceError(f"{item_where} must contain only numeric scalars")
        flat.append(item)

    visit(value, where)
    if not flat:
        raise EvidenceError(f"{where} cannot be empty")
    return flat


def _metric_key(metrics: Mapping[str, Any], candidates: tuple[str, ...], label: str) -> str:
    found = [key for key in candidates if key in metrics]
    if len(found) != 1:
        raise EvidenceError(f"actor metrics require exactly one {label} key from {candidates}; found {found}")
    return found[0]


def _summary(values: list[int | float]) -> dict[str, int | float]:
    numeric = [float(value) for value in values]
    return {
        "count": len(values),
        "min": min(numeric),
        "max": max(numeric),
        "mean": math.fsum(numeric) / len(numeric),
        "last": numeric[-1],
    }


def capture_actor_metrics(
    actor_metrics: Any, out_dir: str | Path, step: int, *,
    run_identity: Mapping[str, Any] | None = None,
) -> Path:
    """Capture unreduced actor metrics and explicit pg-loss/gradient summaries."""
    if hasattr(actor_metrics, "non_tensor_batch"):
        actor_metrics = actor_metrics.non_tensor_batch
    if not isinstance(actor_metrics, Mapping) or not actor_metrics:
        raise EvidenceError("actor_metrics must be a non-empty mapping")
    bad_names = [name for name in actor_metrics if not isinstance(name, str) or not name]
    if bad_names:
        raise EvidenceError(f"actor metrics have invalid names: {bad_names!r}")
    raw = {name: _flatten_metric(value, f"actor_metrics.{name}") for name, value in actor_metrics.items()}
    pg_key = _metric_key(raw, _PG_KEYS, "pg_loss")
    grad_key = _metric_key(raw, _GRAD_KEYS, "grad_norm")
    actor = {
        "raw_metrics": {name: raw[name] for name in sorted(raw)},
        "pg_loss": {"metric_key": pg_key, "values": raw[pg_key], "summary": _summary(raw[pg_key])},
        "grad_norm": {"metric_key": grad_key, "values": raw[grad_key], "summary": _summary(raw[grad_key])},
    }
    path = evidence_path(out_dir, step)
    evidence = _load_or_new(path, step, run_identity)
    if evidence.get("actor") is not None and evidence["actor"] != actor:
        raise EvidenceError("attempted to overwrite actor evidence with different data")
    evidence["actor"] = actor
    _refresh(evidence)
    return _commit(path, evidence)


def validate_evidence(evidence: Mapping[str, Any], *, require_complete: bool = True) -> None:
    """Validate schema, stable identities, hashes, and optionally all E3 sections."""
    if not isinstance(evidence, Mapping):
        raise EvidenceError("evidence must be an object")
    if evidence.get("schema") != SCHEMA:
        raise EvidenceError(f"evidence schema must be {SCHEMA!r}")
    _valid_step(evidence.get("step"))
    if not isinstance(evidence.get("run_identity"), Mapping):
        raise EvidenceError("run_identity must be an object")
    rows = evidence.get("rows")
    if not isinstance(rows, list):
        raise EvidenceError("rows must be a list")
    identities: list[tuple[str, int]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise EvidenceError(f"rows[{idx}] must be an object")
        schedule_id = row.get("schedule_row_id")
        rollout_idx = row.get("rollout_idx")
        if not isinstance(schedule_id, str) or not schedule_id:
            raise EvidenceError(f"rows[{idx}] has invalid schedule_row_id")
        if isinstance(rollout_idx, bool) or not isinstance(rollout_idx, int) or rollout_idx < 0:
            raise EvidenceError(f"rows[{idx}] has invalid rollout_idx")
        identities.append((schedule_id, rollout_idx))
    if len(identities) != len(set(identities)):
        raise EvidenceError("rows contain duplicate identities")
    if identities != sorted(identities):
        raise EvidenceError("rows are not stably sorted by (schedule_row_id, rollout_idx)")
    if require_complete and not rows:
        raise EvidenceError("complete evidence must contain rows")

    # Validate per-row hashes before trusting global section hashes.
    for idx, row in enumerate(rows):
        completion = row.get("completion")
        if completion is not None:
            tokens = completion.get("tokens") if isinstance(completion, Mapping) else None
            if (not isinstance(tokens, list) or not tokens
                    or any(isinstance(token, bool) or not isinstance(token, int) for token in tokens)):
                raise EvidenceError(f"rows[{idx}] completion tokens must be a non-empty integer vector")
            if completion.get("sha256") != _sha256(tokens):
                raise EvidenceError(f"rows[{idx}] completion hash mismatch")
        reward = row.get("reward")
        if reward is not None:
            if not isinstance(reward, Mapping) or not reward:
                raise EvidenceError(f"rows[{idx}] reward must be a non-empty object")
            for name, value in reward.items():
                if not isinstance(name, str) or not name or isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise EvidenceError(f"rows[{idx}] reward component {name!r} must be numeric")
                if isinstance(value, float) and not math.isfinite(value):
                    raise EvidenceError(f"rows[{idx}] reward component {name!r} is non-finite")
        advantage = row.get("advantage")
        if advantage is not None:
            tokens = advantage.get("tokens") if isinstance(advantage, Mapping) else None
            if (not isinstance(tokens, list) or not tokens
                    or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in tokens)):
                raise EvidenceError(f"rows[{idx}] advantage tokens must be a non-empty numeric vector")
            if advantage.get("sha256") != _sha256(tokens):
                raise EvidenceError(f"rows[{idx}] advantage hash mismatch")
            row_value = advantage.get("row_value")
            expected_row = tokens[0] if all(value == tokens[0] for value in tokens) else None
            if row_value != expected_row:
                raise EvidenceError(f"rows[{idx}] advantage row_value does not match token values")
        if require_complete:
            missing = [section for section in _ROW_SECTIONS if section not in row]
            if missing:
                raise EvidenceError(f"rows[{idx}] missing sections {missing}")

    expected = dict(evidence)
    _refresh(expected)
    if evidence.get("section_hashes") != expected["section_hashes"]:
        raise EvidenceError("section_hashes do not match evidence content")
    if evidence.get("complete") != expected["complete"]:
        raise EvidenceError("complete flag does not match evidence content")
    if require_complete and not expected["complete"]:
        raise EvidenceError("evidence is incomplete")
    actor = evidence.get("actor")
    if actor is not None:
        if not isinstance(actor, Mapping):
            raise EvidenceError("actor must be an object")
        for section in ("raw_metrics", "pg_loss", "grad_norm"):
            if section not in actor:
                raise EvidenceError(f"actor missing {section}")
        raw = actor["raw_metrics"]
        if not isinstance(raw, Mapping) or not raw:
            raise EvidenceError("actor.raw_metrics must be a non-empty object")
        for name, values in raw.items():
            if not isinstance(name, str) or not name or not isinstance(values, list) or not values:
                raise EvidenceError(f"actor raw metric {name!r} must be a non-empty vector")
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
                raise EvidenceError(f"actor raw metric {name!r} must contain numeric scalars")
        for label in ("pg_loss", "grad_norm"):
            section = actor[label]
            if not isinstance(section, Mapping):
                raise EvidenceError(f"actor.{label} must be an object")
            metric_key = section.get("metric_key")
            if metric_key not in raw:
                raise EvidenceError(f"actor.{label}.metric_key is absent from raw_metrics")
            if section.get("values") != raw[metric_key]:
                raise EvidenceError(f"actor.{label}.values differ from raw_metrics")
            if section.get("summary") != _summary(raw[metric_key]):
                raise EvidenceError(f"actor.{label}.summary does not match raw values")


def load_evidence(path: str | Path, *, require_complete: bool = True) -> dict[str, Any]:
    evidence = _load_json(path)
    validate_evidence(evidence, require_complete=require_complete)
    return evidence


def _check(name: str, ok: bool, detail: Any) -> dict[str, Any]:
    return {"name": name, "status": "PASS" if ok else "FAIL", "detail": _jsonable(detail)}


def _tolerant_vectors(
    reference: Sequence[int | float], candidate: Sequence[int | float], *,
    abs_tol: float, rel_tol: float | None,
) -> tuple[bool, list[dict[str, Any]]]:
    differences: list[dict[str, Any]] = []
    if len(reference) != len(candidate):
        return False, [{"reason": "length", "reference": len(reference), "candidate": len(candidate)}]
    for idx, (ref, cand) in enumerate(zip(reference, candidate)):
        ref_f, cand_f = float(ref), float(cand)
        absolute = abs(ref_f - cand_f)
        scale = max(abs(ref_f), abs(cand_f))
        relative = 0.0 if absolute == 0.0 else (math.inf if scale == 0.0 else absolute / scale)
        ok = absolute <= abs_tol and (rel_tol is None or relative <= rel_tol)
        if not ok:
            differences.append({
                "index": idx, "reference": ref_f, "candidate": cand_f,
                "absolute_error": absolute, "relative_error": relative,
            })
    return not differences, differences[:64]


def _actor_compare(reference: Mapping[str, Any], candidate: Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
    ref_raw, cand_raw = reference["raw_metrics"], candidate["raw_metrics"]
    ref_keys, cand_keys = set(ref_raw), set(cand_raw)
    detail: dict[str, Any] = {
        "missing_metric_keys": sorted(ref_keys - cand_keys),
        "extra_metric_keys": sorted(cand_keys - ref_keys),
        "other_raw_metrics_exact": True,
    }
    keys_ok = ref_keys == cand_keys

    ref_pg_key = reference["pg_loss"].get("metric_key")
    cand_pg_key = candidate["pg_loss"].get("metric_key")
    ref_grad_key = reference["grad_norm"].get("metric_key")
    cand_grad_key = candidate["grad_norm"].get("metric_key")
    key_identity_ok = ref_pg_key == cand_pg_key and ref_grad_key == cand_grad_key
    detail["metric_identity_match"] = key_identity_ok

    ignored = {ref_pg_key, ref_grad_key, cand_pg_key, cand_grad_key}
    # Hardware/throughput telemetry under the ``perf/`` namespace (cpu_memory_used_gb,
    # max_memory_reserved_gb, mfu_actor, timing, ...) is inherently non-deterministic and is
    # NOT a scientific quantity: it must not gate RLCR == PAIR(lambda=0) numerical parity.
    # It is recorded separately for transparency but excluded from the exactness requirement.
    nondeterministic = sorted(
        k for k in (ref_keys & cand_keys - ignored) if str(k).startswith("perf/"))
    other_diffs = []
    for key in sorted(ref_keys & cand_keys - ignored):
        if str(key).startswith("perf/"):
            continue
        if ref_raw[key] != cand_raw[key]:
            other_diffs.append(key)
    detail["other_raw_metrics_exact"] = not other_diffs
    detail["other_raw_metric_differences"] = other_diffs
    detail["ignored_nondeterministic_perf_keys"] = nondeterministic

    pg_ok, pg_diff = _tolerant_vectors(
        reference["pg_loss"].get("values", []), candidate["pg_loss"].get("values", []),
        abs_tol=PG_LOSS_ABS_TOL, rel_tol=None,
    )
    grad_ok, grad_diff = _tolerant_vectors(
        reference["grad_norm"].get("values", []), candidate["grad_norm"].get("values", []),
        abs_tol=GRAD_NORM_ABS_TOL, rel_tol=GRAD_NORM_REL_TOL,
    )
    detail["pg_loss"] = {"status": "PASS" if pg_ok else "FAIL", "differences": pg_diff}
    detail["grad_norm"] = {"status": "PASS" if grad_ok else "FAIL", "differences": grad_diff}

    # Summary fields are independently checked so a malformed/tampered summary cannot pass
    # merely because its raw vector is acceptable.
    summary_checks = []
    for label, abs_tol, rel_tol in (
        ("pg_loss", PG_LOSS_ABS_TOL, None),
        ("grad_norm", GRAD_NORM_ABS_TOL, GRAD_NORM_REL_TOL),
    ):
        ref_summary = reference[label].get("summary", {})
        cand_summary = candidate[label].get("summary", {})
        for field in ("count", "min", "max", "mean", "last"):
            if field == "count":
                ok = ref_summary.get(field) == cand_summary.get(field)
                diff = [] if ok else [{"reference": ref_summary.get(field), "candidate": cand_summary.get(field)}]
            else:
                ok, diff = _tolerant_vectors(
                    [ref_summary.get(field)], [cand_summary.get(field)],
                    abs_tol=abs_tol, rel_tol=rel_tol,
                )
            summary_checks.append({"metric": label, "field": field, "status": "PASS" if ok else "FAIL", "differences": diff})
    detail["summary_checks"] = summary_checks
    summary_ok = all(item["status"] == "PASS" for item in summary_checks)
    ok = keys_ok and key_identity_ok and not other_diffs and pg_ok and grad_ok and summary_ok
    return ok, detail


def compare_evidence(reference: str | Path | Mapping[str, Any],
                     candidate: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Compare complete evidence, returning a machine-readable PASS/FAIL report.

    Completion, reward, and advantage sections use exact canonical JSON equality.
    Actor pg loss uses ``abs <= 1e-6``.  Every gradient norm must satisfy both
    ``abs <= 5e-4`` and ``relative <= 5e-4``.  Any malformed/missing/duplicate
    identity or section returns FAIL; it never degrades to a partial comparison.
    """
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "status": "FAIL",
        "tolerances": {
            "actor_pg_loss_abs": PG_LOSS_ABS_TOL,
            "actor_grad_norm_abs": GRAD_NORM_ABS_TOL,
            "actor_grad_norm_relative": GRAD_NORM_REL_TOL,
            "grad_norm_requires_abs_and_relative": True,
        },
        "checks": [],
        "errors": [],
    }
    try:
        ref = load_evidence(reference) if isinstance(reference, (str, Path)) else dict(reference)
        cand = load_evidence(candidate) if isinstance(candidate, (str, Path)) else dict(candidate)
        if not isinstance(reference, (str, Path)):
            validate_evidence(ref, require_complete=True)
        if not isinstance(candidate, (str, Path)):
            validate_evidence(cand, require_complete=True)
    except (EvidenceError, TypeError, ValueError) as exc:
        report["errors"].append({"kind": "invalid_evidence", "message": str(exc)})
        report["checks"].append(_check("evidence_valid_and_complete", False, str(exc)))
        return report

    report["checks"].append(_check("evidence_valid_and_complete", True, "both artifacts validated"))
    ref_ids = [(row["schedule_row_id"], row["rollout_idx"]) for row in ref["rows"]]
    cand_ids = [(row["schedule_row_id"], row["rollout_idx"]) for row in cand["rows"]]
    identity_ok = (
        ref["step"] == cand["step"]
        and ref["run_identity"] == cand["run_identity"]
        and ref_ids == cand_ids
    )
    report["checks"].append(_check("identity", identity_ok, {
        "step_match": ref["step"] == cand["step"],
        "run_identity_match": ref["run_identity"] == cand["run_identity"],
        "row_identity_match": ref_ids == cand_ids,
        "reference_rows": len(ref_ids), "candidate_rows": len(cand_ids),
    }))
    if not identity_ok:
        report["errors"].append({"kind": "identity_mismatch", "message": "comparison aborted fail-closed"})
        for section in (*_ROW_SECTIONS, "actor"):
            report["checks"].append(_check(section, False, "not compared because identity mismatched"))
        return report

    for section in _ROW_SECTIONS:
        exact = ref["section_hashes"][section] == cand["section_hashes"][section]
        differing = [
            {"schedule_row_id": ref_row["schedule_row_id"], "rollout_idx": ref_row["rollout_idx"]}
            for ref_row, cand_row in zip(ref["rows"], cand["rows"])
            if _canonical_bytes(ref_row[section]) != _canonical_bytes(cand_row[section])
        ][:64]
        report["checks"].append(_check(section, exact, {
            "comparison": "exact", "differing_rows": differing,
            "reference_sha256": ref["section_hashes"][section],
            "candidate_sha256": cand["section_hashes"][section],
        }))

    actor_ok, actor_detail = _actor_compare(ref["actor"], cand["actor"])
    report["checks"].append(_check("actor", actor_ok, actor_detail))
    report["status"] = "PASS" if all(item["status"] == "PASS" for item in report["checks"]) else "FAIL"
    return report


def write_report(path: str | Path, report: Mapping[str, Any]) -> Path:
    """Atomically write a comparator report."""
    if report.get("schema") != REPORT_SCHEMA or report.get("status") not in {"PASS", "FAIL"}:
        raise EvidenceError("invalid E3 parity report")
    return _atomic_write_json(path, report)
