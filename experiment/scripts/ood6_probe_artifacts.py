#!/usr/bin/env python3
"""Validate and materialize the frozen inputs used by the OOD6 probe runners.

The OOD6 table intentionally mixes five sizeable OOD evaluation manifests with
the existing VQA-RAD result.  Three of the five new manifests are the frozen
*option-visible* variants.  This helper keeps the runner scripts honest:

* every feature cache must match its manifest by the complete qa_id set;
* a frozen manifest hash and row count are checked before any GPU work;
* paths containing ``choice_hidden`` are rejected;
* VQA-Med 2019 is evaluated on all 496 rows, then filtered deterministically to
  the 64 rows whose manifest ``answer_type`` is ``closed``.

No command mutates an existing output.  The shell runners either validate and
reuse it or move an invalid/partial file into their recovery area first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterable

import numpy as np


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{line_number}: expected JSON object")
            rows.append(row)
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def indexed(rows: Iterable[dict], *, source: str) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for position, row in enumerate(rows):
        if "qa_id" not in row:
            raise KeyError(f"{source}: row {position} has no qa_id")
        key = str(row["qa_id"])
        if key in result:
            raise ValueError(f"{source}: duplicate qa_id {key!r}")
        result[key] = row
    return result


def selected_manifest_rows(
    manifest: Path,
    *,
    expected_manifest_rows: int,
    expected_sha256: str,
    answer_type: str | None = None,
    expected_selected_rows: int | None = None,
) -> tuple[list[dict], dict[str, dict]]:
    if "choice_hidden" in str(manifest).lower():
        raise ValueError(f"choice-hidden manifest is forbidden: {manifest}")
    actual_sha256 = sha256(manifest)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"manifest hash drift for {manifest}: {actual_sha256} != {expected_sha256}"
        )
    all_rows = read_jsonl(manifest)
    if len(all_rows) != expected_manifest_rows:
        raise ValueError(
            f"{manifest}: expected {expected_manifest_rows} rows, found {len(all_rows)}"
        )
    indexed(all_rows, source=str(manifest))
    selected = (
        all_rows
        if answer_type is None
        else [row for row in all_rows if row.get("answer_type") == answer_type]
    )
    if expected_selected_rows is not None and len(selected) != expected_selected_rows:
        raise ValueError(
            f"{manifest}: expected {expected_selected_rows} selected rows, "
            f"found {len(selected)}"
        )
    return selected, indexed(selected, source=f"{manifest}[{answer_type or 'all'}]")


def feature_rows(feature_root: Path) -> list[dict]:
    if "choice_hidden" in str(feature_root).lower():
        raise ValueError(f"choice-hidden feature cache is forbidden: {feature_root}")
    paths = sorted(feature_root.glob("shard_*_of_*/chunk_*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"no feature chunks below {feature_root}")
    rows: list[dict] = []
    for path in paths:
        rows.extend(read_jsonl(path))
    return rows


def validate_feature_contract(
    *,
    manifest: Path,
    features: Path,
    expected_rows: int,
    expected_sha256: str,
    protocol: str,
) -> tuple[list[dict], list[dict]]:
    manifest_rows, manifest_by_id = selected_manifest_rows(
        manifest,
        expected_manifest_rows=expected_rows,
        expected_sha256=expected_sha256,
    )
    cached = feature_rows(features)
    if len(cached) != expected_rows:
        raise ValueError(
            f"{features}: expected {expected_rows} feature rows, found {len(cached)}"
        )
    cached_by_id = indexed(cached, source=str(features))
    missing = sorted(set(manifest_by_id) - set(cached_by_id))
    extra = sorted(set(cached_by_id) - set(manifest_by_id))
    if missing or extra:
        raise ValueError(
            f"manifest/cache qa_id mismatch: missing={missing[:5]}, extra={extra[:5]}"
        )
    required = {
        "qa_id",
        "image_id",
        "image_path",
        "question",
        "parsed_answer",
        "raw_completion",
        "z",
    }
    for qa_id, row in cached_by_id.items():
        absent = sorted(required - row.keys())
        if absent:
            raise KeyError(f"{features}: qa_id={qa_id!r} missing {absent}")
        if int(row["z"]) not in (0, 1):
            raise ValueError(f"{features}: qa_id={qa_id!r} has non-binary z")
        manifest_row = manifest_by_id[qa_id]
        if str(row["image_path"]) != str(manifest_row.get("image_path", "")):
            raise ValueError(f"{features}: qa_id={qa_id!r} image_path drift")
        if str(row["question"]) != str(manifest_row.get("question_raw", "")):
            raise ValueError(f"{features}: qa_id={qa_id!r} question text drift")
    if protocol == "option-visible":
        marker = "Select the single best option."
        invisible = [
            str(row["qa_id"])
            for row in manifest_rows
            if marker not in str(row.get("question_raw", ""))
        ]
        if invisible:
            raise ValueError(
                f"{manifest}: {len(invisible)} rows lack the option-visible instruction"
            )
        if "option_visible_" not in str(features):
            raise ValueError(f"not an option-visible feature cache: {features}")
    return manifest_rows, cached


def write_jsonl_atomic(path: Path, rows: Iterable[dict]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def write_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def inspect_jsonl(
    *,
    manifest: Path,
    source: Path,
    expected_manifest_rows: int,
    expected_sha256: str,
    answer_type: str | None,
    expected_rows: int,
    required_fields: list[str],
) -> list[dict]:
    _, expected_by_id = selected_manifest_rows(
        manifest,
        expected_manifest_rows=expected_manifest_rows,
        expected_sha256=expected_sha256,
        answer_type=answer_type,
        expected_selected_rows=expected_rows,
    )
    rows = read_jsonl(source)
    if len(rows) != expected_rows:
        raise ValueError(f"{source}: expected {expected_rows} rows, found {len(rows)}")
    actual_by_id = indexed(rows, source=str(source))
    if set(actual_by_id) != set(expected_by_id):
        raise ValueError(f"{source}: qa_id set does not match the requested manifest subset")
    for qa_id, row in actual_by_id.items():
        absent = [field for field in required_fields if field not in row]
        if absent:
            raise KeyError(f"{source}: qa_id={qa_id!r} missing {absent}")
    return rows


def inspect_saplma(
    *,
    manifest: Path,
    source_npz: Path,
    source_jsonl: Path,
    expected_manifest_rows: int,
    expected_sha256: str,
    answer_type: str | None,
    expected_rows: int,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    _, expected_by_id = selected_manifest_rows(
        manifest,
        expected_manifest_rows=expected_manifest_rows,
        expected_sha256=expected_sha256,
        answer_type=answer_type,
        expected_selected_rows=expected_rows,
    )
    metadata = read_jsonl(source_jsonl)
    with np.load(source_npz) as payload:
        required = {"keys", "h", "z"}
        if not required.issubset(payload.files):
            raise KeyError(f"{source_npz}: missing arrays {sorted(required - set(payload.files))}")
        arrays = {key: payload[key].copy() for key in payload.files}
    keys = arrays["keys"].astype(str).tolist()
    if len(keys) != expected_rows:
        raise ValueError(f"{source_npz}: expected {expected_rows} rows, found {len(keys)}")
    if len(metadata) != expected_rows:
        raise ValueError(f"{source_jsonl}: expected {expected_rows} rows, found {len(metadata)}")
    metadata_keys = [str(row["qa_id"]) for row in metadata]
    if keys != metadata_keys:
        raise ValueError(f"{source_npz}: state keys and metadata order differ")
    if len(keys) != len(set(keys)):
        raise ValueError(f"{source_npz}: duplicate qa_id")
    if set(keys) != set(expected_by_id):
        raise ValueError(f"{source_npz}: qa_id set does not match the requested manifest subset")
    if arrays["h"].shape[0] != expected_rows or arrays["z"].shape[0] != expected_rows:
        raise ValueError(f"{source_npz}: array row counts do not match keys")
    return arrays, metadata


def read_json_object(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected one JSON object")
    return payload


def reject_choice_hidden(*paths: Path) -> None:
    forbidden = [str(path) for path in paths if "choice_hidden" in str(path).lower()]
    if forbidden:
        raise ValueError(f"choice-hidden artifact is forbidden: {forbidden[0]}")


def validate_prompted_row(row: dict, *, source: Path, qa_id: str, n_probes: int) -> None:
    required = {
        "qa_id",
        "image_id",
        "z",
        "self_probing",
        "self_probing_valid",
        "prompt_ensemble",
        "prompt_ensemble_valid",
        "n_valid_probes",
    }
    absent = sorted(required - row.keys())
    if absent:
        raise KeyError(f"{source}: qa_id={qa_id!r} missing {absent}")
    if int(row["z"]) not in (0, 1):
        raise ValueError(f"{source}: qa_id={qa_id!r} has non-binary z")
    for field in ("self_probing_valid", "prompt_ensemble_valid"):
        if not isinstance(row[field], bool):
            raise TypeError(f"{source}: qa_id={qa_id!r} {field} is not boolean")
    for field in ("self_probing", "prompt_ensemble"):
        value = float(row[field])
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{source}: qa_id={qa_id!r} invalid {field}={value}")
    n_valid = int(row["n_valid_probes"])
    if n_valid < 0 or n_valid > n_probes:
        raise ValueError(
            f"{source}: qa_id={qa_id!r} n_valid_probes={n_valid} outside [0,{n_probes}]"
        )
    if bool(row["prompt_ensemble_valid"]) != (n_valid > 0):
        raise ValueError(
            f"{source}: qa_id={qa_id!r} prompt_ensemble_valid disagrees "
            "with n_valid_probes"
        )


def validate_prompted_shard(
    *,
    manifest: Path,
    source: Path,
    audit_path: Path,
    model: Path,
    answers: Path,
    expected_manifest_rows: int,
    expected_sha256: str,
    protocol: str,
    shard: int,
    num_shards: int,
) -> tuple[list[dict], dict]:
    if num_shards < 1:
        raise ValueError("num_shards must be positive")
    if shard < 0 or shard >= num_shards:
        raise ValueError(f"shard must be in [0,{num_shards}), found {shard}")
    reject_choice_hidden(manifest, source, audit_path, model, answers)
    manifest_rows, _ = selected_manifest_rows(
        manifest,
        expected_manifest_rows=expected_manifest_rows,
        expected_sha256=expected_sha256,
    )
    if protocol == "option-visible":
        marker = "Select the single best option."
        invisible = [
            str(row["qa_id"])
            for row in manifest_rows
            if marker not in str(row.get("question_raw", ""))
        ]
        if invisible:
            raise ValueError(
                f"{manifest}: {len(invisible)} rows lack the option-visible instruction"
            )
    expected_rows = manifest_rows[shard::num_shards]
    expected_ids = [str(row["qa_id"]) for row in expected_rows]
    rows = read_jsonl(source)
    if len(rows) != len(expected_ids):
        raise ValueError(
            f"{source}: expected {len(expected_ids)} rows for shard {shard}, "
            f"found {len(rows)}"
        )
    actual_ids = [str(row.get("qa_id", "")) for row in rows]
    if len(actual_ids) != len(set(actual_ids)):
        raise ValueError(f"{source}: duplicate qa_id inside shard {shard}")
    if actual_ids != expected_ids:
        if set(actual_ids) == set(expected_ids):
            raise ValueError(f"{source}: shard rows are not in frozen manifest order")
        missing = sorted(set(expected_ids) - set(actual_ids))
        extra = sorted(set(actual_ids) - set(expected_ids))
        raise ValueError(
            f"{source}: shard qa_id mismatch: missing={missing[:5]}, extra={extra[:5]}"
        )

    audit = read_json_object(audit_path)
    if audit.get("schema") != "prompted_confidence_baselines_v1":
        raise ValueError(f"{audit_path}: unexpected schema {audit.get('schema')!r}")
    expected_paths = {
        "model": str(model.resolve()),
        "answers": str(answers.resolve()),
        "manifest": str(manifest.resolve()),
    }
    for field, expected in expected_paths.items():
        if audit.get(field) != expected:
            raise ValueError(
                f"{audit_path}: {field} drift: {audit.get(field)!r} != {expected!r}"
            )
    if int(audit.get("rows", -1)) != len(rows):
        raise ValueError(f"{audit_path}: row count disagrees with shard output")
    n_probes = int(audit.get("n_probe_templates", 0))
    if n_probes < 1:
        raise ValueError(f"{audit_path}: invalid n_probe_templates={n_probes}")
    if audit.get("invalid_policy") != "invalid elicitation retained with confidence 0.5":
        raise ValueError(f"{audit_path}: invalid elicitation policy drift")
    if audit.get("actor_frozen") is not True:
        raise ValueError(f"{audit_path}: actor_frozen is not true")
    if audit.get("answer_reused_from_frozen_predictions") is not True:
        raise ValueError(
            f"{audit_path}: answer_reused_from_frozen_predictions is not true"
        )

    for qa_id, row in zip(actual_ids, rows):
        validate_prompted_row(row, source=source, qa_id=qa_id, n_probes=n_probes)
    observed_self_rate = float(np.mean([row["self_probing_valid"] for row in rows]))
    observed_ensemble_rate = float(
        np.mean([row["prompt_ensemble_valid"] for row in rows])
    )
    for field, observed in (
        ("self_probing_valid_rate", observed_self_rate),
        ("prompt_ensemble_valid_rate", observed_ensemble_rate),
    ):
        recorded = float(audit.get(field, float("nan")))
        if not math.isfinite(recorded) or not math.isclose(
            recorded, observed, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                f"{audit_path}: {field}={recorded} disagrees with rows ({observed})"
            )
    return rows, audit


def merge_prompted_shards(
    *,
    manifest: Path,
    shard_paths: list[Path],
    shard_audits: list[Path],
    model: Path,
    answers: Path,
    output: Path,
    output_audit: Path,
    expected_manifest_rows: int,
    expected_sha256: str,
    protocol: str,
    num_shards: int,
) -> dict:
    if num_shards != len(shard_paths) or num_shards != len(shard_audits):
        raise ValueError(
            "num_shards must equal the number of shard outputs and shard audits"
        )
    reject_choice_hidden(
        manifest,
        model,
        answers,
        output,
        output_audit,
        *shard_paths,
        *shard_audits,
    )
    # The frozen answer file is itself part of the protocol contract, not just
    # an opaque input named by the per-shard audits.
    inspect_jsonl(
        manifest=manifest,
        source=answers,
        expected_manifest_rows=expected_manifest_rows,
        expected_sha256=expected_sha256,
        answer_type=None,
        expected_rows=expected_manifest_rows,
        required_fields=["parsed_answer", "raw_completion", "z"],
    )
    manifest_rows, _ = selected_manifest_rows(
        manifest,
        expected_manifest_rows=expected_manifest_rows,
        expected_sha256=expected_sha256,
    )

    rows_by_id: dict[str, dict] = {}
    audits: list[dict] = []
    per_shard_rows: list[int] = []
    for shard, (source, audit_path) in enumerate(zip(shard_paths, shard_audits)):
        rows, audit = validate_prompted_shard(
            manifest=manifest,
            source=source,
            audit_path=audit_path,
            model=model,
            answers=answers,
            expected_manifest_rows=expected_manifest_rows,
            expected_sha256=expected_sha256,
            protocol=protocol,
            shard=shard,
            num_shards=num_shards,
        )
        for row in rows:
            qa_id = str(row["qa_id"])
            if qa_id in rows_by_id:
                raise ValueError(f"duplicate qa_id across prompted shards: {qa_id!r}")
            rows_by_id[qa_id] = row
        audits.append(audit)
        per_shard_rows.append(len(rows))

    expected_ids = [str(row["qa_id"]) for row in manifest_rows]
    if set(rows_by_id) != set(expected_ids):
        missing = sorted(set(expected_ids) - set(rows_by_id))
        extra = sorted(set(rows_by_id) - set(expected_ids))
        raise ValueError(
            f"merged shard qa_id mismatch: missing={missing[:5]}, extra={extra[:5]}"
        )
    ordered_rows = [rows_by_id[qa_id] for qa_id in expected_ids]
    n_probes_values = {int(audit["n_probe_templates"]) for audit in audits}
    invalid_policies = {str(audit["invalid_policy"]) for audit in audits}
    if len(n_probes_values) != 1 or len(invalid_policies) != 1:
        raise ValueError("prompted shard audit protocol fields disagree")

    combined_audit = {
        "schema": "prompted_confidence_baselines_v1",
        "model": str(model.resolve()),
        "answers": str(answers.resolve()),
        "manifest": str(manifest.resolve()),
        "manifest_sha256": expected_sha256,
        "rows": len(ordered_rows),
        "n_probe_templates": n_probes_values.pop(),
        "self_probing_valid_rate": float(
            np.mean([row["self_probing_valid"] for row in ordered_rows])
        ),
        "prompt_ensemble_valid_rate": float(
            np.mean([row["prompt_ensemble_valid"] for row in ordered_rows])
        ),
        "invalid_policy": invalid_policies.pop(),
        "actor_frozen": True,
        "answer_reused_from_frozen_predictions": True,
        "protocol": protocol,
        "merge_schema": "ood6_prompted_stride_merge_v1",
        "num_shards": num_shards,
        "shard_scheme": "manifest_stride",
        "per_shard_rows": per_shard_rows,
        "shard_sha256": [sha256(path) for path in shard_paths],
    }

    if output.exists() or output_audit.exists():
        raise FileExistsError(
            f"refusing to overwrite merged outputs: {output}, {output_audit}"
        )
    # Stage both complete files first.  Each final name is then published by an
    # atomic rename; on an unexpected second-rename failure, roll back the first
    # file so consumers never inherit a deliberately half-published pair.
    output.parent.mkdir(parents=True, exist_ok=True)
    output_audit.parent.mkdir(parents=True, exist_ok=True)
    staged_output = output.with_name(f".{output.name}.merge.{os.getpid()}")
    staged_audit = output_audit.with_name(f".{output_audit.name}.merge.{os.getpid()}")
    published_output = False
    try:
        with staged_output.open("w", encoding="utf-8") as handle:
            for row in ordered_rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        with staged_audit.open("w", encoding="utf-8") as handle:
            json.dump(combined_audit, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staged_output, output)
        published_output = True
        os.replace(staged_audit, output_audit)
    except BaseException:
        if published_output and not output_audit.exists():
            output.unlink(missing_ok=True)
        raise
    finally:
        staged_output.unlink(missing_ok=True)
        staged_audit.unlink(missing_ok=True)
    return combined_audit


def common_manifest_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-rows", type=int, required=True)
    parser.add_argument("--expected-sha256", required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    preflight = subparsers.add_parser("preflight")
    common_manifest_arguments(preflight)
    preflight.add_argument("--features", type=Path, required=True)
    preflight.add_argument("--protocol", choices=("free-form", "option-visible"), required=True)

    freeze = subparsers.add_parser("freeze")
    common_manifest_arguments(freeze)
    freeze.add_argument("--features", type=Path, required=True)
    freeze.add_argument("--protocol", choices=("free-form", "option-visible"), required=True)
    freeze.add_argument("--output", type=Path, required=True)

    inspect_lines = subparsers.add_parser("inspect-jsonl")
    common_manifest_arguments(inspect_lines)
    inspect_lines.add_argument("--input", type=Path, required=True)
    inspect_lines.add_argument("--answer-type")
    inspect_lines.add_argument("--expected-rows", type=int, required=True)
    inspect_lines.add_argument("--required-field", action="append", default=[])

    filter_lines = subparsers.add_parser("filter-jsonl")
    common_manifest_arguments(filter_lines)
    filter_lines.add_argument("--input", type=Path, required=True)
    filter_lines.add_argument("--output", type=Path, required=True)
    filter_lines.add_argument("--answer-type", required=True)
    filter_lines.add_argument("--expected-selected-rows", type=int, required=True)
    filter_lines.add_argument("--required-field", action="append", default=[])

    inspect_states = subparsers.add_parser("inspect-saplma")
    common_manifest_arguments(inspect_states)
    inspect_states.add_argument("--input-npz", type=Path, required=True)
    inspect_states.add_argument("--input-jsonl", type=Path, required=True)
    inspect_states.add_argument("--answer-type")
    inspect_states.add_argument("--expected-rows", type=int, required=True)

    filter_states = subparsers.add_parser("filter-saplma")
    common_manifest_arguments(filter_states)
    filter_states.add_argument("--input-npz", type=Path, required=True)
    filter_states.add_argument("--input-jsonl", type=Path, required=True)
    filter_states.add_argument("--output-npz", type=Path, required=True)
    filter_states.add_argument("--output-jsonl", type=Path, required=True)
    filter_states.add_argument("--answer-type", required=True)
    filter_states.add_argument("--expected-selected-rows", type=int, required=True)

    inspect_prompted_shard = subparsers.add_parser("inspect-prompted-shard")
    common_manifest_arguments(inspect_prompted_shard)
    inspect_prompted_shard.add_argument("--input", type=Path, required=True)
    inspect_prompted_shard.add_argument("--audit", type=Path, required=True)
    inspect_prompted_shard.add_argument("--model", type=Path, required=True)
    inspect_prompted_shard.add_argument("--answers", type=Path, required=True)
    inspect_prompted_shard.add_argument(
        "--protocol", choices=("free-form", "option-visible"), required=True
    )
    inspect_prompted_shard.add_argument("--shard", type=int, required=True)
    inspect_prompted_shard.add_argument("--num-shards", type=int, required=True)

    merge_prompted = subparsers.add_parser("merge-prompted-shards")
    common_manifest_arguments(merge_prompted)
    merge_prompted.add_argument(
        "--input-shard", type=Path, action="append", required=True
    )
    merge_prompted.add_argument(
        "--audit-shard", type=Path, action="append", required=True
    )
    merge_prompted.add_argument("--model", type=Path, required=True)
    merge_prompted.add_argument("--answers", type=Path, required=True)
    merge_prompted.add_argument("--output", type=Path, required=True)
    merge_prompted.add_argument("--output-audit", type=Path, required=True)
    merge_prompted.add_argument(
        "--protocol", choices=("free-form", "option-visible"), required=True
    )
    merge_prompted.add_argument("--num-shards", type=int, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command in {"preflight", "freeze"}:
        manifest_rows, cached = validate_feature_contract(
            manifest=args.manifest,
            features=args.features,
            expected_rows=args.expected_manifest_rows,
            expected_sha256=args.expected_sha256,
            protocol=args.protocol,
        )
        if args.command == "freeze":
            by_id = indexed(cached, source=str(args.features))
            frozen = []
            for manifest_row in manifest_rows:
                row = by_id[str(manifest_row["qa_id"])]
                frozen.append(
                    {
                        "qa_id": str(row["qa_id"]),
                        "image_id": str(row["image_id"]),
                        "parsed_answer": str(row.get("parsed_answer", "")),
                        "raw_completion": str(row["raw_completion"]),
                        "z": int(row["z"]),
                    }
                )
            write_jsonl_atomic(args.output, frozen)
        print(
            json.dumps(
                {
                    "command": args.command,
                    "features": str(args.features.resolve()),
                    "manifest": str(args.manifest.resolve()),
                    "manifest_sha256": args.expected_sha256,
                    "protocol": args.protocol,
                    "rows": len(manifest_rows),
                },
                sort_keys=True,
            )
        )
        return

    if args.command == "inspect-jsonl":
        rows = inspect_jsonl(
            manifest=args.manifest,
            source=args.input,
            expected_manifest_rows=args.expected_manifest_rows,
            expected_sha256=args.expected_sha256,
            answer_type=args.answer_type,
            expected_rows=args.expected_rows,
            required_fields=args.required_field,
        )
        print(json.dumps({"command": args.command, "input": str(args.input), "rows": len(rows)}))
        return

    if args.command == "filter-jsonl":
        full_rows = inspect_jsonl(
            manifest=args.manifest,
            source=args.input,
            expected_manifest_rows=args.expected_manifest_rows,
            expected_sha256=args.expected_sha256,
            answer_type=None,
            expected_rows=args.expected_manifest_rows,
            required_fields=args.required_field,
        )
        _, selected_by_id = selected_manifest_rows(
            args.manifest,
            expected_manifest_rows=args.expected_manifest_rows,
            expected_sha256=args.expected_sha256,
            answer_type=args.answer_type,
            expected_selected_rows=args.expected_selected_rows,
        )
        full_by_id = indexed(full_rows, source=str(args.input))
        selected = [
            full_by_id[str(row["qa_id"])]
            for row in read_jsonl(args.manifest)
            if str(row["qa_id"]) in selected_by_id
        ]
        write_jsonl_atomic(args.output, selected)
        print(
            json.dumps(
                {"command": args.command, "output": str(args.output), "rows": len(selected)}
            )
        )
        return

    if args.command == "inspect-saplma":
        _, metadata = inspect_saplma(
            manifest=args.manifest,
            source_npz=args.input_npz,
            source_jsonl=args.input_jsonl,
            expected_manifest_rows=args.expected_manifest_rows,
            expected_sha256=args.expected_sha256,
            answer_type=args.answer_type,
            expected_rows=args.expected_rows,
        )
        print(
            json.dumps(
                {"command": args.command, "input": str(args.input_npz), "rows": len(metadata)}
            )
        )
        return

    if args.command == "filter-saplma":
        arrays, metadata = inspect_saplma(
            manifest=args.manifest,
            source_npz=args.input_npz,
            source_jsonl=args.input_jsonl,
            expected_manifest_rows=args.expected_manifest_rows,
            expected_sha256=args.expected_sha256,
            answer_type=None,
            expected_rows=args.expected_manifest_rows,
        )
        _, selected_by_id = selected_manifest_rows(
            args.manifest,
            expected_manifest_rows=args.expected_manifest_rows,
            expected_sha256=args.expected_sha256,
            answer_type=args.answer_type,
            expected_selected_rows=args.expected_selected_rows,
        )
        mask = np.asarray(
            [str(row["qa_id"]) in selected_by_id for row in metadata], dtype=bool
        )
        selected_metadata = [row for row, keep in zip(metadata, mask) if keep]
        filtered = {
            key: value[mask] if value.ndim >= 1 and value.shape[0] == len(mask) else value
            for key, value in arrays.items()
        }
        write_npz_atomic(args.output_npz, **filtered)
        write_jsonl_atomic(args.output_jsonl, selected_metadata)
        print(
            json.dumps(
                {
                    "command": args.command,
                    "output": str(args.output_npz),
                    "rows": len(selected_metadata),
                }
            )
        )
        return

    if args.command == "inspect-prompted-shard":
        rows, _ = validate_prompted_shard(
            manifest=args.manifest,
            source=args.input,
            audit_path=args.audit,
            model=args.model,
            answers=args.answers,
            expected_manifest_rows=args.expected_manifest_rows,
            expected_sha256=args.expected_sha256,
            protocol=args.protocol,
            shard=args.shard,
            num_shards=args.num_shards,
        )
        print(
            json.dumps(
                {
                    "command": args.command,
                    "input": str(args.input),
                    "rows": len(rows),
                    "shard": args.shard,
                    "num_shards": args.num_shards,
                },
                sort_keys=True,
            )
        )
        return

    if args.command == "merge-prompted-shards":
        audit = merge_prompted_shards(
            manifest=args.manifest,
            shard_paths=args.input_shard,
            shard_audits=args.audit_shard,
            model=args.model,
            answers=args.answers,
            output=args.output,
            output_audit=args.output_audit,
            expected_manifest_rows=args.expected_manifest_rows,
            expected_sha256=args.expected_sha256,
            protocol=args.protocol,
            num_shards=args.num_shards,
        )
        print(json.dumps(audit, indent=2, sort_keys=True))
        return

    raise AssertionError(args.command)


if __name__ == "__main__":
    main()
