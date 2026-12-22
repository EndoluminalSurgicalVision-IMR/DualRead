#!/usr/bin/env python3
"""Aggregate the available three-domain OOD Natural/Strict CCG results.

The six-domain reliability table contains three datasets for which the frozen
exact-question/different-gold counterfactual CCG protocol has usable pairs:
VQA-RAD-600, PathVQA-1000, and VQA-Med2019-closed-64.  The stored VQA-Med JSON
aggregate covers the full 496-row source, so this script derives the aligned
closed-domain value from the frozen per-pair rows (45 eligible pairs).  It
computes an *available-domain* CCG macro and deliberately does not call it a
six-domain macro:

1. for each actor seed, take the unweighted arithmetic mean over the three
   available domains;
2. report the mean and sample standard deviation over seeds 43/17/29;
3. treat Base as a single seed-43 run and therefore report no seed standard
   deviation.

The ten multi-seed methods are read from ``results_full_roster.json`` and Base
is read from ``results.json``.  Inputs are validated strictly before any output
is written.  This script creates only an audited JSON result and a stand-alone
LaTeX tabular fragment; it never edits a paper source file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
NV = ROOT / "experiment" / "artifacts" / "natural_visual_verifier"
CCG_ROOT = NV / "ccg_ood_v1"
DEFAULT_BASE_RESULT = CCG_ROOT / "results" / "results.json"
DEFAULT_FULL_RESULT = (
    CCG_ROOT / "results_full_roster" / "results_full_roster.json"
)
DEFAULT_BASE_PAIRS = CCG_ROOT / "results" / "per_pair.jsonl"
DEFAULT_FULL_PAIRS = (
    CCG_ROOT / "results_full_roster" / "per_pair_full_roster.jsonl"
)
DEFAULT_OUTPUT_ROOT = NV / "ood3_ccg_macro_v1"

EXPECTED_BASE_SCHEMA = "ood_ccg_results_v1"
EXPECTED_FULL_SCHEMA = "ood_ccg_full_roster_v1"
OUTPUT_SCHEMA = "ood3_ccg_available_domain_macro_v1"

BACKBONES = ("qwen", "medgemma")
BACKBONE_NAMES = {
    "qwen": "Qwen3VL-2B",
    "medgemma": "MedGemma1.5-4B",
}
SEEDS = (43, 17, 29)
SCOPES = ("natural", "strict")


@dataclass(frozen=True)
class Domain:
    key: str
    title: str
    source_n: int
    candidate_pairs: int
    candidate_source_images: int
    protocol: str


DOMAINS = (
    Domain(
        key="vqa_rad",
        title="VQA-RAD",
        source_n=600,
        candidate_pairs=38,
        candidate_source_images=37,
        protocol="VQA-RAD-600 exact-question/different-gold hard negatives",
    ),
    Domain(
        key="pathvqa",
        title="PathVQA",
        source_n=1000,
        candidate_pairs=376,
        candidate_source_images=330,
        protocol="PathVQA-1000 exact-question/different-gold hard negatives",
    ),
    Domain(
        key="vqamed2019",
        title="VQA-Med 2019 (closed)",
        source_n=64,
        candidate_pairs=45,
        candidate_source_images=45,
        protocol=(
            "VQA-Med2019-closed-64 slice; 45 eligible exact-question/"
            "different-gold hard-negative pairs filtered from frozen "
            "full-496 per-pair results"
        ),
    ),
)

FULL_VQAMED_SOURCE_DOMAIN = Domain(
    key="vqamed2019",
    title="VQA-Med 2019 (full source validation only)",
    source_n=496,
    candidate_pairs=420,
    candidate_source_images=420,
    protocol="frozen full-496 source aggregate",
)

METHODS = (
    "base",
    "rlcr",
    "dcpo",
    "vl_calibration",
    "rlvr",
    "p_true",
    "self_probing",
    "prompt_ensemble",
    "saplma",
    "bicr",
    "dualread",
)
FULL_METHODS = (
    "rlvr",
    "rlcr",
    "dcpo",
    "vl_calibration",
    "p_true",
    "self_probing",
    "prompt_ensemble",
    "saplma",
    "bicr",
    "dualread",
)
METHOD_NAMES = {
    "base": "Base",
    "rlcr": "RLCR",
    "dcpo": "DCPO",
    "vl_calibration": "VL-Calibration",
    "rlvr": "GRPO (RLVR)",
    "p_true": "P(True)",
    "self_probing": "Self-probing",
    "prompt_ensemble": "Prompt ensemble",
    "saplma": "SAPLMA",
    "bicr": "BICR",
    "dualread": "DualRead",
}
MISSING_SIX_DOMAIN_DATASETS = (
    "PMC-VQA (option-visible)",
    "OmniMedVQA (option-visible)",
    "ReXVQA (option-visible)",
)


class ValidationError(RuntimeError):
    """Raised when an input artifact is not the frozen expected result."""


def relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT.resolve()))
    except ValueError:
        return str(resolved)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValidationError(f"missing input: {path}")
    if path.stat().st_size == 0:
        raise ValidationError(f"empty input: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValidationError(f"invalid JSON input {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValidationError(f"top-level JSON value is not an object: {path}")
    return value


def read_jsonl_objects(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValidationError(f"missing input: {path}")
    if path.stat().st_size == 0:
        raise ValidationError(f"empty input: {path}")
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValidationError(
                        f"{path}:{line_number}: JSONL row is not an object"
                    )
                rows.append(row)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValidationError(f"invalid JSONL input {path}: {error}") from error
    if not rows:
        raise ValidationError(f"JSONL input has no rows: {path}")
    return rows


def require_dict(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError(f"{label} must be an object")
    return value


def require_exact_keys(
    value: dict[str, Any], expected: set[str], label: str
) -> None:
    actual = set(value)
    if actual != expected:
        raise ValidationError(
            f"{label} keys differ: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )


def require_probability(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValidationError(f"{label} is not finite in [0,1]: {value!r}")
    return result


def require_nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValidationError(f"{label} must be a nonnegative integer")
    return value


def require_close(actual: Any, expected: float, label: str) -> None:
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        raise ValidationError(f"{label} must be numeric")
    actual_float = float(actual)
    if not math.isfinite(actual_float) or not math.isclose(
        actual_float, expected, rel_tol=1e-12, abs_tol=1e-12
    ):
        raise ValidationError(
            f"{label} disagrees with per-seed values: "
            f"{actual_float!r} != {expected!r}"
        )


def require_binary(value: Any, label: str) -> int:
    result = require_nonnegative_int(value, label)
    if result not in (0, 1):
        raise ValidationError(f"{label} must be 0 or 1")
    return result


def validate_source_headers(
    base: dict[str, Any],
    full: dict[str, Any],
    *,
    base_path: Path,
    full_path: Path,
) -> dict[str, Any]:
    if base.get("schema") != EXPECTED_BASE_SCHEMA:
        raise ValidationError(
            f"{base_path}: schema {base.get('schema')!r}, "
            f"expected {EXPECTED_BASE_SCHEMA!r}"
        )
    if full.get("schema") != EXPECTED_FULL_SCHEMA:
        raise ValidationError(
            f"{full_path}: schema {full.get('schema')!r}, "
            f"expected {EXPECTED_FULL_SCHEMA!r}"
        )
    if tuple(full.get("methods", ())) != FULL_METHODS:
        raise ValidationError(
            f"{full_path}: method roster/order is not the frozen roster"
        )
    for label, source in (("Base", base), ("full roster", full)):
        datasets = require_dict(source.get("datasets"), f"{label}.datasets")
        require_exact_keys(
            datasets, {domain.key for domain in DOMAINS}, f"{label}.datasets"
        )
        for domain in DOMAINS:
            require_exact_keys(
                require_dict(datasets[domain.key], f"{label}.{domain.key}"),
                set(BACKBONES),
                f"{label}.{domain.key}",
            )

    base_manifest = base.get("manifest")
    full_manifest = full.get("manifest")
    base_manifest_hash = base.get("manifest_sha256")
    full_manifest_hash = full.get("manifest_sha256")
    if (
        not isinstance(base_manifest, str)
        or base_manifest != full_manifest
        or not isinstance(base_manifest_hash, str)
        or len(base_manifest_hash) != 64
        or base_manifest_hash != full_manifest_hash
    ):
        raise ValidationError("Base/full-roster manifest provenance differs")
    manifest_path = Path(base_manifest)
    if not manifest_path.is_file():
        raise ValidationError(f"paired-evaluation manifest missing: {manifest_path}")
    actual_manifest_hash = sha256(manifest_path)
    if actual_manifest_hash != base_manifest_hash:
        raise ValidationError(
            "paired-evaluation manifest hash differs from frozen result"
        )
    return {
        "paired_evaluation_manifest": relative(manifest_path),
        "paired_evaluation_manifest_sha256": actual_manifest_hash,
        "base_result": {
            "path": relative(base_path),
            "sha256": sha256(base_path),
            "schema": EXPECTED_BASE_SCHEMA,
        },
        "full_roster_result": {
            "path": relative(full_path),
            "sha256": sha256(full_path),
            "schema": EXPECTED_FULL_SCHEMA,
        },
    }


def validate_method_domain(
    node: Any,
    *,
    label: str,
    domain: Domain,
    expected_seeds: tuple[int, ...],
) -> dict[str, Any]:
    method = require_dict(node, label)
    per_seed = require_dict(method.get("per_seed"), f"{label}.per_seed")
    expected_seed_keys = {str(seed) for seed in expected_seeds}
    require_exact_keys(per_seed, expected_seed_keys, f"{label}.per_seed")

    normalized: dict[str, Any] = {}
    for seed in expected_seeds:
        seed_label = f"{label}.per_seed.{seed}"
        item = require_dict(per_seed[str(seed)], seed_label)
        candidate_pairs = require_nonnegative_int(
            item.get("candidate_pairs"), f"{seed_label}.candidate_pairs"
        )
        candidate_images = require_nonnegative_int(
            item.get("candidate_source_images"),
            f"{seed_label}.candidate_source_images",
        )
        if candidate_pairs != domain.candidate_pairs:
            raise ValidationError(
                f"{seed_label}: candidate_pairs={candidate_pairs}, "
                f"expected {domain.candidate_pairs}"
            )
        if candidate_images != domain.candidate_source_images:
            raise ValidationError(
                f"{seed_label}: candidate_source_images={candidate_images}, "
                f"expected {domain.candidate_source_images}"
            )
        scopes: dict[str, Any] = {}
        for scope in SCOPES:
            scope_label = f"{seed_label}.{scope}"
            block = require_dict(item.get(scope), scope_label)
            ccg_auc = require_probability(
                block.get("ccg_auc"), f"{scope_label}.ccg_auc"
            )
            n = require_nonnegative_int(block.get("n"), f"{scope_label}.n")
            source_images = require_nonnegative_int(
                block.get("source_images"), f"{scope_label}.source_images"
            )
            if n == 0 or n > candidate_pairs:
                raise ValidationError(
                    f"{scope_label}.n={n} is outside 1..{candidate_pairs}"
                )
            if source_images == 0 or source_images > n:
                raise ValidationError(
                    f"{scope_label}.source_images={source_images} "
                    f"is outside 1..{n}"
                )
            scopes[scope] = {
                "ccg_auc": ccg_auc,
                "n": n,
                "source_images": source_images,
            }
        normalized[str(seed)] = {
            "candidate_pairs": candidate_pairs,
            "candidate_source_images": candidate_images,
            **scopes,
        }

    aggregate = require_dict(method.get("aggregate"), f"{label}.aggregate")
    if aggregate.get("seeds") != len(expected_seeds):
        raise ValidationError(
            f"{label}.aggregate.seeds={aggregate.get('seeds')!r}, "
            f"expected {len(expected_seeds)}"
        )
    for scope in SCOPES:
        block = require_dict(
            aggregate.get(scope), f"{label}.aggregate.{scope}"
        )
        values = [
            normalized[str(seed)][scope]["ccg_auc"] for seed in expected_seeds
        ]
        require_close(
            block.get("ccg_auc_mean"),
            statistics.mean(values),
            f"{label}.aggregate.{scope}.ccg_auc_mean",
        )
        expected_std = (
            statistics.stdev(values) if len(expected_seeds) > 1 else None
        )
        actual_std = block.get("ccg_auc_std")
        if expected_std is None:
            if actual_std is not None:
                raise ValidationError(
                    f"{label}.aggregate.{scope}.ccg_auc_std must be null"
                )
        else:
            require_close(
                actual_std,
                expected_std,
                f"{label}.aggregate.{scope}.ccg_auc_std",
            )
    return normalized


def build_closed_vqamed_index(
    rows: list[dict[str, Any]],
    *,
    label: str,
    required_methods: tuple[str, ...],
    required_seeds: tuple[int, ...],
) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Validate and summarize the VQA-Med2019 closed slice per actor/seed."""

    selected_rows = [
        row
        for row in rows
        if row.get("dataset") == "vqamed2019"
        and row.get("answer_type") == "closed"
    ]
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row_number, row in enumerate(selected_rows, start=1):
        backbone = row.get("backbone")
        method = row.get("method")
        seed = row.get("seed")
        if backbone not in BACKBONES:
            raise ValidationError(
                f"{label}: closed row {row_number} has unknown backbone "
                f"{backbone!r}"
            )
        if method not in required_methods:
            # The original result file intentionally also carries auxiliary
            # methods.  They are outside this aggregator's frozen roster.
            continue
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValidationError(
                f"{label}: closed row {row_number} has invalid seed {seed!r}"
            )
        if seed not in required_seeds:
            raise ValidationError(
                f"{label}: {backbone}/{method} has unexpected seed {seed}"
            )
        grouped.setdefault((backbone, method, seed), []).append(row)

    expected_groups = {
        (backbone, method, seed)
        for backbone in BACKBONES
        for method in required_methods
        for seed in required_seeds
    }
    require_exact_keys(
        grouped,
        expected_groups,
        f"{label}.vqamed2019_closed_groups",
    )

    reference_pair_ids: set[str] | None = None
    normalized: dict[tuple[str, str, int], dict[str, Any]] = {}
    for group, group_rows in sorted(grouped.items()):
        group_label = f"{label}.{group[0]}.{group[1]}.seed{group[2]}"
        closed_domain = DOMAINS[-1]
        if len(group_rows) != closed_domain.candidate_pairs:
            raise ValidationError(
                f"{group_label}: {len(group_rows)} closed pairs, expected "
                f"{closed_domain.candidate_pairs}"
            )
        pair_ids: set[str] = set()
        source_images: set[str] = set()
        normalized_rows: list[dict[str, Any]] = []
        for row_index, row in enumerate(group_rows, start=1):
            row_label = f"{group_label}.row{row_index}"
            pair_qa_id = row.get("pair_qa_id")
            source_image_id = row.get("source_image_id")
            if not isinstance(pair_qa_id, str) or not pair_qa_id:
                raise ValidationError(f"{row_label}.pair_qa_id is invalid")
            if not isinstance(source_image_id, str) or not source_image_id:
                raise ValidationError(
                    f"{row_label}.source_image_id is invalid"
                )
            if pair_qa_id in pair_ids:
                raise ValidationError(
                    f"{group_label}: duplicate pair_qa_id {pair_qa_id!r}"
                )
            pair_ids.add(pair_qa_id)
            source_images.add(source_image_id)

            z_real = require_binary(row.get("z_real"), f"{row_label}.z_real")
            z_hard = require_binary(row.get("z_hard"), f"{row_label}.z_hard")
            decisive = row.get("decisive")
            strict = row.get("strict_same_answer")
            if not isinstance(decisive, bool) or not isinstance(strict, bool):
                raise ValidationError(
                    f"{row_label}: decisive/strict flags must be booleans"
                )
            expected_decisive = z_real == 1 and z_hard == 0
            if decisive != expected_decisive:
                raise ValidationError(
                    f"{row_label}.decisive disagrees with z_real/z_hard"
                )
            answer_real = row.get("answer_real")
            answer_hard = row.get("answer_hard")
            if not isinstance(answer_real, str) or not isinstance(
                answer_hard, str
            ):
                raise ValidationError(
                    f"{row_label}: canonical answers must be strings"
                )
            expected_strict = (
                decisive and bool(answer_real) and answer_real == answer_hard
            )
            if strict != expected_strict:
                raise ValidationError(
                    f"{row_label}.strict_same_answer disagrees with answers"
                )
            confidence_real = require_probability(
                row.get("confidence_real"), f"{row_label}.confidence_real"
            )
            confidence_hard = require_probability(
                row.get("confidence_hard"), f"{row_label}.confidence_hard"
            )
            difference = confidence_real - confidence_hard
            expected_pair_value = (
                1.0 if difference > 0.0 else (0.5 if difference == 0.0 else 0.0)
            )
            pair_value = require_probability(
                row.get("ccg_pair_value"), f"{row_label}.ccg_pair_value"
            )
            if pair_value != expected_pair_value:
                raise ValidationError(
                    f"{row_label}.ccg_pair_value disagrees with confidence "
                    "difference"
                )
            normalized_rows.append(
                {
                    "pair_qa_id": pair_qa_id,
                    "source_image_id": source_image_id,
                    "decisive": decisive,
                    "strict": strict,
                    "ccg_auc_item": pair_value,
                }
            )

        if len(source_images) != closed_domain.candidate_source_images:
            raise ValidationError(
                f"{group_label}: {len(source_images)} source images, expected "
                f"{closed_domain.candidate_source_images}"
            )
        if reference_pair_ids is None:
            reference_pair_ids = pair_ids
        elif pair_ids != reference_pair_ids:
            raise ValidationError(
                f"{group_label}: closed pair IDs differ from the frozen roster"
            )

        scopes: dict[str, Any] = {}
        for scope, flag in (
            ("natural", "decisive"),
            ("strict", "strict"),
        ):
            scope_rows = [row for row in normalized_rows if row[flag]]
            if not scope_rows:
                raise ValidationError(f"{group_label}.{scope}: empty subset")
            scopes[scope] = {
                "ccg_auc": statistics.mean(
                    row["ccg_auc_item"] for row in scope_rows
                ),
                "n": len(scope_rows),
                "source_images": len(
                    {row["source_image_id"] for row in scope_rows}
                ),
            }
        normalized[group] = {
            "candidate_pairs": len(group_rows),
            "candidate_source_images": len(source_images),
            **scopes,
        }
    return normalized


def latex_number(mean: float, std_sample: float | None) -> str:
    mean_text = f"{mean:.3f}".removeprefix("0")
    if std_sample is None:
        return f"${mean_text}$"
    std_text = f"{std_sample:.3f}".removeprefix("0")
    return f"${mean_text}_{{\\pm{std_text}}}$"


def aggregate(
    base: dict[str, Any],
    full: dict[str, Any],
    *,
    base_closed: dict[tuple[str, str, int], dict[str, Any]],
    full_closed: dict[tuple[str, str, int], dict[str, Any]],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for backbone in BACKBONES:
        results[backbone] = {}
        for method_name in METHODS:
            source = base if method_name == "base" else full
            expected_seeds = (43,) if method_name == "base" else SEEDS
            per_domain: dict[str, dict[str, Any]] = {}
            for domain in DOMAINS:
                backbone_node = require_dict(
                    source["datasets"][domain.key][backbone],
                    f"{domain.key}.{backbone}",
                )
                if method_name == "base":
                    if "base" not in backbone_node:
                        raise ValidationError(
                            f"{domain.key}.{backbone}: Base result absent"
                        )
                else:
                    require_exact_keys(
                        backbone_node,
                        set(FULL_METHODS),
                        f"{domain.key}.{backbone}.methods",
                    )
                source_domain = (
                    FULL_VQAMED_SOURCE_DOMAIN
                    if domain.key == "vqamed2019"
                    else domain
                )
                # Validate the frozen JSON aggregate even when the aligned
                # VQA-Med metric below is derived from its per-pair companion.
                json_values = validate_method_domain(
                    backbone_node[method_name],
                    label=f"{domain.key}.{backbone}.{method_name}",
                    domain=source_domain,
                    expected_seeds=expected_seeds,
                )
                if domain.key != "vqamed2019":
                    per_domain[domain.key] = json_values
                    continue
                closed_index = (
                    base_closed if method_name == "base" else full_closed
                )
                per_domain[domain.key] = {
                    str(seed): closed_index[(backbone, method_name, seed)]
                    for seed in expected_seeds
                }

            per_seed: dict[str, Any] = {}
            for seed in expected_seeds:
                domain_values = {
                    domain.key: {
                        "candidate_pairs": per_domain[domain.key][str(seed)][
                            "candidate_pairs"
                        ],
                        "candidate_source_images": per_domain[domain.key][
                            str(seed)
                        ]["candidate_source_images"],
                        **{
                            scope: per_domain[domain.key][str(seed)][scope]
                            for scope in SCOPES
                        },
                    }
                    for domain in DOMAINS
                }
                per_seed[str(seed)] = {
                    "domains": domain_values,
                    "domain_macro": {
                        scope: statistics.mean(
                            domain_values[domain.key][scope]["ccg_auc"]
                            for domain in DOMAINS
                        )
                        for scope in SCOPES
                    },
                }

            aggregate_scopes: dict[str, Any] = {}
            for scope in SCOPES:
                values = [
                    per_seed[str(seed)]["domain_macro"][scope]
                    for seed in expected_seeds
                ]
                mean = statistics.mean(values)
                std_sample = (
                    statistics.stdev(values)
                    if len(expected_seeds) > 1
                    else None
                )
                aggregate_scopes[scope] = {
                    "mean": mean,
                    "std_sample": std_sample,
                    "seeds": list(expected_seeds),
                    "latex": latex_number(mean, std_sample),
                }
            results[backbone][method_name] = {
                "name": METHOD_NAMES[method_name],
                "per_seed": per_seed,
                "aggregate": aggregate_scopes,
            }
    return results


def render_table(result: dict[str, Any]) -> str:
    lines = [
        "% Generated by experiment/scripts/aggregate_ood3_ccg.py",
        (
            "% Available-domain macro over VQA-RAD-600, PathVQA-1000, "
            "and VQA-Med2019-closed-64; this is not a six-domain CCG macro."
        ),
        "\\begin{tabular}{@{}llcc@{}}",
        "\\toprule",
        "Backbone & Method & Natural CCG AUC$\\uparrow$ "
        "& Strict CCG AUC$\\uparrow$\\\\",
        "\\midrule",
    ]
    for backbone_index, backbone in enumerate(BACKBONES):
        if backbone_index:
            lines.append("\\midrule")
        for method_index, method in enumerate(METHODS):
            prefix = BACKBONE_NAMES[backbone] if method_index == 0 else ""
            values = result["results"][backbone][method]["aggregate"]
            lines.append(
                f"{prefix} & {METHOD_NAMES[method]} & "
                f"{values['natural']['latex']} & "
                f"{values['strict']['latex']}\\\\"
            )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    return "\n".join(lines)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-result", type=Path, default=DEFAULT_BASE_RESULT
    )
    parser.add_argument(
        "--full-roster-result", type=Path, default=DEFAULT_FULL_RESULT
    )
    parser.add_argument(
        "--base-per-pair", type=Path, default=DEFAULT_BASE_PAIRS
    )
    parser.add_argument(
        "--full-roster-per-pair", type=Path, default=DEFAULT_FULL_PAIRS
    )
    parser.add_argument(
        "--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT
    )
    args = parser.parse_args()

    base_path = args.base_result.resolve()
    full_path = args.full_roster_result.resolve()
    base_pairs_path = args.base_per_pair.resolve()
    full_pairs_path = args.full_roster_per_pair.resolve()
    output_root = args.output_root.resolve()
    base = read_json_object(base_path)
    full = read_json_object(full_path)
    provenance = validate_source_headers(
        base, full, base_path=base_path, full_path=full_path
    )
    base_closed = build_closed_vqamed_index(
        read_jsonl_objects(base_pairs_path),
        label="base_per_pair",
        required_methods=("base",),
        required_seeds=(43,),
    )
    full_closed = build_closed_vqamed_index(
        read_jsonl_objects(full_pairs_path),
        label="full_roster_per_pair",
        required_methods=FULL_METHODS,
        required_seeds=SEEDS,
    )
    provenance.update(
        {
            "base_per_pair": {
                "path": relative(base_pairs_path),
                "sha256": sha256(base_pairs_path),
            },
            "full_roster_per_pair": {
                "path": relative(full_pairs_path),
                "sha256": sha256(full_pairs_path),
            },
        }
    )
    results = aggregate(
        base,
        full,
        base_closed=base_closed,
        full_closed=full_closed,
    )
    output = {
        "schema": OUTPUT_SCHEMA,
        "status": "complete",
        "scope": (
            "available-domain macro over the three domains with frozen "
            "exact-question/different-gold CCG results; not a six-domain macro"
        ),
        "aggregation": {
            "per_seed": (
                "unweighted arithmetic mean over all three available domains"
            ),
            "across_seeds": (
                "mean and sample std over seeds [43,17,29]; Base is seed43 "
                "only with no std"
            ),
            "missing_domains": (
                "excluded from the denominator, never imputed as zero or 0.5"
            ),
        },
        "metrics": {
            "natural": (
                "CCG pair comparison on actor-decisive pairs "
                "(z_real=1 and z_hard=0)"
            ),
            "strict": (
                "Natural subset additionally requiring the same nonempty "
                "canonical predicted answer under real/hard-negative images"
            ),
        },
        "domains": [
            {
                "key": domain.key,
                "title": domain.title,
                "source_n": domain.source_n,
                "candidate_pairs": domain.candidate_pairs,
                "candidate_source_images": domain.candidate_source_images,
                "protocol": domain.protocol,
            }
            for domain in DOMAINS
        ],
        "missing_six_domain_datasets": list(MISSING_SIX_DOMAIN_DATASETS),
        "backbones": list(BACKBONES),
        "methods": list(METHODS),
        "seeds": {
            "base": [43],
            "multi_seed_methods": list(SEEDS),
        },
        "provenance": provenance,
        "results": results,
    }

    result_path = output_root / "result.json"
    table_path = output_root / "table_rows.tex"
    atomic_write_text(
        result_path,
        json.dumps(output, indent=2, sort_keys=True) + "\n",
    )
    atomic_write_text(table_path, render_table(output))
    print(
        json.dumps(
            {
                "schema": OUTPUT_SCHEMA,
                "status": "complete",
                "result": relative(result_path),
                "table": relative(table_path),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
