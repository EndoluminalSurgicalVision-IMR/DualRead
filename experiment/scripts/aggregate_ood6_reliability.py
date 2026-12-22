#!/usr/bin/env python3
"""Aggregate the fixed six-domain OOD reliability matrix.

This script is the single source of truth for the ``O.O.D. Averaged`` Acc. and
AUROC cells in the merged main table.  Its aggregation order is deliberate:

1. compute one metric per domain and actor seed;
2. take an *unweighted* macro average over the six domains for that seed;
3. report the mean and sample standard deviation over seeds 43/17/29.

Base is the frozen zero-shot actor and therefore uses seed 43 only, with no
standard deviation.  P(True), self-probing, prompt ensemble, SAPLMA, BICR, and
DualRead reuse the frozen RLVR answers, so their accuracy is read from RLVR
rather than recomputed from a confidence-probe file.

The established policy/hidden-reader paths and grading are imported from
``ood_reliability_metrics.py``.  New prompted/SAPLMA probe files are read
only from ``ood6_reliability_probes_v1``.  The sole exception is VQA-RAD, whose
formal 600-example probes predate that directory and are explicitly mapped
below.  There is intentionally no fallback to the legacy choice-hidden
OmniMedVQA/ReXVQA runs.

Only accuracy and AUROC are handled here.  In particular, this script neither
loads nor computes CCG scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics as st
import sys
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiment"
NV = EXP / "artifacts/natural_visual_verifier"
DEFAULT_PROBE_ROOT = NV / "ood6_reliability_probes_v1"
DEFAULT_OUTPUT_ROOT = NV / "ood6_reliability_macro_v1"

SEEDS = (43, 17, 29)
BACKBONES = ("qwen", "medgemma")
BACKBONE_NAMES = {
    "qwen": "Qwen3VL-2B",
    "medgemma": "MedGemma1.5-4B",
}


@dataclass(frozen=True)
class DomainSpec:
    key: str
    title: str
    metrics_slug: str
    split: str
    expected_n: int
    probe_subdir: str | None
    probe_source_n: int
    expected_manifest: Path
    expected_feature_root: Path | None
    expected_feature_tag: str | None


DOMAINS = (
    DomainSpec(
        key="vqa_rad_600",
        title="VQA-RAD",
        metrics_slug="vqa_rad",
        split="overall",
        expected_n=600,
        probe_subdir=None,
        probe_source_n=600,
        expected_manifest=EXP / "manifests/vqa_rad_600.jsonl",
        expected_feature_root=None,
        expected_feature_tag=None,
    ),
    DomainSpec(
        key="pathvqa_1000",
        title="PathVQA",
        metrics_slug="pathvqa",
        split="overall",
        expected_n=1000,
        probe_subdir="pathvqa_1000",
        probe_source_n=1000,
        expected_manifest=EXP / "manifests/pathvqa_1000.jsonl",
        expected_feature_root=NV / "pathvqa_v1",
        expected_feature_tag="main",
    ),
    DomainSpec(
        key="pmcvqa_mc_text_1000",
        title="PMC-VQA (option-visible)",
        metrics_slug="pmcvqa",
        split="overall",
        expected_n=1000,
        probe_subdir="pmcvqa_mc_text_1000",
        probe_source_n=1000,
        expected_manifest=EXP / "manifests/pmcvqa_mc_text_1000.jsonl",
        expected_feature_root=NV / "option_visible_pmcvqa_mc_text_v1",
        expected_feature_tag="factual",
    ),
    DomainSpec(
        key="omnimedvqa_mc_text_920",
        title="OmniMedVQA (option-visible)",
        metrics_slug="omnimedvqa",
        split="overall",
        expected_n=920,
        probe_subdir="omnimedvqa_mc_text_920",
        probe_source_n=920,
        expected_manifest=EXP / "manifests/omnimedvqa_mc_text_920.jsonl",
        expected_feature_root=NV / "option_visible_omnimedvqa_mc_text_v1",
        expected_feature_tag="factual",
    ),
    DomainSpec(
        key="rexvqa_mc_text_1000",
        title="ReXVQA (option-visible)",
        metrics_slug="rexvqa",
        split="overall",
        expected_n=1000,
        probe_subdir="rexvqa_mc_text_1000",
        probe_source_n=1000,
        expected_manifest=EXP / "manifests/rexvqa_mc_text_1000.jsonl",
        expected_feature_root=NV / "option_visible_rexvqa_mc_text_v1",
        expected_feature_tag="factual",
    ),
    DomainSpec(
        key="vqamed2019_closed_64",
        title="VQA-Med 2019 (closed)",
        metrics_slug="vqamed2019",
        split="closed",
        expected_n=64,
        probe_subdir="vqamed2019_full496",
        probe_source_n=496,
        expected_manifest=ROOT
        / "data/VQA-Med-2019/annotations/test_vqarad_dedup.jsonl",
        expected_feature_root=NV / "vqamed2019_v1",
        expected_feature_tag="main",
    ),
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
CORE_METHODS = {
    "base",
    "rlcr",
    "dcpo",
    "vl_calibration",
    "rlvr",
    "bicr",
    "dualread",
}
PROBE_METHODS = {
    "p_true",
    "self_probing",
    "prompt_ensemble",
    "saplma",
}
SHARED_ACTOR_METHODS = {
    "rlvr",
    "p_true",
    "self_probing",
    "prompt_ensemble",
    "saplma",
    "bicr",
    "dualread",
}

# These are the only cells this aggregator is allowed to backfill in the
# insertable merged main/CCG table fragment.  Accuracy remains the shared RLVR block;
# both OOD CCG columns live outside this block and are preserved verbatim.
MERGED_TABLE_AUROC_TARGETS = (
    ("qwen", "p_true", "oodQwenPTrueAUROC"),
    ("qwen", "self_probing", "oodQwenSelfProbingAUROC"),
    ("qwen", "prompt_ensemble", "oodQwenPromptEnsembleAUROC"),
    ("qwen", "saplma", "oodQwenSAPLMAAUROC"),
    ("medgemma", "p_true", "oodMedPTrueAUROC"),
    ("medgemma", "self_probing", "oodMedSelfProbingAUROC"),
    ("medgemma", "prompt_ensemble", "oodMedPromptEnsembleAUROC"),
    ("medgemma", "saplma", "oodMedSAPLMAAUROC"),
)
MERGED_TABLE_BEST_AUROC_COMMANDS = {
    "oodQwenSAPLMAAUROC",
    "oodMedSAPLMAAUROC",
}
MERGED_TABLE_BLOCK_BEGIN = "% OOD6-AUROC-AUTOFILL-BEGIN"
MERGED_TABLE_BLOCK_END = "% OOD6-AUROC-AUTOFILL-END"


@dataclass(frozen=True)
class Series:
    qa_ids: tuple[str, ...]
    confidence: np.ndarray
    correctness: np.ndarray
    source: dict[str, Any]


class PendingInput(RuntimeError):
    """An expected result is absent or incomplete, rather than substitutable."""

    def __init__(self, reason: str, paths: Iterable[Path] = ()) -> None:
        super().__init__(reason)
        self.reason = reason
        self.paths = tuple(paths)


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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise PendingInput("missing result file", (path,))
    if path.stat().st_size == 0:
        raise PendingInput("empty result file", (path,))
    rows: list[dict[str, Any]] = []
    try:
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"line {line_number} is not a JSON object")
                rows.append(row)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
        raise PendingInput(f"invalid JSONL: {error}", (path,)) from error
    if not rows:
        raise PendingInput("result file contains no rows", (path,))
    return rows


@lru_cache(maxsize=None)
def manifest_qa_ids(path: Path) -> frozenset[str]:
    rows = read_jsonl(path)
    qa_ids = [str(row["qa_id"]) for row in rows]
    if len(qa_ids) != len(set(qa_ids)):
        raise PendingInput("manifest contains duplicate qa_id", (path,))
    return frozenset(qa_ids)


def import_metrics_module():
    sys.path.insert(0, str(EXP))
    sys.path.insert(0, str(ROOT))
    from scripts import ood_reliability_metrics as ood

    return ood


def checked_metrics_datasets(ood) -> dict[str, Any]:
    configured = {dataset.slug: dataset for dataset in ood.DATASETS}
    checked: dict[str, Any] = {}
    for spec in DOMAINS:
        if spec.metrics_slug not in configured:
            raise RuntimeError(
                f"{spec.metrics_slug!r} is absent from "
                "ood_reliability_metrics.DATASETS"
            )
        dataset = configured[spec.metrics_slug]
        actual_manifest = None if dataset.manifest is None else dataset.manifest.resolve()
        if actual_manifest != spec.expected_manifest.resolve():
            raise RuntimeError(
                f"metrics manifest drift for {spec.key}: "
                f"{actual_manifest} != {spec.expected_manifest.resolve()}"
            )
        actual_root = None if dataset.root is None else dataset.root.resolve()
        expected_root = (
            None
            if spec.expected_feature_root is None
            else spec.expected_feature_root.resolve()
        )
        if actual_root != expected_root or dataset.tag != spec.expected_feature_tag:
            raise RuntimeError(
                f"metrics source drift for {spec.key}: "
                f"root/tag={actual_root}/{dataset.tag!r}, expected "
                f"{expected_root}/{spec.expected_feature_tag!r}"
            )
        answer_types = ood.answer_type_index(dataset)
        observed_n = (
            len(answer_types)
            if spec.split == "overall"
            else sum(value == spec.split for value in answer_types.values())
        )
        if observed_n != spec.expected_n:
            raise RuntimeError(
                f"manifest count drift for {spec.key}: "
                f"{observed_n} != {spec.expected_n}"
            )
        checked[spec.key] = dataset
    return checked


def curve_to_seed_series(curve, spec: DomainSpec) -> dict[int, Series]:
    source_count = len(curve.sources)
    per_seed_n = len(curve.qa_ids)
    if per_seed_n != spec.expected_n:
        raise ValueError(
            f"{spec.key}/{curve.slug}: {per_seed_n} rows, "
            f"expected {spec.expected_n}"
        )
    if len(set(curve.qa_ids)) != per_seed_n:
        raise ValueError(f"{spec.key}/{curve.slug}: duplicate QA ids")
    expected_total = source_count * per_seed_n
    if curve.confidence.size != expected_total:
        raise ValueError(
            f"{spec.key}/{curve.slug}: confidence size "
            f"{curve.confidence.size} != {expected_total}"
        )
    if curve.correctness.size != expected_total:
        raise ValueError(
            f"{spec.key}/{curve.slug}: correctness size "
            f"{curve.correctness.size} != {expected_total}"
        )
    confidence = curve.confidence.reshape(source_count, per_seed_n)
    correctness = curve.correctness.reshape(source_count, per_seed_n)
    by_seed: dict[int, Series] = {}
    for index, source in enumerate(curve.sources):
        seed = source.get("seed")
        if seed is None:
            raise ValueError(f"{spec.key}/{curve.slug}: source has no seed")
        seed = int(seed)
        if seed in by_seed:
            raise ValueError(f"{spec.key}/{curve.slug}: duplicate seed {seed}")
        by_seed[seed] = Series(
            qa_ids=tuple(str(value) for value in curve.qa_ids),
            confidence=np.asarray(confidence[index], dtype=np.float64),
            correctness=np.asarray(correctness[index], dtype=np.int64),
            source={"loader": "ood_reliability_metrics.py", **source},
        )
    expected_seeds = {43} if curve.slug == "base" else set(SEEDS)
    if set(by_seed) != expected_seeds:
        raise ValueError(
            f"{spec.key}/{curve.slug}: seeds {sorted(by_seed)} != "
            f"{sorted(expected_seeds)}"
        )
    return by_seed


def load_core_domain(
    ood,
    dataset,
    spec: DomainSpec,
    backbone: str,
) -> dict[str, dict[int, Series]]:
    curves = ood.curves_for(dataset, backbone)
    if spec.split != "overall":
        answer_types = ood.answer_type_index(dataset)
        curves = tuple(
            ood.subset_curve(curve, answer_types, spec.split) for curve in curves
        )
    by_slug = {curve.slug: curve for curve in curves}
    missing = sorted(CORE_METHODS - set(by_slug))
    if missing:
        raise ValueError(f"{spec.key}/{backbone}: missing metrics curves {missing}")
    loaded = {
        method: curve_to_seed_series(by_slug[method], spec)
        for method in CORE_METHODS
    }
    rlvr = loaded["rlvr"]
    for method in ("bicr", "dualread"):
        for seed in SEEDS:
            candidate = loaded[method][seed]
            actor = rlvr[seed]
            if candidate.qa_ids != actor.qa_ids:
                raise ValueError(
                    f"{spec.key}/{backbone}/{method}/seed{seed}: "
                    "QA order differs from RLVR"
                )
            if not np.array_equal(candidate.correctness, actor.correctness):
                raise ValueError(
                    f"{spec.key}/{backbone}/{method}/seed{seed}: "
                    "correctness differs from RLVR"
                )
    return loaded


def formal_vqarad_path(method: str, backbone: str, seed: int) -> Path:
    if method == "p_true":
        if backbone == "qwen":
            return NV / f"ptrue_seed{seed}_v1/vqa_rad_600_predictions.jsonl"
        return (
            EXP
            / f"medgemma_probe/ptrue_medgemma_seed{seed}_v1/"
            "vqa_rad_600_predictions.jsonl"
        )
    if method in ("self_probing", "prompt_ensemble"):
        return (
            NV
            / f"prompted_baselines_v1/{backbone}/seed{seed}/"
            "vqa_rad_600/predictions.jsonl"
        )
    if method == "saplma":
        return NV / "saplma_states_v1/probe_result.json"
    raise ValueError(method)


def new_probe_path(
    probe_root: Path,
    spec: DomainSpec,
    method: str,
    backbone: str,
    seed: int,
) -> Path:
    if spec.probe_subdir is None:
        raise ValueError(f"{spec.key} has no new-probe subdirectory")
    filename = {
        "p_true": "ptrue.jsonl",
        "self_probing": "prompted.jsonl",
        "prompt_ensemble": "prompted.jsonl",
        "saplma": "saplma.jsonl",
    }[method]
    return probe_root / spec.probe_subdir / backbone / f"seed{seed}" / filename


def probe_path(
    probe_root: Path,
    spec: DomainSpec,
    method: str,
    backbone: str,
    seed: int,
) -> Path:
    if spec.key == "vqa_rad_600":
        return formal_vqarad_path(method, backbone, seed)
    return new_probe_path(probe_root, spec, method, backbone, seed)


def load_formal_saplma_vqarad(
    path: Path,
    backbone: str,
    seed: int,
) -> tuple[float, dict[str, Any]]:
    if not path.is_file():
        raise PendingInput("missing formal SAPLMA summary", (path,))
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") != "saplma_probe_v1":
            raise ValueError(f"unexpected schema {payload.get('schema')!r}")
        value = float(
            payload["per_seed"][backbone][str(seed)]["splits"]["vqa_rad_600"][
                "auroc"
            ]
        )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise PendingInput(f"invalid formal SAPLMA summary: {error}", (path,)) from error
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise PendingInput(
            f"formal SAPLMA AUROC outside [0,1]: {value}", (path,)
        )
    return value, {
        "path": relative(path),
        "sha256": sha256(path),
        "schema": "saplma_probe_v1",
        "field": f"per_seed.{backbone}.{seed}.splits.vqa_rad_600.auroc",
        "note": "formal precomputed per-seed metric; no OOD refit",
    }


def probe_fields(method: str) -> tuple[str, str | None, bool]:
    return {
        "p_true": ("p_true", "valid", True),
        "self_probing": ("self_probing", "self_probing_valid", True),
        "prompt_ensemble": (
            "prompt_ensemble",
            "prompt_ensemble_valid",
            True,
        ),
        "saplma": ("saplma", None, False),
    }[method]


def load_probe_series(
    path: Path,
    spec: DomainSpec,
    method: str,
    actor: Series,
) -> Series:
    rows = read_jsonl(path)
    if len(rows) != spec.probe_source_n:
        raise PendingInput(
            f"row count {len(rows)} != expected {spec.probe_source_n}",
            (path,),
        )
    indexed: dict[str, dict[str, Any]] = {}
    for row_index, row in enumerate(rows):
        if "qa_id" not in row:
            raise PendingInput(f"row {row_index} has no qa_id", (path,))
        qa_id = str(row["qa_id"])
        if qa_id in indexed:
            raise PendingInput(f"duplicate qa_id {qa_id!r}", (path,))
        indexed[qa_id] = row
    expected_source_ids = manifest_qa_ids(spec.expected_manifest)
    if set(indexed) != expected_source_ids:
        missing_manifest = sorted(expected_source_ids - set(indexed))
        extra_manifest = sorted(set(indexed) - expected_source_ids)
        raise PendingInput(
            "probe/manifest QA mismatch: "
            f"missing={missing_manifest[:3]} extra={extra_manifest[:3]}",
            (path, spec.expected_manifest),
        )
    missing = [qa_id for qa_id in actor.qa_ids if qa_id not in indexed]
    if missing:
        raise PendingInput(
            f"{len(missing)} actor QA ids absent; first={missing[:3]}",
            (path,),
        )
    # All non-VQA-Med sources must be exactly the actor evaluation set.
    if spec.probe_source_n == spec.expected_n:
        extra = sorted(set(indexed) - set(actor.qa_ids))
        if extra:
            raise PendingInput(
                f"{len(extra)} unexpected QA ids; first={extra[:3]}",
                (path,),
            )

    score_field, validity_field, require_z = probe_fields(method)
    confidence: list[float] = []
    invalid = 0
    for position, qa_id in enumerate(actor.qa_ids):
        row = indexed[qa_id]
        if require_z:
            if "z" not in row:
                raise PendingInput(f"{qa_id}: missing z", (path,))
            try:
                row_z = int(row["z"])
            except (TypeError, ValueError) as error:
                raise PendingInput(f"{qa_id}: invalid z={row['z']!r}", (path,)) from error
            if row_z != int(actor.correctness[position]):
                raise PendingInput(
                    f"{qa_id}: z={row_z} differs from RLVR "
                    f"z={int(actor.correctness[position])}",
                    (path,),
                )
        if validity_field is not None:
            if validity_field not in row:
                raise PendingInput(
                    f"{qa_id}: missing {validity_field}", (path,)
                )
            valid = bool(row[validity_field])
        else:
            valid = True
        if not valid:
            value = 0.5
            invalid += 1
        else:
            if score_field not in row:
                raise PendingInput(f"{qa_id}: missing {score_field}", (path,))
            try:
                value = float(row[score_field])
            except (TypeError, ValueError) as error:
                raise PendingInput(
                    f"{qa_id}: invalid {score_field}={row[score_field]!r}",
                    (path,),
                ) from error
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise PendingInput(
                f"{qa_id}: {score_field} outside [0,1]: {value}",
                (path,),
            )
        confidence.append(value)
    return Series(
        qa_ids=actor.qa_ids,
        confidence=np.asarray(confidence, dtype=np.float64),
        correctness=actor.correctness.copy(),
        source={
            "path": relative(path),
            "sha256": sha256(path),
            "rows_in_file": len(rows),
            "rows_selected": len(actor.qa_ids),
            "selection": (
                "answer_type=closed via the metrics manifest"
                if spec.split == "closed"
                else "all rows"
            ),
            "confidence_field": score_field,
            "validity_field": validity_field,
            "invalid_imputed_to_0.5": invalid,
            "shared_correctness_from": "RLVR",
        },
    )


def metric_values(ood, series: Series) -> tuple[float, float]:
    if series.confidence.shape != series.correctness.shape:
        raise ValueError("confidence/correctness shape mismatch")
    accuracy = float(series.correctness.mean())
    auroc = ood.M.auroc(series.confidence, series.correctness)
    if auroc is None:
        raise ValueError("AUROC undefined because correctness has one class")
    return accuracy, float(auroc)


def pending_record(
    *,
    domain: DomainSpec,
    backbone: str,
    method: str,
    seed: int,
    error: BaseException,
) -> dict[str, Any]:
    if isinstance(error, PendingInput):
        reason = error.reason
        paths = [relative(path) for path in error.paths]
    else:
        reason = f"{type(error).__name__}: {error}"
        paths = []
    return {
        "domain": domain.key,
        "backbone": backbone,
        "method": method,
        "seed": seed,
        "reason": reason,
        "paths": paths,
    }


def macro(values: dict[str, float]) -> float | None:
    if set(values) != {domain.key for domain in DOMAINS}:
        return None
    return float(st.mean(values.values()))


def latex_number(value: float) -> str:
    return f"{value:.3f}".removeprefix("0")


def metric_summary(
    values: dict[int, float],
    expected_seeds: tuple[int, ...],
) -> dict[str, Any]:
    missing_seeds = [seed for seed in expected_seeds if seed not in values]
    if missing_seeds:
        return {
            "status": "pending",
            "mean": None,
            "std_sample": None,
            "seeds": sorted(values),
            "missing_seeds": missing_seeds,
            "latex": "--",
        }
    ordered = [float(values[seed]) for seed in expected_seeds]
    mean = float(st.mean(ordered))
    standard_deviation = (
        None if len(ordered) == 1 else float(st.stdev(ordered))
    )
    cell = latex_number(mean)
    if standard_deviation is not None:
        cell = (
            f"${cell}_{{\\pm{latex_number(standard_deviation)}}}$"
        )
    else:
        cell = f"${cell}$"
    return {
        "status": "available",
        "mean": mean,
        "std_sample": standard_deviation,
        "seeds": list(expected_seeds),
        "missing_seeds": [],
        "latex": cell,
    }


def expected_probe_inventory(probe_root: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for spec in DOMAINS:
        for backbone in BACKBONES:
            for seed in SEEDS:
                # self_probing and prompt_ensemble deliberately share one file.
                for method in ("p_true", "self_probing", "saplma"):
                    path = probe_path(probe_root, spec, method, backbone, seed)
                    entries.append(
                        {
                            "path": relative(path),
                            "exists": path.is_file() and path.stat().st_size > 0,
                            "domain": spec.key,
                            "backbone": backbone,
                            "seed": seed,
                            "serves_methods": sorted(
                                candidate
                                for candidate in PROBE_METHODS
                                if probe_path(
                                    probe_root,
                                    spec,
                                    candidate,
                                    backbone,
                                    seed,
                                )
                                == path
                            ),
                        }
                    )
    entries.sort(key=lambda item: item["path"])
    return entries


def aggregate(probe_root: Path, backbones: tuple[str, ...]) -> dict[str, Any]:
    ood = import_metrics_module()
    datasets = checked_metrics_datasets(ood)
    core: dict[str, dict[str, dict[str, dict[int, Series]]]] = {}
    core_errors: list[dict[str, Any]] = []
    for backbone in backbones:
        core[backbone] = {}
        for spec in DOMAINS:
            try:
                core[backbone][spec.key] = load_core_domain(
                    ood, datasets[spec.key], spec, backbone
                )
            except Exception as error:  # recorded per cell below
                core[backbone][spec.key] = {}
                core_errors.append(
                    {
                        "domain": spec.key,
                        "backbone": backbone,
                        "reason": f"{type(error).__name__}: {error}",
                    }
                )

    results: dict[str, Any] = {}
    all_pending: list[dict[str, Any]] = []
    for backbone in backbones:
        results[backbone] = {}
        for method in METHODS:
            expected_seeds = (43,) if method == "base" else SEEDS
            per_seed: dict[str, Any] = {}
            accuracy_macros: dict[int, float] = {}
            auroc_macros: dict[int, float] = {}
            method_pending: list[dict[str, Any]] = []
            for seed in expected_seeds:
                domain_accuracy: dict[str, float] = {}
                domain_auroc: dict[str, float] = {}
                domain_rows: dict[str, Any] = {}
                for spec in DOMAINS:
                    domain_core = core[backbone].get(spec.key, {})
                    accuracy_series = (
                        domain_core.get("rlvr", {}).get(seed)
                        if method in SHARED_ACTOR_METHODS
                        else domain_core.get(method, {}).get(seed)
                    )
                    if accuracy_series is None:
                        error = PendingInput(
                            "authoritative metrics source unavailable for accuracy"
                        )
                        record = pending_record(
                            domain=spec,
                            backbone=backbone,
                            method=method,
                            seed=seed,
                            error=error,
                        )
                        method_pending.append(record)
                        all_pending.append(record)
                        accuracy = None
                    else:
                        accuracy = float(accuracy_series.correctness.mean())
                        domain_accuracy[spec.key] = accuracy

                    auroc_value: float | None = None
                    source: dict[str, Any] | None = None
                    try:
                        if method in CORE_METHODS:
                            confidence_series = (
                                domain_core.get(method, {}).get(seed)
                            )
                            if confidence_series is None:
                                raise PendingInput(
                                    "authoritative metrics source unavailable for AUROC"
                                )
                            _, auroc_value = metric_values(
                                ood, confidence_series
                            )
                            source = confidence_series.source
                        elif (
                            method == "saplma"
                            and spec.key == "vqa_rad_600"
                        ):
                            auroc_value, source = load_formal_saplma_vqarad(
                                formal_vqarad_path(method, backbone, seed),
                                backbone,
                                seed,
                            )
                        else:
                            if accuracy_series is None:
                                raise PendingInput(
                                    "RLVR actor reference unavailable; "
                                    "probe cannot be identity-checked"
                                )
                            path = probe_path(
                                probe_root, spec, method, backbone, seed
                            )
                            probe_series = load_probe_series(
                                path, spec, method, accuracy_series
                            )
                            _, auroc_value = metric_values(ood, probe_series)
                            source = probe_series.source
                    except Exception as error:
                        record = pending_record(
                            domain=spec,
                            backbone=backbone,
                            method=method,
                            seed=seed,
                            error=error,
                        )
                        method_pending.append(record)
                        all_pending.append(record)
                    if auroc_value is not None:
                        domain_auroc[spec.key] = auroc_value

                    domain_rows[spec.key] = {
                        "title": spec.title,
                        "n": spec.expected_n,
                        "accuracy": accuracy,
                        "auroc": auroc_value,
                        "source": source,
                    }
                accuracy_macro = macro(domain_accuracy)
                auroc_macro = macro(domain_auroc)
                if accuracy_macro is not None:
                    accuracy_macros[seed] = accuracy_macro
                if auroc_macro is not None:
                    auroc_macros[seed] = auroc_macro
                per_seed[str(seed)] = {
                    "status": (
                        "available"
                        if accuracy_macro is not None and auroc_macro is not None
                        else "partial"
                        if accuracy_macro is not None or auroc_macro is not None
                        else "pending"
                    ),
                    "domain_macro": {
                        "accuracy": accuracy_macro,
                        "auroc": auroc_macro,
                    },
                    "domains": domain_rows,
                }

            accuracy_summary = metric_summary(
                accuracy_macros, expected_seeds
            )
            auroc_summary = metric_summary(auroc_macros, expected_seeds)
            status = (
                "available"
                if accuracy_summary["status"] == "available"
                and auroc_summary["status"] == "available"
                else "partial"
                if accuracy_summary["status"] == "available"
                or auroc_summary["status"] == "available"
                else "pending"
            )
            results[backbone][method] = {
                "name": METHOD_NAMES[method],
                "status": status,
                "shared_rlvr_accuracy": method in SHARED_ACTOR_METHODS,
                "per_seed": per_seed,
                "aggregate": {
                    "accuracy": accuracy_summary,
                    "auroc": auroc_summary,
                },
                "pending": method_pending,
            }

    return {
        "schema": "ood6_domain_macro_reliability_v1",
        "metrics": ["accuracy", "auroc"],
        "ccg": {
            "status": "intentionally_not_computed",
            "reason": "CCG is outside this reliability aggregator",
        },
        "aggregation": {
            "per_seed": "unweighted arithmetic mean over all six domains",
            "across_seeds": (
                "mean and sample std over seeds [43,17,29]; "
                "Base is seed43 only with no std"
            ),
            "partial_domains": (
                "never averaged; a seed macro is pending unless all six "
                "domain metrics are available"
            ),
        },
        "domains": [
            {
                "key": spec.key,
                "title": spec.title,
                "n": spec.expected_n,
                "split": spec.split,
                "manifest": relative(spec.expected_manifest),
                "probe_subdir": spec.probe_subdir,
                "probe_source_n": spec.probe_source_n,
            }
            for spec in DOMAINS
        ],
        "n_total": sum(spec.expected_n for spec in DOMAINS),
        "seeds": list(SEEDS),
        "backbones": list(backbones),
        "probe_root": relative(probe_root),
        "shared_rlvr_accuracy_methods": sorted(SHARED_ACTOR_METHODS),
        "core_load_errors": core_errors,
        "results": results,
        "pending": all_pending,
    }


def latex_fragment(payload: dict[str, Any]) -> str:
    lines = [
        "% Generated by experiment/scripts/aggregate_ood6_reliability.py",
        "% Domain-macro over six domains (n_total=4584); no CCG is computed.",
        r"\begin{tabular}{@{}llcc@{}}",
        r"\toprule",
        (
            r"Backbone & Method & "
            r"Acc.$\uparrow$ & AUROC$\uparrow$\\"
        ),
        r"\midrule",
    ]
    for backbone_index, backbone in enumerate(payload["backbones"]):
        for method_index, method in enumerate(METHODS):
            row = payload["results"][backbone][method]
            backbone_cell = (
                BACKBONE_NAMES[backbone] if method_index == 0 else ""
            )
            acc = row["aggregate"]["accuracy"]["latex"]
            auroc = row["aggregate"]["auroc"]["latex"]
            lines.append(
                f"{backbone_cell} & {METHOD_NAMES[method]} & "
                f"{acc} & {auroc}\\\\"
            )
        if backbone_index + 1 < len(payload["backbones"]):
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def merged_table_metric_latex(summary: dict[str, Any]) -> str:
    """Render one available multi-seed AUROC in the merged table's notation."""

    if summary.get("status") != "available":
        raise ValueError("cannot render a pending merged-table AUROC")
    mean = summary.get("mean")
    std_sample = summary.get("std_sample")
    if mean is None or std_sample is None:
        raise ValueError("merged-table AUROC must have a mean and sample std")
    return (
        rf"\mergedms{{{latex_number(float(mean))}}}"
        rf"{{{latex_number(float(std_sample))}}}"
    )


def merged_table_backfill_plan(payload: dict[str, Any]) -> dict[str, Any]:
    """Build an all-or-nothing plan for the eight generated OOD AUROC cells."""

    cells: dict[str, str] = {}
    pending: list[dict[str, Any]] = []
    results = payload.get("results", {})
    for backbone, method, command in MERGED_TABLE_AUROC_TARGETS:
        row = results.get(backbone, {}).get(method)
        if row is None:
            pending.append(
                {
                    "backbone": backbone,
                    "method": method,
                    "reason": "backbone/method was not aggregated",
                    "missing_seeds": list(SEEDS),
                    "pending_inputs": [],
                }
            )
            continue
        summary = row["aggregate"]["auroc"]
        if summary.get("status") != "available":
            pending.append(
                {
                    "backbone": backbone,
                    "method": method,
                    "reason": "six-domain AUROC is incomplete",
                    "missing_seeds": summary.get("missing_seeds", []),
                    "pending_inputs": row.get("pending", []),
                }
            )
            continue
        cells[command] = merged_table_metric_latex(summary)
    return {
        "status": "ready" if not pending else "pending",
        "all_or_nothing": True,
        "target_metric": "six-domain domain-macro AUROC",
        "target_count": len(MERGED_TABLE_AUROC_TARGETS),
        "available_count": len(cells),
        "cells": cells,
        "pending": pending,
        "ood_ccg_policy": "outside the AUROC block and preserved verbatim",
    }


def merged_table_autofill_block(cells: dict[str, str]) -> str:
    expected = {target[2] for target in MERGED_TABLE_AUROC_TARGETS}
    if set(cells) != expected:
        raise ValueError(
            "refusing partial merged-table block: "
            f"available={sorted(cells)}, expected={sorted(expected)}"
        )
    lines = [
        MERGED_TABLE_BLOCK_BEGIN,
        (
            "% Managed by aggregate_ood6_reliability.py; only the eight "
            "six-domain AUROC cells below are generated."
        ),
        (
            "% OOD Natural/Strict CCG cells are outside this block and "
            "are preserved verbatim."
        ),
    ]
    for _, _, command in MERGED_TABLE_AUROC_TARGETS:
        cell = cells[command]
        if command in MERGED_TABLE_BEST_AUROC_COMMANDS:
            cell = cell.replace(r"\mergedms", r"\mergedbest", 1)
        lines.append(rf"\newcommand{{\{command}}}{{{cell}}}")
    lines.append(MERGED_TABLE_BLOCK_END)
    return "\n".join(lines)


def merged_table_block_bounds(text: str) -> tuple[int, int]:
    if text.count(MERGED_TABLE_BLOCK_BEGIN) != 1:
        raise ValueError(
            f"expected one {MERGED_TABLE_BLOCK_BEGIN!r} marker"
        )
    if text.count(MERGED_TABLE_BLOCK_END) != 1:
        raise ValueError(
            f"expected one {MERGED_TABLE_BLOCK_END!r} marker"
        )
    start = text.index(MERGED_TABLE_BLOCK_BEGIN)
    end = text.index(MERGED_TABLE_BLOCK_END, start)
    end += len(MERGED_TABLE_BLOCK_END)
    return start, end


def validate_merged_table_contract(path: Path, text: str) -> None:
    """Ensure a scoped update cannot alter accuracy or either OOD CCG cell."""

    if path.name == "exp.tex":
        raise ValueError("refusing to inspect or update exp.tex")
    start, end = merged_table_block_bounds(text)
    block = text[start:end]
    for _, _, command in MERGED_TABLE_AUROC_TARGETS:
        definition = rf"\newcommand{{\{command}}}"
        if block.count(definition) != 1:
            raise ValueError(
                f"autofill block must define \\{command} exactly once"
            )
        if text.count(rf"\{command}") != 2:
            raise ValueError(
                f"expected one definition and one table use of \\{command}"
            )
        # The command must occupy the OOD AUROC cell and be followed by two
        # explicit, non-empty OOD CCG cells in the same row.  Their contents
        # are deliberately outside the managed AUROC block.
        ccg_guard = re.compile(
            rf"&\s*\\{re.escape(command)}\s*&\s*[^&\n]+\s*&\s*[^&\n]+\s*\\\\"
        )
        if ccg_guard.search(text) is None:
            raise ValueError(
                f"\\{command} is not followed by two explicit OOD CCG cells"
            )


def update_merged_table_atomic(
    payload: dict[str, Any],
    table_path: Path,
) -> dict[str, Any]:
    """Atomically replace only the marked AUROC macro block."""

    plan = merged_table_backfill_plan(payload)
    if plan["status"] != "ready":
        raise PendingInput("the eight merged-table OOD AUROC cells are incomplete")
    table_path = table_path.resolve()
    if not table_path.is_file():
        raise ValueError(f"merged table does not exist: {table_path}")
    old_text = table_path.read_text(encoding="utf-8")
    validate_merged_table_contract(table_path, old_text)
    start, end = merged_table_block_bounds(old_text)
    new_text = (
        old_text[:start]
        + merged_table_autofill_block(plan["cells"])
        + old_text[end:]
    )
    validate_merged_table_contract(table_path, new_text)
    old_hash = hashlib.sha256(old_text.encode("utf-8")).hexdigest()
    new_hash = hashlib.sha256(new_text.encode("utf-8")).hexdigest()
    if old_text == new_text:
        return {
            "path": relative(table_path),
            "changed": False,
            "sha256_before": old_hash,
            "sha256_after": new_hash,
        }

    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=table_path.parent,
            prefix=f".{table_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(new_text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, table_path.stat().st_mode & 0o7777)
        if table_path.read_text(encoding="utf-8") != old_text:
            raise ValueError(
                "merged table changed during backfill; refusing to overwrite"
            )
        os.replace(temporary, table_path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return {
        "path": relative(table_path),
        "changed": True,
        "sha256_before": old_hash,
        "sha256_after": new_hash,
    }


def inventory_payload(
    probe_root: Path,
    backbones: tuple[str, ...],
) -> dict[str, Any]:
    inventory = [
        entry
        for entry in expected_probe_inventory(probe_root)
        if entry["backbone"] in backbones
    ]
    return {
        "schema": "ood6_domain_macro_reliability_inventory_v1",
        "mode": "inventory_only",
        "note": (
            "File-existence smoke test only; run without --inventory-only "
            "to validate identities and compute metrics"
        ),
        "metrics": ["accuracy", "auroc"],
        "ccg": {"status": "intentionally_not_computed"},
        "n_total": sum(spec.expected_n for spec in DOMAINS),
        "probe_root": relative(probe_root),
        "backbones": list(backbones),
        "expected_files": inventory,
        "available_files": sum(item["exists"] for item in inventory),
        "pending_files": [
            item["path"] for item in inventory if not item["exists"]
        ],
    }


def write_outputs(
    payload: dict[str, Any],
    output_json: Path,
    output_tex: Path,
) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_tex.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if payload["schema"] == "ood6_domain_macro_reliability_v1":
        tex = latex_fragment(payload)
    else:
        tex = (
            "% Inventory-only smoke test: no metrics were computed.\n"
            "% Run aggregate_ood6_reliability.py without --inventory-only.\n"
        )
    output_tex.write_text(tex, encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate fixed OOD6 domain-macro accuracy and AUROC."
    )
    parser.add_argument(
        "--probe-root",
        type=Path,
        default=DEFAULT_PROBE_ROOT,
        help="root containing the five new option-visible/full-manifest probes",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT / "result.json",
    )
    parser.add_argument(
        "--output-tex",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT / "table_rows.tex",
    )
    parser.add_argument(
        "--backbones",
        nargs="+",
        choices=BACKBONES,
        default=list(BACKBONES),
    )
    parser.add_argument(
        "--inventory-only",
        action="store_true",
        help="check the exact expected file inventory without loading models/results",
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="exit with status 2 after writing outputs if any metric is pending",
    )
    parser.add_argument(
        "--merged-table",
        type=Path,
        help=(
            "validate the marked OOD-AUROC cells in this merged table; "
            "checking is read-only unless --write-merged-table is also set"
        ),
    )
    parser.add_argument(
        "--write-merged-table",
        action="store_true",
        help=(
            "atomically backfill --merged-table, but only when all eight "
            "prompted/SAPLMA OOD AUROCs are available"
        ),
    )
    args = parser.parse_args(argv)
    if args.write_merged_table and args.merged_table is None:
        parser.error("--write-merged-table requires --merged-table")
    if args.inventory_only and args.merged_table is not None:
        parser.error("--merged-table is unavailable with --inventory-only")
    backbones = tuple(dict.fromkeys(args.backbones))
    probe_root = args.probe_root.resolve()
    if args.inventory_only:
        payload = inventory_payload(probe_root, backbones)
    else:
        payload = aggregate(probe_root, backbones)
    write_outputs(payload, args.output_json, args.output_tex)
    merged_table_report: dict[str, Any] | None = None
    merged_table_write_blocked = False
    if args.merged_table is not None:
        merged_table_path = args.merged_table.resolve()
        try:
            if not merged_table_path.is_file():
                raise ValueError(
                    f"merged table does not exist: {merged_table_path}"
                )
            validate_merged_table_contract(
                merged_table_path,
                merged_table_path.read_text(encoding="utf-8"),
            )
            plan = merged_table_backfill_plan(payload)
            merged_table_report = {
                "path": relative(merged_table_path),
                "status": plan["status"],
                "available_count": plan["available_count"],
                "target_count": plan["target_count"],
                "requested_write": args.write_merged_table,
                "written": False,
                "pending_targets": [
                    {
                        "backbone": item["backbone"],
                        "method": item["method"],
                        "missing_seeds": item["missing_seeds"],
                        "pending_input_count": len(item["pending_inputs"]),
                    }
                    for item in plan["pending"]
                ],
                "ood_ccg_policy": plan["ood_ccg_policy"],
            }
            if args.write_merged_table:
                if plan["status"] != "ready":
                    merged_table_write_blocked = True
                else:
                    update = update_merged_table_atomic(
                        payload, merged_table_path
                    )
                    merged_table_report["written"] = update["changed"]
                    merged_table_report["update"] = update
        except (OSError, UnicodeError, ValueError) as error:
            merged_table_report = {
                "path": relative(merged_table_path),
                "status": "invalid",
                "requested_write": args.write_merged_table,
                "written": False,
                "error": f"{type(error).__name__}: {error}",
            }
            merged_table_write_blocked = args.write_merged_table
    command_summary = {
        "schema": payload["schema"],
        "output_json": relative(args.output_json),
        "output_tex": relative(args.output_tex),
        "n_total": payload["n_total"],
        "pending": (
            len(payload.get("pending", []))
            if not args.inventory_only
            else len(payload["pending_files"])
        ),
    }
    if merged_table_report is not None:
        command_summary["merged_table"] = merged_table_report
    print(
        json.dumps(command_summary, indent=2, sort_keys=True)
    )
    if merged_table_write_blocked:
        return 2
    if args.require_complete:
        incomplete = (
            bool(payload.get("pending"))
            if not args.inventory_only
            else bool(payload["pending_files"])
        )
        if incomplete:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
