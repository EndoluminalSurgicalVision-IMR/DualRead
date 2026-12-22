#!/usr/bin/env python3
"""Draw standalone MedGemma SLAKE-test reliability diagrams.

This is the MedGemma companion to ``plot_submission_reliability_diagrams.py``.
It deliberately reuses the same drawing function, palette, 15-bin estimator,
full [0, 1] axes, and SVG/PDF export settings as the Qwen figures.

Scientific plotting contract
----------------------------
* SLAKE-test only.
* Fifteen equal-width bins; empty bins are omitted.
* No smoothing, interpolation, clipping, or bin merging.
* Multi-seed methods concatenate equal-size per-seed prediction arrays.
* QA identity is checked across seeds after deterministic sorting.
* Every source file and SHA256 is recorded in metadata.json.
* Missing preregistered methods/seeds are recorded rather than imputed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from plot_submission_reliability_diagrams import (  # noqa: E402
    DEEP,
    EXP,
    LAV,
    ROSE,
    STEEL,
    System,
    atomic_json,
    draw,
    reliability,
    sha256,
)


@dataclass(frozen=True)
class MedSource:
    seed: int | None
    paths: tuple[Path, ...]
    confidence_field: str
    correctness_field: str = "z"
    validity_field: str | None = None
    invalid_confidence: float = 0.5


@dataclass(frozen=True)
class MedSystem:
    slug: str
    title: str
    color: str
    sources: tuple[MedSource, ...]
    actor_scope: str
    expected_seeds: tuple[int, ...] = ()


def jsonl_paths(directory: Path) -> tuple[Path, ...]:
    paths = tuple(sorted(directory.glob("chunk_*.jsonl")))
    if not paths:
        raise FileNotFoundError(f"no chunk JSONL files in {directory}")
    return paths


def read_source(
    source: MedSource,
) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    parsed: list[dict] = []
    file_audits: list[dict] = []
    for path in source.paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        file_rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not file_rows:
            raise ValueError(f"empty prediction file: {path}")
        parsed.extend(file_rows)
        file_audits.append(
            {
                "path": str(path.resolve()),
                "sha256": sha256(path),
                "rows": len(file_rows),
            }
        )

    parsed.sort(key=lambda row: str(row["qa_id"]))
    qa_ids = [str(row["qa_id"]) for row in parsed]
    if len(qa_ids) != len(set(qa_ids)):
        raise ValueError(f"duplicate qa_id across source files for seed {source.seed}")

    confidence: list[float] = []
    correctness: list[int] = []
    invalid_count = 0
    for row in parsed:
        value = float(row[source.confidence_field])
        if source.validity_field is not None and not bool(row[source.validity_field]):
            value = source.invalid_confidence
            invalid_count += 1
        if not np.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(
                f"confidence outside [0,1]: seed={source.seed} "
                f"qa_id={row.get('qa_id')} value={value}"
            )
        label = int(row[source.correctness_field])
        if label not in (0, 1):
            raise ValueError(
                f"non-binary correctness: seed={source.seed} "
                f"qa_id={row.get('qa_id')} value={label}"
            )
        confidence.append(value)
        correctness.append(label)

    path_digest = hashlib.sha256()
    for audit in file_audits:
        path_digest.update(audit["path"].encode("utf-8"))
        path_digest.update(audit["sha256"].encode("ascii"))

    audit = {
        "seed": source.seed,
        "files": file_audits,
        "combined_manifest_sha256": path_digest.hexdigest(),
        "rows": len(parsed),
        "confidence_field": source.confidence_field,
        "correctness_field": source.correctness_field,
        "validity_field": source.validity_field,
        "invalid_confidence": (
            source.invalid_confidence if source.validity_field is not None else None
        ),
        "invalid_count": invalid_count,
    }
    return (
        np.asarray(confidence, dtype=np.float64),
        np.asarray(correctness, dtype=np.int64),
        qa_ids,
        audit,
    )


def pooled(
    system: MedSystem,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    confidence_parts: list[np.ndarray] = []
    correctness_parts: list[np.ndarray] = []
    source_audits: list[dict] = []
    reference_ids: list[str] | None = None
    reference_size: int | None = None
    for source in system.sources:
        confidence, correctness, qa_ids, audit = read_source(source)
        if reference_ids is None:
            reference_ids = qa_ids
            reference_size = confidence.size
        elif qa_ids != reference_ids:
            raise ValueError(
                f"QA identity mismatch across seeds for {system.slug}: seed {source.seed}"
            )
        if reference_size is not None and confidence.size != reference_size:
            raise ValueError(
                f"unequal seed weight for {system.slug}: "
                f"{confidence.size} versus {reference_size}"
            )
        confidence_parts.append(confidence)
        correctness_parts.append(correctness)
        source_audits.append(audit)
    return (
        np.concatenate(confidence_parts),
        np.concatenate(correctness_parts),
        source_audits,
    )


def rlvr_feature_source(seed: int) -> MedSource:
    run = {
        43: "medgemma_dualread_existing_rlvr_seed43_gpu23_v2",
        17: "medgemma_dualread_seed17_2gpu_prospective1",
        29: "medgemma_dualread_seed29_2gpu_prospective1",
    }[seed]
    base = EXP / "medgemma_probe/dualread_runs" / run / "features/slake_test"
    paths = jsonl_paths(base / "shard_00_of_02") + jsonl_paths(base / "shard_01_of_02")
    return MedSource(
        seed=seed,
        paths=paths,
        confidence_field="verbalized_confidence",
        validity_field="confidence_valid",
    )


def single(
    seed: int | None,
    path: Path,
    field: str,
    validity: str | None = None,
) -> MedSource:
    return MedSource(
        seed=seed,
        paths=(path,),
        confidence_field=field,
        validity_field=validity,
    )


def system_registry() -> tuple[MedSystem, ...]:
    med = EXP / "medgemma_probe"
    seeds = (43, 17, 29)
    dual_runs = {
        43: med / "dualread_runs/medgemma_dualread_existing_rlvr_seed43_gpu23_v2",
        17: med / "dualread_runs/medgemma_dualread_seed17_2gpu_prospective1",
        29: med / "dualread_runs/medgemma_dualread_seed29_2gpu_prospective1",
    }

    vl_candidates = {
        seed: med / f"trackb_eval/vl_calibration/seed{seed}/slake_test/predictions.jsonl"
        for seed in seeds
    }
    # MedGemma BICR completed after BASELINE_CCG_AUDIT_20260722.md was written
    # (three-seed run bicr_3seed_v1); same frozen-state readout and temperature
    # protocol as the Qwen BICR panel.
    bicr_sources = {
        seed: med / f"bicr_3seed_v1/seed{seed}/bicr/slake_test_predictions.jsonl"
        for seed in seeds
    }
    vl_available = tuple(seed for seed in seeds if vl_candidates[seed].is_file())

    return (
        MedSystem(
            slug="base",
            title="Base",
            color=STEEL,
            sources=(
                single(
                    None,
                    med / "eval/batch_8h/eval_base_medgemma.slake_test.preds.jsonl",
                    "conf",
                    "conf_valid",
                ),
            ),
            actor_scope="single frozen MedGemma base actor",
        ),
        MedSystem(
            slug="rlvr",
            title="RLVR",
            color="#9A9BC6",
            sources=tuple(rlvr_feature_source(seed) for seed in seeds),
            actor_scope="two-GPU MedGemma actor seeds 43/17/29 pooled equally",
            expected_seeds=seeds,
        ),
        MedSystem(
            slug="rlcr",
            title="RLCR",
            color=ROSE,
            sources=tuple(
                single(
                    seed,
                    med / f"rlcr_multiseed_eval/seed{seed}/slake_test_predictions.jsonl",
                    "conf",
                    "conf_valid",
                )
                for seed in seeds
            ),
            actor_scope="two-GPU MedGemma actor seeds 43/17/29 pooled equally",
            expected_seeds=seeds,
        ),
        MedSystem(
            slug="dcpo",
            title="DCPO",
            color="#7FA6C9",
            sources=tuple(
                single(
                    seed,
                    med / f"trackb_eval/dcpo/seed{seed}/slake_test/predictions.jsonl",
                    "c",
                    "conf_valid",
                )
                for seed in seeds
            ),
            actor_scope="two-GPU MedGemma actor seeds 43/17/29 pooled equally",
            expected_seeds=seeds,
        ),
        MedSystem(
            slug="vl_calibration",
            title="VL-Calibration",
            color="#D09B71",
            sources=tuple(
                single(
                    seed,
                    vl_candidates[seed],
                    "c",
                    "conf_valid",
                )
                for seed in vl_available
            ),
            actor_scope=(
                "formal two-GPU MedGemma seeds "
                + "/".join(str(seed) for seed in vl_available)
            ),
            expected_seeds=seeds,
        ),
        MedSystem(
            slug="bicr",
            title="BICR",
            color="#6FA8A1",
            sources=tuple(
                single(seed, bicr_sources[seed], "bicr_temperature_scaled")
                for seed in seeds
            ),
            actor_scope="same two-GPU MedGemma RLVR actor seeds 43/17/29 pooled equally",
            expected_seeds=seeds,
        ),
        MedSystem(
            slug="ptrue",
            title="P(True)",
            color="#C5A46D",
            sources=tuple(
                single(
                    seed,
                    med / f"ptrue_medgemma_seed{seed}_v1/slake_test_predictions.jsonl",
                    "p_true",
                    "valid",
                )
                for seed in seeds
            ),
            actor_scope="same two-GPU MedGemma RLVR actor seeds 43/17/29 pooled equally",
            expected_seeds=seeds,
        ),
        MedSystem(
            slug="p_visual",
            title="P-Visual",
            color=LAV,
            sources=tuple(
                single(
                    seed,
                    dual_runs[seed] / "dualread/slake_test/predictions.jsonl",
                    "p_visual",
                )
                for seed in seeds
            ),
            actor_scope="same two-GPU MedGemma RLVR actor seeds 43/17/29 pooled equally",
            expected_seeds=seeds,
        ),
        MedSystem(
            slug="dualread",
            title="DualRead (Ours)",
            color=DEEP,
            sources=tuple(
                single(
                    seed,
                    dual_runs[seed] / "dualread/slake_test/predictions.jsonl",
                    "dualread",
                )
                for seed in seeds
            ),
            actor_scope="same two-GPU MedGemma RLVR actor seeds 43/17/29 pooled equally",
            expected_seeds=seeds,
        ),
    )


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "figures/reliability/medgemma_individual_full_range",
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    audits: dict[str, dict] = {}
    for system in system_registry():
        if not system.sources:
            raise RuntimeError(f"no materialized source for {system.slug}")
        confidence, correctness, sources = pooled(system)
        bins, ece = reliability(confidence, correctness, n_bins=15)
        output = args.output_dir / f"reliability_{system.slug}"
        draw(
            System(
                slug=system.slug,
                title=system.title,
                color=system.color,
                sources=(),
                actor_scope=system.actor_scope,
            ),
            bins,
            ece,
            int(confidence.size),
            output,
        )
        available_seeds = [source["seed"] for source in sources if source["seed"] is not None]
        missing_seeds = [
            seed for seed in system.expected_seeds if seed not in available_seeds
        ]
        audits[system.slug] = {
            "title": system.title,
            "actor_scope": system.actor_scope,
            "dataset": "SLAKE-test",
            "expected_seeds": list(system.expected_seeds),
            "available_seeds": available_seeds,
            "missing_seeds": missing_seeds,
            "pooling": (
                "concatenate equal-size per-seed arrays"
                if len(sources) > 1
                else "single actor"
            ),
            "n": int(confidence.size),
            "accuracy": float(correctness.mean()),
            "mean_confidence": float(confidence.mean()),
            "ece15_equal_width_pooled": ece,
            "occupied_bins": len(bins),
            "bins": bins,
            "sources": sources,
            "outputs": {
                "svg": str(output.with_suffix(".svg").resolve()),
                "pdf": str(output.with_suffix(".pdf").resolve()),
            },
        }
        coverage = (
            f" missing_seeds={missing_seeds}" if missing_seeds else ""
        )
        print(
            f"{system.slug:15s} n={confidence.size:4d} occupied={len(bins):2d} "
            f"ECE-15={ece:.4f}{coverage}"
        )

    metadata = {
        "schema": "standalone_medgemma_reliability_diagrams_v1",
        "model_family": "MedGemma",
        "dataset": "SLAKE-test",
        "axis_range": [0.0, 1.0],
        "binning": "15 equal-width bins; occupied bins plotted at empirical mean confidence",
        "empty_bins": "omitted",
        "smoothing": "none",
        "systems": audits,
    }
    atomic_json(args.output_dir / "metadata.json", metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
