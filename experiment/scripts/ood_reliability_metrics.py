#!/usr/bin/env python3
"""Per-domain OOD reliability metrics: the loader and metric layer for the OOD tables.

This module owns the frozen OOD dataset registry (``DATASETS``), the prediction and
feature loaders, the seed-pooling rules, and the per-domain Acc / AUROC / ECE-15
computation.  ``aggregate_ood6_reliability.py`` and ``analyze_ood_ccg.py`` import it,
so it is the single definition of which files each domain is read from and how they
are graded.  Changing it changes the OOD table.

For PathVQA and the option-visible factual evaluations, RLVR is read from the
same feature pass used by BICR, P-Visual, and DualRead.  This keeps those four
curves on identical frozen-actor answers.  Heads and temperatures are the
SLAKE-fitted versions and are transferred without OOD refitting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics as st
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiment"
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(ROOT))

from reliability_common import atomic_json, reliability  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402


SEEDS = (43, 17, 29)


@dataclass(frozen=True)
class Dataset:
    slug: str
    title: str
    kind: str
    root: Path | None = None
    tag: str | None = None
    manifest: Path | None = None


@dataclass(frozen=True)
class Curve:
    slug: str
    title: str
    color: str
    confidence: np.ndarray
    correctness: np.ndarray
    qa_ids: tuple[str, ...]
    sources: tuple[dict, ...]
    actor_scope: str


DATASETS = (
    Dataset(
        "vqa_rad",
        "VQA-RAD",
        "vqa_rad",
        manifest=EXP / "manifests/vqa_rad_600.jsonl",
    ),
    Dataset(
        "vqamed2019",
        "VQA-Med 2019",
        "standard",
        EXP / "artifacts/natural_visual_verifier/vqamed2019_v1",
        "main",
        ROOT / "data/VQA-Med-2019/annotations/test_vqarad_dedup.jsonl",
    ),
    Dataset(
        "omnimedvqa",
        "OmniMedVQA (factual)",
        "standard",
        EXP / "artifacts/natural_visual_verifier/option_visible_omnimedvqa_mc_text_v1",
        "factual",
        EXP / "manifests/omnimedvqa_mc_text_920.jsonl",
    ),
    Dataset(
        "pathvqa",
        "PathVQA",
        "standard",
        EXP / "artifacts/natural_visual_verifier/pathvqa_v1",
        "main",
        EXP / "manifests/pathvqa_1000.jsonl",
    ),
    Dataset(
        "pmcvqa",
        "PMC-VQA (factual)",
        "standard",
        EXP / "artifacts/natural_visual_verifier/option_visible_pmcvqa_mc_text_v1",
        "factual",
        EXP / "manifests/pmcvqa_mc_text_1000.jsonl",
    ),
    Dataset(
        "rexvqa",
        "ReXVQA (factual)",
        "standard",
        EXP / "artifacts/natural_visual_verifier/option_visible_rexvqa_mc_text_v1",
        "factual",
        EXP / "manifests/rexvqa_mc_text_1000.jsonl",
    ),
)


# Per-method label and a stable colour hint, kept so downstream figure code (not part
# of this repository) can render these series consistently.
STYLE = {
    "base": ("Base", "#7884B4"),
    "rlvr": ("RLVR", "#9A9BC6"),
    "rlcr": ("RLCR", "#F0C0CC"),
    "dcpo": ("DCPO", "#7FA6C9"),
    "vl_calibration": ("VL-Calibration", "#D09B71"),
    "bicr": ("BICR", "#6FA8A1"),
    "p_visual": ("P-Visual", "#B4C0E4"),
    "dualread": ("DualRead (Ours)", "#484878"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict]:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    parsed = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    parsed.sort(key=lambda row: str(row["qa_id"]))
    qa_ids = [str(row["qa_id"]) for row in parsed]
    if not parsed:
        raise ValueError(f"empty prediction file: {path}")
    if len(qa_ids) != len(set(qa_ids)):
        raise ValueError(f"duplicate qa_id in {path}")
    return parsed


def arrays_from_rows(
    parsed: list[dict],
    confidence_field: str,
    *,
    correctness_field: str = "z",
    validity_field: str | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], int]:
    confidence: list[float] = []
    correctness: list[int] = []
    qa_ids: list[str] = []
    invalid = 0
    for row in parsed:
        valid = validity_field is None or bool(row.get(validity_field, False))
        if valid:
            value = float(row[confidence_field])
        else:
            value = 0.5
            invalid += 1
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(
                f"confidence outside [0,1]: qa_id={row.get('qa_id')} value={value}"
            )
        label = int(row[correctness_field])
        if label not in (0, 1):
            raise ValueError(
                f"non-binary correctness: qa_id={row.get('qa_id')} value={label}"
            )
        confidence.append(value)
        correctness.append(label)
        qa_ids.append(str(row["qa_id"]))
    return (
        np.asarray(confidence, dtype=np.float64),
        np.asarray(correctness, dtype=np.int64),
        tuple(qa_ids),
        invalid,
    )


def file_part(
    path: Path,
    confidence_field: str,
    *,
    seed: int | None,
    validity_field: str | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], dict]:
    parsed = read_rows(path)
    confidence, correctness, qa_ids, invalid = arrays_from_rows(
        parsed,
        confidence_field,
        validity_field=validity_field,
    )
    audit = {
        "seed": seed,
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "rows": len(parsed),
        "confidence_field": confidence_field,
        "correctness_field": "z",
        "validity_field": validity_field,
        "invalid_imputed_to_0.5": invalid,
    }
    return confidence, correctness, qa_ids, audit


def feature_part(
    feature_root: Path,
    confidence_field: str,
    *,
    seed: int,
    reference_rows: list[dict] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], dict]:
    parsed = reference_rows
    if parsed is None:
        parsed = []
        paths = sorted(feature_root.glob("shard_*_of_*/chunk_*.jsonl"))
        if not paths:
            raise FileNotFoundError(f"no feature metadata under {feature_root}")
        for path in paths:
            parsed.extend(
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        parsed.sort(key=lambda row: str(row["qa_id"]))
    confidence, correctness, qa_ids, invalid = arrays_from_rows(
        parsed,
        confidence_field,
        validity_field="confidence_valid",
    )
    metadata_paths = sorted(feature_root.glob("shard_*_of_*/chunk_*.jsonl"))
    audit = {
        "seed": seed,
        "feature_root": str(feature_root.resolve()),
        "metadata_files": len(metadata_paths),
        "metadata_manifest_sha256": combined_sha256(metadata_paths),
        "rows": len(parsed),
        "confidence_field": confidence_field,
        "correctness_field": "z",
        "validity_field": "confidence_valid",
        "invalid_imputed_to_0.5": invalid,
    }
    return confidence, correctness, qa_ids, audit


def combined_sha256(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.resolve()).encode("utf-8"))
        digest.update(sha256(path).encode("ascii"))
    return digest.hexdigest()


def pool(
    slug: str,
    parts: list[tuple[np.ndarray, np.ndarray, tuple[str, ...], dict]],
    actor_scope: str,
) -> Curve:
    if not parts:
        raise ValueError(f"no parts for {slug}")
    reference_ids = parts[0][2]
    reference_size = len(reference_ids)
    for confidence, correctness, qa_ids, audit in parts:
        if qa_ids != reference_ids:
            raise ValueError(
                f"QA identity/order mismatch for {slug}, source={audit}"
            )
        if len(confidence) != reference_size or len(correctness) != reference_size:
            raise ValueError(f"unequal pooled seed size for {slug}")
    title, color = STYLE[slug]
    return Curve(
        slug=slug,
        title=title,
        color=color,
        confidence=np.concatenate([part[0] for part in parts]),
        correctness=np.concatenate([part[1] for part in parts]),
        qa_ids=reference_ids,
        sources=tuple(part[3] for part in parts),
        actor_scope=actor_scope,
    )


def standard_hidden_scores(
    dataset: Dataset,
    backbone: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict], Path]:
    """Return BICR, P-Visual, DualRead, metadata, and feature root."""
    if dataset.root is None or dataset.tag is None:
        raise ValueError(dataset)
    from scripts import score_omnimedvqa as score

    score.ROOT = dataset.root
    feature_root = dataset.root / backbone / dataset.tag / f"seed{seed}/dualread"
    metadata = score.cache_rows(backbone, dataset.tag, seed)
    if not metadata:
        raise FileNotFoundError(f"feature metadata missing: {feature_root}")

    bicr = score.pik_scores(backbone, dataset.tag, seed)
    if bicr is None:
        raise FileNotFoundError(
            f"BICR features/checkpoint missing: {dataset.slug}/{backbone}/seed{seed}"
        )

    if backbone == "medgemma":
        from dualread_portable import load_dualread
        from medgemma_probe.fit_eval_dualread_medgemma import load_features

        bundle = (
            EXP
            / "artifacts/natural_visual_verifier/two_branch_no_decoder_stats_v1"
            / f"medgemma/seed{seed}/dualread_actor_specific.pt"
        )
        model, _ = load_dualread(bundle, map_location="cpu")
        if model.config.include_decoder_stats:
            raise RuntimeError(f"decoder-statistics model is not allowed: {bundle}")
        batch, feature_meta = load_features(feature_root)
        scores = model.predict(batch, device="cpu")
        p_visual = np.asarray(scores["p_visual"], dtype=np.float64)
        dualread = np.asarray(scores["dualread"], dtype=np.float64)
        z = np.asarray([row["z"] for row in feature_meta], dtype=np.int64)
    else:
        import torch
        from scripts import train_eval_natural_visual_verifier as natural
        from scripts.eval_locked_natural_visual_verifier import model_from_state

        formal = (
            EXP
            / "artifacts/natural_visual_verifier/two_branch_no_decoder_stats_v1"
            / f"qwen/seed{seed}/formal"
        )
        standard = np.load(formal / "standardization.npz")
        checkpoint = torch.load(
            formal / "natural_visual_verifier.pt",
            map_location="cpu",
            weights_only=False,
        )
        if checkpoint.get("stats") is not None:
            raise RuntimeError(f"decoder-statistics model is not allowed: {formal}")
        features, feature_meta = natural.load_features(feature_root)
        state_x = natural.transform(
            features["answer_close"],
            standard["base_mean"],
            standard["base_scale"],
        )
        evid_x = natural.transform(
            natural.raw_visual_block(features, np.arange(len(feature_meta))),
            standard["visual_mean"],
            standard["visual_scale"],
        )
        logits = natural.predict(
            model_from_state(checkpoint["base"], "cpu"), state_x, "cpu"
        )
        logits += natural.predict(
            model_from_state(checkpoint["visual"], "cpu"), evid_x, "cpu"
        )
        temperature = float(
            checkpoint["temperatures"]["p_visual"]["temperature"]
        )
        p_visual = natural.sigmoid(logits / temperature).astype(np.float64)
        pik = score.pik_scores(backbone, dataset.tag, seed, arm="pik")
        if pik is None:
            raise FileNotFoundError(
                f"PIK features/checkpoint missing: {dataset.slug}/{backbone}/seed{seed}"
            )
        eps = 1e-6
        logit = lambda values: np.log(  # noqa: E731
            np.clip(values, eps, 1.0 - eps)
            / (1.0 - np.clip(values, eps, 1.0 - eps))
        )
        dualread = 1.0 / (
            1.0 + np.exp(-(0.5 * logit(pik) + 0.5 * logit(p_visual)))
        )
        z = features["z"].astype(np.int64)

    feature_ids = tuple(str(row["qa_id"]) for row in feature_meta)
    metadata_ids = tuple(str(row["qa_id"]) for row in metadata)
    if feature_ids != metadata_ids:
        raise ValueError(
            f"hidden-score metadata mismatch: {dataset.slug}/{backbone}/seed{seed}"
        )
    metadata_z = np.asarray([row["z"] for row in metadata], dtype=np.int64)
    if not np.array_equal(z, metadata_z):
        raise ValueError(
            f"hidden-score correctness mismatch: {dataset.slug}/{backbone}/seed{seed}"
        )
    if not (len(bicr) == len(p_visual) == len(dualread) == len(z)):
        raise ValueError(
            f"hidden-score length mismatch: {dataset.slug}/{backbone}/seed{seed}"
        )
    return bicr, p_visual, dualread, metadata, feature_root


def standard_curves(dataset: Dataset, backbone: str) -> tuple[Curve, ...]:
    if dataset.root is None or dataset.tag is None:
        raise ValueError(dataset)
    root = dataset.root / backbone / dataset.tag
    curves: list[Curve] = []

    curves.append(
        pool(
            "base",
            [
                file_part(
                    root / "base/seed43/predictions.jsonl",
                    "c",
                    seed=43,
                    validity_field="conf_valid",
                )
            ],
            f"single frozen {backbone} base actor",
        )
    )

    hidden = {}
    for seed in SEEDS:
        hidden[seed] = standard_hidden_scores(dataset, backbone, seed)

    rlvr_parts = []
    bicr_parts = []
    p_visual_parts = []
    dualread_parts = []
    for seed in SEEDS:
        bicr, p_visual, dualread, metadata, feature_root = hidden[seed]
        rlvr_parts.append(
            feature_part(
                feature_root,
                "verbalized_confidence",
                seed=seed,
                reference_rows=metadata,
            )
        )
        ids = tuple(str(row["qa_id"]) for row in metadata)
        z = np.asarray([row["z"] for row in metadata], dtype=np.int64)
        feature_files = sorted(feature_root.glob("shard_*_of_*/chunk_*.jsonl"))
        feature_audit = {
            "seed": seed,
            "feature_root": str(feature_root.resolve()),
            "metadata_files": len(feature_files),
            "metadata_manifest_sha256": combined_sha256(feature_files),
            "rows": len(metadata),
            "correctness_field": "z",
            "ood_refit": False,
        }
        bicr_parts.append(
            (
                np.asarray(bicr, dtype=np.float64),
                z,
                ids,
                {**feature_audit, "confidence_field": "transferred BICR head"},
            )
        )
        p_visual_parts.append(
            (
                np.asarray(p_visual, dtype=np.float64),
                z,
                ids,
                {**feature_audit, "confidence_field": "transferred P-Visual head"},
            )
        )
        dualread_parts.append(
            (
                np.asarray(dualread, dtype=np.float64),
                z,
                ids,
                {**feature_audit, "confidence_field": "transferred DualRead fusion"},
            )
        )

    shared_scope = (
        f"same frozen {backbone} RLVR actor seeds 43/17/29; "
        "identical feature-pass answers"
    )
    curves.append(pool("rlvr", rlvr_parts, shared_scope))
    for slug in ("rlcr", "dcpo", "vl_calibration"):
        curves.append(
            pool(
                slug,
                [
                    file_part(
                        root / f"{slug}/seed{seed}/predictions.jsonl",
                        "c",
                        seed=seed,
                        validity_field="conf_valid",
                    )
                    for seed in SEEDS
                ],
                f"{backbone} {slug} actor seeds 43/17/29 pooled equally",
            )
        )
    curves.extend(
        [
            pool("bicr", bicr_parts, shared_scope),
            pool("p_visual", p_visual_parts, shared_scope),
            pool("dualread", dualread_parts, shared_scope),
        ]
    )
    return tuple(curves)


def qwen_vqarad_curves() -> tuple[Curve, ...]:
    nv = EXP / "artifacts/natural_visual_verifier"
    raw = EXP / "raw_predictions"
    no_stats = nv / "two_branch_no_decoder_stats_v1/qwen"
    final = {
        seed: no_stats / f"seed{seed}/final/vqa_rad_600/predictions.jsonl"
        for seed in SEEDS
    }
    dual = {
        seed: no_stats / f"seed{seed}/dual/vqa_rad_600_predictions.jsonl"
        for seed in SEEDS
    }
    bicr = {
        43: nv / "bicr_baseline_v1/bicr/vqa_rad_600_predictions.jsonl",
        17: nv / "bicr_baseline_seed17_v1/bicr/vqa_rad_600_predictions.jsonl",
        29: nv / "bicr_baseline_seed29_v1/bicr/vqa_rad_600_predictions.jsonl",
    }
    rlcr = {
        43: raw / "final_locked/rlcr_s117_vqa_rad_600.jsonl",
        17: raw / "rlcr_exact4_same_seed/seed17/rlcr_s117_vqa_rad_600.jsonl",
        29: raw / "rlcr_exact4_same_seed/seed29/rlcr_s117_vqa_rad_600.jsonl",
    }
    trackb = nv / "qwen_trackb_reliability_v1"

    shared_scope = (
        "same frozen Qwen RLVR actor seeds 43/17/29; "
        "identical no-decoder-stat feature-pass answers"
    )
    return (
        pool(
            "base",
            [
                file_part(
                    EXP
                    / "medgemma_probe/eval/batch_8h/"
                    "eval_base_qwen.vqa_rad_600.preds.jsonl",
                    "conf",
                    seed=43,
                    validity_field="conf_valid",
                )
            ],
            "single frozen Qwen base actor",
        ),
        pool(
            "rlvr",
            [
                file_part(final[seed], "rlvr_verbalized", seed=seed)
                for seed in SEEDS
            ],
            shared_scope,
        ),
        pool(
            "rlcr",
            [
                file_part(
                    rlcr[seed],
                    "c",
                    seed=seed,
                    validity_field="format_valid",
                )
                for seed in SEEDS
            ],
            "Qwen RLCR actor seeds 43/17/29 pooled equally",
        ),
        pool(
            "dcpo",
            [
                file_part(
                    trackb / f"dcpo/seed{seed}/vqa_rad_600/predictions.jsonl",
                    "c",
                    seed=seed,
                    validity_field="conf_valid",
                )
                for seed in SEEDS
            ],
            "Qwen DCPO actor seeds 43/17/29 pooled equally",
        ),
        pool(
            "vl_calibration",
            [
                file_part(
                    trackb
                    / f"vl_calibration/seed{seed}/vqa_rad_600/predictions.jsonl",
                    "c",
                    seed=seed,
                    validity_field="conf_valid",
                )
                for seed in SEEDS
            ],
            "Qwen VL-Calibration actor seeds 43/17/29 pooled equally",
        ),
        pool(
            "bicr",
            [
                file_part(
                    bicr[seed],
                    "bicr_temperature_scaled",
                    seed=seed,
                )
                for seed in SEEDS
            ],
            shared_scope,
        ),
        pool(
            "p_visual",
            [
                file_part(final[seed], "p_visual", seed=seed)
                for seed in SEEDS
            ],
            shared_scope,
        ),
        pool(
            "dualread",
            [
                file_part(dual[seed], "dual_state", seed=seed)
                for seed in SEEDS
            ],
            shared_scope,
        ),
    )


def medgemma_rlvr_feature_root(seed: int) -> Path:
    run = {
        43: "medgemma_dualread_existing_rlvr_seed43_gpu23_v2",
        17: "medgemma_dualread_seed17_2gpu_prospective1",
        29: "medgemma_dualread_seed29_2gpu_prospective1",
    }[seed]
    return (
        EXP
        / "medgemma_probe/dualread_runs"
        / run
        / "features/vqa_rad_600"
    )


def medgemma_vqarad_curves() -> tuple[Curve, ...]:
    med = EXP / "medgemma_probe"
    no_stats = (
        EXP
        / "artifacts/natural_visual_verifier/two_branch_no_decoder_stats_v1/medgemma"
    )
    hidden = {
        seed: no_stats / f"seed{seed}/vqa_rad_600/predictions.jsonl"
        for seed in SEEDS
    }
    shared_scope = (
        "same frozen MedGemma RLVR actor seeds 43/17/29; "
        "identical no-decoder-stat feature-pass answers"
    )

    rlvr_parts = [
        feature_part(
            medgemma_rlvr_feature_root(seed),
            "verbalized_confidence",
            seed=seed,
        )
        for seed in SEEDS
    ]
    hidden_parts = {
        field: [
            file_part(hidden[seed], field, seed=seed)
            for seed in SEEDS
        ]
        for field in ("p_visual", "dualread")
    }
    for seed_index, seed in enumerate(SEEDS):
        if rlvr_parts[seed_index][2] != hidden_parts["dualread"][seed_index][2]:
            raise ValueError(f"MedGemma VQA-RAD QA mismatch for seed {seed}")
        if not np.array_equal(
            rlvr_parts[seed_index][1],
            hidden_parts["dualread"][seed_index][1],
        ):
            raise ValueError(f"MedGemma VQA-RAD correctness mismatch for seed {seed}")

    return (
        pool(
            "base",
            [
                file_part(
                    med / "eval/batch_8h/eval_base_medgemma.vqa_rad_600.preds.jsonl",
                    "conf",
                    seed=43,
                    validity_field="conf_valid",
                )
            ],
            "single frozen MedGemma base actor",
        ),
        pool("rlvr", rlvr_parts, shared_scope),
        pool(
            "rlcr",
            [
                file_part(
                    med / f"rlcr_multiseed_eval/seed{seed}/vqa_rad_600_predictions.jsonl",
                    "conf",
                    seed=seed,
                    validity_field="conf_valid",
                )
                for seed in SEEDS
            ],
            "MedGemma RLCR actor seeds 43/17/29 pooled equally",
        ),
        pool(
            "dcpo",
            [
                file_part(
                    med / f"trackb_eval/dcpo/seed{seed}/vqa_rad_600/predictions.jsonl",
                    "c",
                    seed=seed,
                    validity_field="conf_valid",
                )
                for seed in SEEDS
            ],
            "MedGemma DCPO actor seeds 43/17/29 pooled equally",
        ),
        pool(
            "vl_calibration",
            [
                file_part(
                    med
                    / f"trackb_eval/vl_calibration/seed{seed}/"
                    "vqa_rad_600/predictions.jsonl",
                    "c",
                    seed=seed,
                    validity_field="conf_valid",
                )
                for seed in SEEDS
            ],
            "MedGemma VL-Calibration actor seeds 43/17/29 pooled equally",
        ),
        pool(
            "bicr",
            [
                file_part(
                    med
                    / f"bicr_3seed_v1/seed{seed}/bicr/"
                    "vqa_rad_600_predictions.jsonl",
                    "bicr_temperature_scaled",
                    seed=seed,
                )
                for seed in SEEDS
            ],
            shared_scope,
        ),
        pool("p_visual", hidden_parts["p_visual"], shared_scope),
        pool("dualread", hidden_parts["dualread"], shared_scope),
    )


def curves_for(dataset: Dataset, backbone: str) -> tuple[Curve, ...]:
    if dataset.kind == "standard":
        return standard_curves(dataset, backbone)
    if dataset.slug == "vqa_rad" and backbone == "qwen":
        return qwen_vqarad_curves()
    if dataset.slug == "vqa_rad" and backbone == "medgemma":
        return medgemma_vqarad_curves()
    raise ValueError((dataset, backbone))


def answer_type_index(dataset: Dataset) -> dict[str, str]:
    if dataset.manifest is None:
        raise ValueError(f"no answer-type manifest configured for {dataset.slug}")
    parsed = read_rows(dataset.manifest)
    index = {
        str(row["qa_id"]): str(row.get("answer_type", "")).strip().lower()
        for row in parsed
    }
    unexpected = sorted(set(index.values()) - {"open", "closed"})
    if unexpected:
        raise ValueError(
            f"unexpected answer_type values in {dataset.manifest}: {unexpected}"
        )
    return index


def subset_curve(
    curve: Curve,
    answer_types: dict[str, str],
    split: str,
) -> Curve:
    if split == "overall":
        return curve
    missing = [qa_id for qa_id in curve.qa_ids if qa_id not in answer_types]
    if missing:
        raise ValueError(
            f"{len(missing)} QA ids missing from answer-type index for {curve.slug}: "
            f"{missing[:3]}"
        )
    keep = np.asarray(
        [answer_types[qa_id] == split for qa_id in curve.qa_ids],
        dtype=bool,
    )
    source_count = len(curve.sources)
    per_source = len(curve.qa_ids)
    if curve.confidence.size != source_count * per_source:
        raise ValueError(
            f"cannot split pooled curve {curve.slug}: "
            f"{curve.confidence.size} != {source_count} * {per_source}"
        )
    confidence = curve.confidence.reshape(source_count, per_source)[:, keep]
    correctness = curve.correctness.reshape(source_count, per_source)[:, keep]
    return Curve(
        slug=curve.slug,
        title=curve.title,
        color=curve.color,
        confidence=confidence.reshape(-1),
        correctness=correctness.reshape(-1),
        qa_ids=tuple(
            qa_id for qa_id, selected in zip(curve.qa_ids, keep) if selected
        ),
        sources=curve.sources,
        actor_scope=f"{curve.actor_scope}; {split}-answer subset",
    )


def per_seed_metrics(curve: Curve) -> dict:
    source_count = len(curve.sources)
    per_source = len(curve.qa_ids)
    confidence = curve.confidence.reshape(source_count, per_source)
    correctness = curve.correctness.reshape(source_count, per_source)
    per_seed: list[dict] = []
    for index, source in enumerate(curve.sources):
        c = confidence[index]
        z = correctness[index]
        auroc = M.auroc(c, z)
        per_seed.append(
            {
                "seed": source.get("seed"),
                "n": int(per_source),
                "accuracy": float(z.mean()),
                "auroc": None if auroc is None else float(auroc),
                "ece15": float(M.ece_10(c, z, n_bins=15)),
                "brier": float(M.brier(c, z)),
            }
        )

    aggregate = {}
    for metric in ("accuracy", "auroc", "ece15", "brier"):
        values = [
            float(row[metric])
            for row in per_seed
            if row[metric] is not None
        ]
        aggregate[metric] = {
            "mean": st.mean(values) if values else None,
            "std": st.stdev(values) if len(values) > 1 else 0.0,
            "n_defined": len(values),
            "n_undefined": len(per_seed) - len(values),
        }
    return {
        "per_seed_n": per_source,
        "seeds": per_seed,
        "aggregate": aggregate,
    }


def metric_cell(summary: dict, metric: str) -> str:
    row = summary["aggregate"][metric]
    if row["mean"] is None:
        return "--"
    if len(summary["seeds"]) == 1:
        return f"{row['mean']:.3f}"
    return f"${row['mean']:.3f}_{{\\pm.{int(round(row['std'] * 1000)):03d}}}$"


def write_vqamed_closed_table(output_root: Path, metrics: dict) -> None:
    methods = (
        ("base", "Base"),
        ("rlvr", "GRPO"),
        ("rlcr", "RLCR"),
        ("dcpo", "DCPO"),
        ("vl_calibration", "VL-Cal."),
        ("bicr", "BICR"),
        ("p_visual", "P-Visual"),
        ("dualread", r"\textbf{DualRead}"),
    )
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r" & Acc.$\uparrow$ & AUROC$\uparrow$ & ECE$_{15}\downarrow$ & Brier$\downarrow$\\",
        r"\midrule",
    ]
    for backbone, heading in (
        ("qwen", "Qwen3VL-2B"),
        ("medgemma", "MedGemma1.5-4B"),
    ):
        lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{heading}}}}}\\")
        for slug, label in methods:
            summary = metrics[backbone][slug]
            cells = [
                metric_cell(summary, metric)
                for metric in ("accuracy", "auroc", "ece15", "brier")
            ]
            lines.append(f"{label} & " + " & ".join(cells) + r"\\")
        if backbone == "qwen":
            lines.append(r"\addlinespace[2pt]")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption{Diagnostic reliability on the VQA-Med 2019 closed-answer "
                r"subset ($n{=}64$; mean$_{\pm\mathrm{std}}$). Heads and temperatures "
                r"are transferred without OOD refitting.}"
            ),
            r"\label{tab:vqamed2019_closed}",
            r"\end{table}",
        ]
    )
    (output_root / "vqamed2019" / "closed_table.tex").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "figures/reliability/ood_individual_full_range",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=[dataset.slug for dataset in DATASETS],
        default=[dataset.slug for dataset in DATASETS],
    )
    parser.add_argument(
        "--backbones",
        nargs="+",
        choices=("qwen", "medgemma"),
        default=("qwen", "medgemma"),
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("overall", "open", "closed"),
        default=("overall", "open", "closed"),
        help=(
            "overall keeps the original diagrams; open/closed filter by the "
            "dataset's semantic answer_type annotation"
        ),
    )
    args = parser.parse_args(argv)

    selected = [dataset for dataset in DATASETS if dataset.slug in args.datasets]
    index: dict[str, dict] = {}
    vqamed_closed_metrics: dict[str, dict] = {}
    for dataset in selected:
        index[dataset.slug] = {}
        answer_types = answer_type_index(dataset)
        split_counts = {
            split: sum(value == split for value in answer_types.values())
            for split in ("open", "closed")
        }
        for backbone in args.backbones:
            original_curves = curves_for(dataset, backbone)
            backbone_index = {
                "title": dataset.title,
                "answer_type_counts": split_counts,
                "splits": {},
            }
            index[dataset.slug][backbone] = backbone_index
            for split in args.splits:
                curves = tuple(
                    subset_curve(curve, answer_types, split)
                    for curve in original_curves
                )
                per_seed_n = len(curves[0].qa_ids)
                if per_seed_n == 0:
                    backbone_index["splits"][split] = {
                        "status": "not_available",
                        "reason": f"dataset has no {split} answer_type rows",
                        "per_seed_n": 0,
                    }
                    print(
                        f"{dataset.slug:12s} {backbone:9s} {split:7s} "
                        "SKIP (no rows)"
                    )
                    continue

                output_dir = args.output_dir / dataset.slug / backbone
                if split != "overall":
                    output_dir = output_dir / split
                output_dir.mkdir(parents=True, exist_ok=True)
                audits: dict[str, dict] = {}
                for curve in curves:
                    bins, ece = reliability(
                        curve.confidence, curve.correctness, n_bins=15
                    )
                    auroc = M.auroc(curve.confidence, curve.correctness)
                    audits[curve.slug] = {
                        "title": curve.title,
                        "actor_scope": curve.actor_scope,
                        "dataset": dataset.title,
                        "dataset_split": split,
                        "answer_type_manifest": str(dataset.manifest.resolve()),
                        "backbone": backbone,
                        "n": int(curve.confidence.size),
                        "per_seed_n": len(curve.qa_ids),
                        "seeds_pooled": [
                            source["seed"]
                            for source in curve.sources
                            if source.get("seed") is not None
                        ],
                        "accuracy": float(curve.correctness.mean()),
                        "auroc": None if auroc is None else float(auroc),
                        "mean_confidence": float(curve.confidence.mean()),
                        "ece15_equal_width_pooled": float(ece),
                        "occupied_bins": len(bins),
                        "bins": bins,
                        "sources": list(curve.sources),
                    }
                    if dataset.slug == "vqamed2019" and split == "closed":
                        vqamed_closed_metrics.setdefault(backbone, {})[
                            curve.slug
                        ] = per_seed_metrics(curve)
                    print(
                        f"{dataset.slug:12s} {backbone:9s} {split:7s} "
                        f"{curve.slug:15s} n={curve.confidence.size:4d} "
                        f"bins={len(bins):2d} ECE-15={ece:.4f}"
                    )

                metadata = {
                    "schema": "ood_reliability_metrics_v3",
                    "dataset": dataset.title,
                    "dataset_slug": dataset.slug,
                    "dataset_split": split,
                    "answer_type_counts": split_counts,
                    "answer_type_manifest": str(dataset.manifest.resolve()),
                    "evaluation_condition": dataset.tag,
                    "backbone": backbone,
                    "binning": "15 equal-width bins",
                    "pooling": (
                        "Base uses its single frozen actor; multi-seed systems "
                        "concatenate equal-size seed 43/17/29 arrays"
                    ),
                    "empty_bins": "excluded from ECE-15 (no defined accuracy)",
                    "systems": audits,
                }
                atomic_json(output_dir / "metadata.json", metadata)
                split_entry = {
                    "status": "available",
                    "per_seed_n": per_seed_n,
                    "directory": str(output_dir.resolve()),
                    "methods": list(audits),
                    "metadata": str((output_dir / "metadata.json").resolve()),
                }
                backbone_index["splits"][split] = split_entry
                if split == "overall":
                    # Preserve the convenient fields exposed by the v1 index.
                    backbone_index.update(
                        {
                            "directory": split_entry["directory"],
                            "methods": split_entry["methods"],
                            "metadata": split_entry["metadata"],
                        }
                    )

    if set(vqamed_closed_metrics) == {"qwen", "medgemma"}:
        vqamed_dir = args.output_dir / "vqamed2019"
        vqamed_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(
            vqamed_dir / "closed_metrics.json",
            {
                "schema": "vqamed2019_closed_reliability_v1",
                "dataset": "VQA-Med 2019",
                "split": "closed",
                "per_seed_n": 64,
                "correctness": "multi-reference regraded binary correctness",
                "systems": vqamed_closed_metrics,
            },
        )
        write_vqamed_closed_table(args.output_dir, vqamed_closed_metrics)

    atomic_json(
        args.output_dir / "index.json",
        {
            "schema": "ood_reliability_index_v3",
            "datasets": index,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
