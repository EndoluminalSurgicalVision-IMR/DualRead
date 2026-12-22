"""Architecture-neutral final reliability and confidence-grounding evaluation.

The scientific input is a keyed prediction table, not a model implementation.  Qwen,
MedGemma, or another VLM is supported by declaring the confidence field in a config and
joining predictions to the same frozen dataset/MEC manifest.  All invalid verbal confidence
values are retained and imputed to 0.5; the parse rate is always published.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from . import metrics as M
from ..statistics.paired_bootstrap import HIGHER_IS_BETTER, paired_cluster_bootstrap


HEADLINE_METRICS = ("accuracy", "ece_width15", "brier", "auroc", "aurc")
DEFAULT_BOOTSTRAP_SEED = 20260719


class FinalEvaluationError(RuntimeError):
    """Fail-closed error for a malformed or incomparable final evaluation."""


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise FinalEvaluationError(f"{path}:{line_number}: row is not an object")
            rows.append(value)
    if not rows:
        raise FinalEvaluationError(f"empty JSONL: {path}")
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def nested_field(row: Mapping[str, Any], field: str) -> Any:
    value: Any = row
    for part in field.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise FinalEvaluationError(f"missing field {field!r}")
        value = value[part]
    return value


def _index_unique(rows: list[dict], field: str, *, source: str) -> dict[str, dict]:
    output = {}
    for row in rows:
        try:
            key = str(nested_field(row, field))
        except FinalEvaluationError as exc:
            raise FinalEvaluationError(f"{source}: {exc}") from exc
        if not key:
            raise FinalEvaluationError(f"{source}: empty {field}")
        if key in output:
            raise FinalEvaluationError(f"{source}: duplicate {field}={key!r}")
        output[key] = row
    return output


def _confidence(row: dict, spec: Mapping[str, Any]) -> tuple[float, bool]:
    validity_field = spec.get("validity_field")
    valid = bool(nested_field(row, str(validity_field))) if validity_field else True
    if not valid:
        return 0.5, False
    raw = nested_field(row, str(spec["confidence_field"]))
    try:
        value = float(raw) / float(spec.get("confidence_scale", 1.0))
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise FinalEvaluationError(f"invalid confidence value {raw!r}") from exc
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise FinalEvaluationError(f"confidence must be in [0,1] after scaling, got {value}")
    return value, True


def normalize_deployment(
    manifest_rows: list[dict], prediction_rows: list[dict], spec: Mapping[str, Any], *, name: str
) -> list[dict]:
    """Normalize one actor/readout to the common deployment schema."""

    manifest_key = str(spec.get("manifest_id_field", "qa_id"))
    prediction_key = str(spec.get("prediction_id_field", "qa_id"))
    manifest = _index_unique(manifest_rows, manifest_key, source="manifest")
    predictions = _index_unique(prediction_rows, prediction_key, source=name)
    if set(manifest) != set(predictions):
        missing = sorted(set(manifest) - set(predictions))
        extra = sorted(set(predictions) - set(manifest))
        raise FinalEvaluationError(
            f"{name}: manifest/prediction IDs differ; missing={missing[:5]} extra={extra[:5]}"
        )
    z_field = str(spec.get("correctness_field", "z"))
    output = []
    for qa_id in sorted(manifest):
        meta, prediction = manifest[qa_id], predictions[qa_id]
        try:
            z = int(nested_field(prediction, z_field))
        except (TypeError, ValueError) as exc:
            raise FinalEvaluationError(f"{name}:{qa_id}: invalid correctness") from exc
        if z not in (0, 1):
            raise FinalEvaluationError(f"{name}:{qa_id}: correctness must be binary")
        try:
            confidence, valid = _confidence(prediction, spec)
        except FinalEvaluationError as exc:
            raise FinalEvaluationError(f"{name}:{qa_id}: {exc}") from exc
        image_id = str(meta.get("image_id", prediction.get("image_id", "")))
        if not image_id:
            raise FinalEvaluationError(f"{name}:{qa_id}: missing image_id")
        output.append({
            "qa_id": qa_id,
            "image_id": image_id,
            "answer_type": str(meta.get("answer_type", prediction.get("answer_type", "unknown"))),
            "family": str(meta.get("family", prediction.get("family", "unknown"))),
            "c": confidence,
            "z": z,
            "confidence_valid": valid,
        })
    return output


def _point(rows: list[dict]) -> dict:
    c = np.asarray([row["c"] for row in rows], dtype=np.float64)
    z = np.asarray([row["z"] for row in rows], dtype=np.int64)
    reliability = M.reliability_equal_width(c, z, n_bins=15)
    return {
        "n": len(rows),
        "images": len({row["image_id"] for row in rows}),
        "accuracy": float(z.mean()),
        "ece_width15": reliability["ece"],
        "brier": M.brier(c, z),
        "auroc": M.auroc(c, z),
        "aurc": M.aurc(c, z),
        "diagnostics": {
            "confidence_parse_rate": float(np.mean([row["confidence_valid"] for row in rows])),
            "auroc_tie_rate": M.auroc_tie_rate(c, z),
            "confidence_health": M.confidence_distribution_health(
                c, [row["confidence_valid"] for row in rows]
            ),
            "reliability_bins": reliability,
        },
    }


def _scope(rows: list[dict], scope: str) -> list[dict]:
    if scope == "overall":
        return rows
    return [row for row in rows if row["answer_type"] == scope]


def _flip_ci(ci: Mapping[str, Any]) -> dict:
    return {
        "mean": None if ci["mean"] is None else -float(ci["mean"]),
        "lo": None if ci["hi"] is None else -float(ci["hi"]),
        "hi": None if ci["lo"] is None else -float(ci["lo"]),
        "n": int(ci["n"]),
    }


def evaluate_deployment_systems(
    systems: Mapping[str, list[dict]], *, n_boot: int, seed: int
) -> dict:
    if not systems:
        raise FinalEvaluationError("no deployment systems")
    output = {"headline_metrics": list(HEADLINE_METRICS), "scopes": {}}
    for scope_index, scope in enumerate(("overall", "open", "closed")):
        scoped = {name: _scope(rows, scope) for name, rows in systems.items()}
        if any(not rows for rows in scoped.values()):
            continue
        result = {
            "point": {name: _point(rows) for name, rows in scoped.items()},
            "image_cluster_bootstrap": {},
        }
        for metric_index, metric_name in enumerate(HEADLINE_METRICS):
            bootstrap = paired_cluster_bootstrap(
                scoped,
                metric_name,
                n_boot=n_boot,
                seed=seed + 1000 * scope_index + metric_index,
            )
            improvements = {}
            for pair, difference in bootstrap["paired_diff"].items():
                improvements[pair] = (
                    difference if HIGHER_IS_BETTER[metric_name] else _flip_ci(difference)
                )
            bootstrap["paired_improvement_positive_means_first_system_better"] = improvements
            result["image_cluster_bootstrap"][metric_name] = bootstrap
        output["scopes"][scope] = result
    return output


def normalize_mec(
    manifest_rows: list[dict], prediction_rows: list[dict], spec: Mapping[str, Any], *, name: str
) -> list[dict]:
    """Normalize fixed-prefix predictions for a gold-answer or same-gold MEC cohort."""

    manifest_key = str(spec.get("manifest_id_field", "key"))
    prediction_key = str(spec.get("prediction_id_field", "key"))
    manifest = _index_unique(manifest_rows, manifest_key, source="MEC manifest")
    predictions = _index_unique(prediction_rows, prediction_key, source=f"MEC {name}")
    if set(manifest) != set(predictions):
        missing = sorted(set(manifest) - set(predictions))
        extra = sorted(set(predictions) - set(manifest))
        raise FinalEvaluationError(
            f"MEC {name}: manifest/prediction IDs differ; missing={missing[:5]} extra={extra[:5]}"
        )
    output = []
    for key in sorted(manifest):
        meta, prediction = manifest[key], predictions[key]
        try:
            confidence, valid = _confidence(prediction, spec)
        except FinalEvaluationError as exc:
            raise FinalEvaluationError(f"MEC {name}:{key}: {exc}") from exc
        z = int(meta["z"])
        if z not in (0, 1):
            raise FinalEvaluationError(f"MEC {name}:{key}: z must be binary")
        output.append({
            "key": key,
            "edge_id": str(meta["edge_id"]),
            "candidate": str(meta.get("candidate_source_side", meta.get("prefix_source_side"))),
            "target_side": str(meta["target_side"]),
            "image_id": str(meta["image_id"]),
            "answer_type": str(meta.get("answer_type", "unknown")),
            "family": str(meta.get("family", "unknown")),
            "z": z,
            "c": confidence,
            "confidence_valid": valid,
        })
    return output


def _mec_edges(rows: list[dict], *, expected_contrasts: int) -> tuple[list[dict], np.ndarray, np.ndarray]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["edge_id"], row["candidate"])].append(row)
    if any(len(group) != 2 for group in groups.values()):
        raise FinalEvaluationError("every MEC candidate contrast must have exactly two image targets")
    by_edge: dict[str, list[tuple[float, float]]] = defaultdict(list)
    metadata: dict[str, dict] = {}
    for (edge_id, _candidate), group in sorted(groups.items()):
        labels = np.asarray([row["z"] for row in group], dtype=np.int64)
        if sorted(labels.tolist()) != [0, 1]:
            raise FinalEvaluationError(f"MEC contrast is not discordant: {edge_id}")
        positive, negative = int(np.argmax(labels)), int(np.argmin(labels))
        gap = float(group[positive]["c"] - group[negative]["c"])
        pc = 1.0 if gap > 0.0 else (0.5 if gap == 0.0 else 0.0)
        by_edge[edge_id].append((pc, gap))
        targets = {row["target_side"]: row["image_id"] for row in group}
        if set(targets) != {"i", "j"}:
            raise FinalEvaluationError(f"MEC target sides incomplete: {edge_id}")
        metadata[edge_id] = {
            "edge_id": edge_id,
            "image_i": targets["i"],
            "image_j": targets["j"],
            "answer_type": group[0]["answer_type"],
            "family": group[0]["family"],
        }
    edge_ids = sorted(by_edge)
    if any(len(by_edge[edge_id]) != expected_contrasts for edge_id in edge_ids):
        raise FinalEvaluationError(
            f"each MEC edge must contain {expected_contrasts} candidate contrast(s)"
        )
    edges = [metadata[edge_id] for edge_id in edge_ids]
    pc = np.asarray([np.mean([x[0] for x in by_edge[e]]) for e in edge_ids], dtype=np.float64)
    gap = np.asarray([np.mean([x[1] for x in by_edge[e]]) for e in edge_ids], dtype=np.float64)
    return edges, pc, gap


def _percentile(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "lo": float(np.quantile(array, 0.025)),
        "hi": float(np.quantile(array, 0.975)),
        "n": len(values),
    }


def _mec_bootstrap(
    edges: list[dict], values: Mapping[str, np.ndarray], *, n_boot: int, seed: int
) -> dict:
    images = sorted({edge[side] for edge in edges for side in ("image_i", "image_j")})
    image_index = {image: index for index, image in enumerate(images)}
    endpoints = np.asarray([
        (image_index[edge["image_i"]], image_index[edge["image_j"]]) for edge in edges
    ])
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in values}
    differences: dict[tuple[str, str], list[float]] = defaultdict(list)
    names = list(values)
    valid = 0
    for _ in range(n_boot):
        multiplicity = np.bincount(
            rng.integers(0, len(images), size=len(images)), minlength=len(images)
        )
        weights = multiplicity[endpoints[:, 0]] * multiplicity[endpoints[:, 1]]
        denominator = float(weights.sum())
        if denominator == 0.0:
            continue
        valid += 1
        replicate = {
            name: float(np.sum(weights * value) / denominator) for name, value in values.items()
        }
        for name, value in replicate.items():
            draws[name].append(value)
        for first_index, first in enumerate(names):
            for second in names[first_index + 1:]:
                differences[(first, second)].append(replicate[first] - replicate[second])
    return {
        "n_boot": n_boot,
        "valid_replicates": valid,
        "valid_fraction": valid / n_boot if n_boot else 0.0,
        "per_system": {name: _percentile(value) for name, value in draws.items()},
        "paired_improvement_positive_means_first_system_better": {
            f"{first}-{second}": _percentile(value)
            for (first, second), value in differences.items()
        },
    }


def evaluate_mec_systems(
    systems: Mapping[str, list[dict]], *, expected_contrasts: int, null_reference: bool,
    n_boot: int, seed: int,
) -> dict:
    if not systems:
        raise FinalEvaluationError("no MEC systems")
    edge_sets, pcs, gaps = {}, {}, {}
    for name, rows in systems.items():
        edges, pc, gap = _mec_edges(rows, expected_contrasts=expected_contrasts)
        edge_sets[name], pcs[name], gaps[name] = edges, pc, gap
    reference_name = next(iter(systems))
    reference_edges = edge_sets[reference_name]
    reference_ids = [edge["edge_id"] for edge in reference_edges]
    for name, edges in edge_sets.items():
        if [edge["edge_id"] for edge in edges] != reference_ids:
            raise FinalEvaluationError(f"MEC edge order differs for {name}")
    pc_bootstrap = _mec_bootstrap(reference_edges, pcs, n_boot=n_boot, seed=seed)
    gap_bootstrap = _mec_bootstrap(reference_edges, gaps, n_boot=n_boot, seed=seed + 1)
    points = {}
    for name in systems:
        confidence_valid = [row["confidence_valid"] for row in systems[name]]
        points[name] = {
            "mec_auc": float(pcs[name].mean()),
            "oriented_confidence_gap": float(gaps[name].mean()),
            "confidence_parse_rate": float(np.mean(confidence_valid)),
        }
        if null_reference:
            interval = pc_bootstrap["per_system"][name]
            points[name]["null_gate"] = {
                "reference": 0.5,
                "ci_contains_0_5": interval["lo"] <= 0.5 <= interval["hi"],
            }
    strata = {}
    for field in ("answer_type", "family"):
        strata[field] = {}
        for value in sorted({edge[field] for edge in reference_edges}):
            index = np.asarray([i for i, edge in enumerate(reference_edges) if edge[field] == value])
            strata[field][value] = {
                "edges": int(len(index)),
                "mec_auc": {name: float(score[index].mean()) for name, score in pcs.items()},
            }
    return {
        "definition": "edge-macro matched evidence-conditioned confidence AUC; ties score 0.5",
        "edges": len(reference_edges),
        "unique_images": len({
            edge[side] for edge in reference_edges for side in ("image_i", "image_j")
        }),
        "expected_candidate_contrasts_per_edge": expected_contrasts,
        "null_reference": null_reference,
        "point": points,
        "dyadic_image_node_bootstrap": {
            "mec_auc": pc_bootstrap,
            "oriented_confidence_gap": gap_bootstrap,
        },
        "strata": strata,
    }

