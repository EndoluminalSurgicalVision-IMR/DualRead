#!/usr/bin/env python3
"""Draw standalone, submission-style reliability diagrams from frozen Qwen predictions.

The plot uses ``experiment/template/nmi_v8_utils.py`` (low-saturation palette, thin
axes, translucent calibration-gap fill, editable SVG text), while restoring both axes to
the full [0, 1] interval.  Every output is a single minimal reliability diagram, never a
pre-composed multi-panel figure.

Scientific plotting contract
----------------------------
* SLAKE-test only (the primary ID panel used by the paper's existing reliability figure).
* 15 equal-width bins, matching the headline ECE-15 definition.
* Base is a single frozen actor.  Three-seed systems concatenate three equal-size
  per-seed prediction arrays, so every actor seed receives equal weight.
* Empty bins are omitted; occupied-bin points use empirical mean confidence and accuracy.
* No smoothing, interpolation, clipping to [0.5, 1], or post-hoc bin merging.
* Input paths/fields/hashes and the plotted bin statistics are published in metadata.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator, FormatStrFormatter


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiment"
TEMPLATE = EXP / "template"
sys.path.insert(0, str(TEMPLATE))

from nmi_v8_utils import (  # noqa: E402
    BORDER,
    DEEP,
    INK,
    LAV,
    ROSE,
    SOFT,
    STEEL,
    apply_refined_theme,
    rgba,
    style_panel,
)


@dataclass(frozen=True)
class Source:
    path: Path
    confidence_field: str
    correctness_field: str = "z"
    validity_field: str | None = None
    invalid_confidence: float = 0.5


@dataclass(frozen=True)
class System:
    slug: str
    title: str
    color: str
    sources: tuple[Source, ...]
    actor_scope: str


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path: Path) -> list[dict]:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    parsed = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not parsed:
        raise ValueError(f"empty prediction file: {path}")
    qa_ids = [str(row["qa_id"]) for row in parsed]
    if len(qa_ids) != len(set(qa_ids)):
        raise ValueError(f"duplicate qa_id in {path}")
    return parsed


def arrays(source: Source) -> tuple[np.ndarray, np.ndarray, list[str]]:
    parsed = rows(source.path)
    confidence: list[float] = []
    correctness: list[int] = []
    qa_ids: list[str] = []
    for row in parsed:
        value = float(row[source.confidence_field])
        if source.validity_field is not None and not bool(row[source.validity_field]):
            value = source.invalid_confidence
        if not np.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(
                f"confidence outside [0,1] in {source.path}: "
                f"qa_id={row.get('qa_id')} value={value}"
            )
        label = int(row[source.correctness_field])
        if label not in (0, 1):
            raise ValueError(f"non-binary correctness in {source.path}: {label}")
        confidence.append(value)
        correctness.append(label)
        qa_ids.append(str(row["qa_id"]))
    return (
        np.asarray(confidence, dtype=np.float64),
        np.asarray(correctness, dtype=np.int64),
        qa_ids,
    )


def pooled(system: System) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    confidence_parts, correctness_parts = [], []
    source_audits: list[dict] = []
    reference_ids: list[str] | None = None
    for source in system.sources:
        confidence, correctness, qa_ids = arrays(source)
        if reference_ids is None:
            reference_ids = qa_ids
        elif qa_ids != reference_ids:
            raise ValueError(
                f"manifest order/identity mismatch within {system.slug}: {source.path}"
            )
        confidence_parts.append(confidence)
        correctness_parts.append(correctness)
        source_audits.append(
            {
                "path": str(source.path.resolve()),
                "sha256": sha256(source.path),
                "rows": int(confidence.size),
                "confidence_field": source.confidence_field,
                "correctness_field": source.correctness_field,
                "validity_field": source.validity_field,
                "invalid_confidence": (
                    source.invalid_confidence if source.validity_field is not None else None
                ),
            }
        )
    return (
        np.concatenate(confidence_parts),
        np.concatenate(correctness_parts),
        source_audits,
    )


def reliability(
    confidence: np.ndarray, correctness: np.ndarray, n_bins: int = 15
) -> tuple[list[dict], float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # np.digitize against interior edges gives [0, n_bins-1], including c=1 in the last bin.
    assignment = np.digitize(confidence, edges[1:-1], right=False)
    bins: list[dict] = []
    ece = 0.0
    for index in range(n_bins):
        mask = assignment == index
        count = int(mask.sum())
        if count == 0:
            continue
        mean_confidence = float(confidence[mask].mean())
        accuracy = float(correctness[mask].mean())
        gap = abs(mean_confidence - accuracy)
        ece += (count / confidence.size) * gap
        bins.append(
            {
                "index": index,
                "lo": float(edges[index]),
                "hi": float(edges[index + 1]),
                "n": count,
                "confidence": mean_confidence,
                "accuracy": accuracy,
                "abs_gap": gap,
            }
        )
    return bins, float(ece)


def tint(color: str, toward_white: float) -> tuple[float, float, float]:
    """Blend a solid color toward white."""
    import matplotlib.colors as mcolors

    r, g, b = mcolors.to_rgb(color)
    f = float(toward_white)
    return (r + (1.0 - r) * f, g + (1.0 - g) * f, b + (1.0 - b) * f)


def plot_series(bins: list[dict], n_bins: int = 15) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dense 15-point series for the polyline: one point per bin, centred.

    Occupied bins carry their empirical accuracy.  Empty bins carry 0, which is a
    drawing convention rather than a measurement -- an empty bin has no defined
    accuracy -- so the caller marks them differently and ``reliability`` keeps
    computing ECE from occupied bins only.
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    accuracy = np.zeros(n_bins, dtype=float)
    occupied = np.zeros(n_bins, dtype=bool)
    for row in bins:
        accuracy[int(row["index"])] = float(row["accuracy"])
        occupied[int(row["index"])] = True
    return centers, accuracy, occupied


def draw(system: System, bins: list[dict], ece: float, n: int, output: Path) -> None:
    apply_refined_theme(scale=1.08)
    fig, ax = plt.subplots(figsize=(2.22, 2.08))
    fig.subplots_adjust(left=0.205, right=0.955, bottom=0.195, top=0.855)

    style_panel(ax, xlabel="Confidence", ylabel="Accuracy")
    ax.set_xlim(0.0, 1.0)
    # Headroom above accuracy 1.0 reserves a strip that no system can occupy, so
    # the ECE label sits in the same upper-left position in every figure.
    ax.set_ylim(0.0, 1.12)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.grid(axis="both", color=rgba(STEEL, 0.16), linewidth=0.30, zorder=0)
    ax.set_axisbelow(True)

    centers, accuracy, occupied = plot_series(bins, n_bins=15)
    color = system.color
    bin_width = 1.0 / 15.0

    # Opaque three-step ramp, light to dark: under-diagonal background, bars,
    # accuracy line.  No gap shading.
    background = tint(color, 0.90)
    bar_face = tint(color, 0.55)

    # Whole triangle under perfect calibration, edge to edge across [0, 1].
    ramp = np.linspace(0.0, 1.0, 401)
    ax.fill_between(ramp, ramp, 0.0, color=background, linewidth=0, zorder=1)
    ax.bar(
        centers, accuracy,
        width=bin_width * 0.88,
        color=bar_face, edgecolor="none", linewidth=0, zorder=2,
    )
    ax.plot(centers, accuracy, color=color, linewidth=1.15, zorder=3)
    ax.plot(
        centers[occupied], accuracy[occupied],
        linestyle="none", marker="o", markersize=3.0,
        markerfacecolor="white", markeredgecolor=color, markeredgewidth=0.75,
        zorder=4,
    )
    # Empty bins are drawn at 0 as a convention; a smaller solid marker keeps
    # them from reading as measured accuracy.
    if (~occupied).any():
        ax.plot(
            centers[~occupied], accuracy[~occupied],
            linestyle="none", marker="o", markersize=2.0,
            markerfacecolor=bar_face, markeredgecolor=bar_face,
            markeredgewidth=0.0, zorder=4,
        )
    # Perfect calibration sits on top of every other artist: it is the reference
    # the reader compares against and must never be occluded.
    ax.plot(
        [0.0, 1.0], [0.0, 1.0],
        color=rgba(INK, 0.30), lw=0.6, linestyle="--",
        label="Perfect calibration", zorder=9,
    )

    ax.set_title(system.title, loc="center", pad=7.0, fontsize=8.0, fontweight="bold")
    # Fixed upper-left placement, identical in every figure; the reserved
    # headroom above accuracy 1.0 guarantees the strip is empty.
    ax.text(
        0.035,
        0.985,
        f"ECE = {ece:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.2,
        color=SOFT,
        zorder=8,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".svg", ".pdf"):
        fig.savefig(output.with_suffix(suffix), format=suffix[1:])
    plt.close(fig)


def system_registry() -> tuple[System, ...]:
    nv = EXP / "artifacts/natural_visual_verifier"
    raw = EXP / "raw_predictions"

    qwen_actor_sources = {
        43: nv / "final_v1_1/slake_test/predictions.jsonl",
        17: nv / "final_seed17_exact4gpu_v1/slake_test/predictions.jsonl",
        29: nv / "final_seed29_exact4gpu_v1/slake_test/predictions.jsonl",
    }
    dual_sources = {
        43: nv / "dual_state_v1/slake_test_predictions.jsonl",
        17: nv / "dual_state_seed17_exact4gpu_v1/slake_test_predictions.jsonl",
        29: nv / "dual_state_seed29_exact4gpu_v1/slake_test_predictions.jsonl",
    }
    rlcr_sources = {
        43: raw / "final_locked/rlcr_s117_slake_test.jsonl",
        17: raw / "rlcr_exact4_same_seed/seed17/rlcr_s117_slake_test.jsonl",
        29: raw / "rlcr_exact4_same_seed/seed29/rlcr_s117_slake_test.jsonl",
    }
    ptrue_sources = {
        seed: nv / f"ptrue_seed{seed}_v1/slake_test_predictions.jsonl"
        for seed in (43, 17, 29)
    }
    bicr_sources = {
        43: nv / "bicr_baseline_v1/bicr/slake_test_predictions.jsonl",
        17: nv / "bicr_baseline_seed17_v1/bicr/slake_test_predictions.jsonl",
        29: nv / "bicr_baseline_seed29_v1/bicr/slake_test_predictions.jsonl",
    }
    # Track-B policy actors on SLAKE-test.  Same eval harness and prediction
    # schema (c / z / conf_valid) as the MedGemma Track-B panels, so the two
    # backbones' ID figures carry the identical method roster.
    dcpo_sources = {
        seed: nv / f"qwen_trackb_reliability_v1/dcpo/seed{seed}/slake_test/predictions.jsonl"
        for seed in (43, 17, 29)
    }
    vl_sources = {
        seed: nv
        / f"qwen_trackb_reliability_v1/vl_calibration/seed{seed}/slake_test/predictions.jsonl"
        for seed in (43, 17, 29)
    }

    ordered_seeds = (43, 17, 29)
    return (
        System(
            slug="base",
            title="Base",
            color=STEEL,
            sources=(
                Source(
                    EXP / "medgemma_probe/eval/batch_8h/eval_base_qwen.slake_test.preds.jsonl",
                    "conf",
                    validity_field="conf_valid",
                ),
            ),
            actor_scope="single frozen base actor",
        ),
        System(
            slug="rlvr",
            title="RLVR",
            color="#9A9BC6",
            sources=tuple(Source(qwen_actor_sources[s], "rlvr_verbalized") for s in ordered_seeds),
            actor_scope="exact-4GPU actor seeds 43/17/29 pooled equally",
        ),
        System(
            slug="rlcr",
            title="RLCR",
            color=ROSE,
            sources=tuple(
                Source(rlcr_sources[s], "c", validity_field="format_valid")
                for s in ordered_seeds
            ),
            actor_scope="exact-4GPU actor seeds 43/17/29 pooled equally",
        ),
        System(
            slug="dcpo",
            title="DCPO",
            color="#7FA6C9",
            sources=tuple(
                Source(dcpo_sources[s], "c", validity_field="conf_valid")
                for s in ordered_seeds
            ),
            actor_scope="exact-4GPU actor seeds 43/17/29 pooled equally",
        ),
        System(
            slug="vl_calibration",
            title="VL-Calibration",
            color="#D09B71",
            sources=tuple(
                Source(vl_sources[s], "c", validity_field="conf_valid")
                for s in ordered_seeds
            ),
            actor_scope="exact-4GPU actor seeds 43/17/29 pooled equally",
        ),
        System(
            slug="ptrue",
            title="P(True)",
            color="#C5A46D",
            sources=tuple(Source(ptrue_sources[s], "p_true", validity_field="valid")
                          for s in ordered_seeds),
            actor_scope="same exact-4GPU RLVR actor seeds 43/17/29 pooled equally",
        ),
        System(
            slug="bicr",
            title="BICR",
            color="#6FA8A1",
            sources=tuple(Source(bicr_sources[s], "bicr_temperature_scaled")
                          for s in ordered_seeds),
            actor_scope="same exact-4GPU RLVR actor seeds 43/17/29 pooled equally",
        ),
        System(
            slug="p_visual",
            title="P-Visual",
            color=LAV,
            sources=tuple(Source(qwen_actor_sources[s], "p_visual") for s in ordered_seeds),
            actor_scope="same exact-4GPU RLVR actor seeds 43/17/29 pooled equally",
        ),
        System(
            slug="dualread",
            title="DualRead (Ours)",
            color=DEEP,
            sources=tuple(Source(dual_sources[s], "dual_state") for s in ordered_seeds),
            actor_scope="same exact-4GPU RLVR actor seeds 43/17/29 pooled equally",
        ),
    )


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "figures/reliability/individual_full_range",
    )
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    audits: dict[str, dict] = {}
    for system in system_registry():
        confidence, correctness, sources = pooled(system)
        bins, ece = reliability(confidence, correctness, n_bins=15)
        output = args.output_dir / f"reliability_{system.slug}"
        draw(system, bins, ece, int(confidence.size), output)
        audits[system.slug] = {
            "title": system.title,
            "actor_scope": system.actor_scope,
            "dataset": "SLAKE-test",
            "pooling": "concatenate equal-size per-seed arrays" if len(sources) > 1 else "single actor",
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
        print(
            f"{system.slug:10s} n={confidence.size:4d} occupied={len(bins):2d} "
            f"ECE-15={ece:.4f}"
        )

    metadata = {
        "schema": "standalone_reliability_diagrams_v1",
        "dataset": "SLAKE-test",
        "axis_range": [0.0, 1.0],
        "binning": "15 equal-width bins; all 15 plotted at bin centres",
        "empty_bins": (
            "drawn at accuracy 0 with a hollow low-contrast marker; this is a "
            "drawing convention only and such bins are excluded from ECE-15"
        ),
        "shading": (
            "opaque three-step ramp per system: under-diagonal background (90% toward white), "
            "accuracy bars (55% toward white), accuracy line at full hue; no gap shading"
        ),
        "smoothing": "none",
        "visual_reference": [
            str((TEMPLATE / "nmi_v8_utils.py").resolve()),
        ],
        "systems": audits,
    }
    atomic_json(args.output_dir / "metadata.json", metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
