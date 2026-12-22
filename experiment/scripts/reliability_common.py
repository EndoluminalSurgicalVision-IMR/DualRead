#!/usr/bin/env python3
"""Shared, dependency-light reliability primitives.

Two helpers that several table producers need and that must stay identical across
them: the equal-width reliability binning that defines ECE-15, and an atomic JSON
writer so a partially written result can never be mistaken for a complete one.

Both are pure numpy/stdlib -- no plotting dependency.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def reliability(
    confidence: np.ndarray, correctness: np.ndarray, n_bins: int = 15
) -> tuple[list[dict], float]:
    """Bin confidence into ``n_bins`` equal-width bins and return (bins, ECE).

    ECE is computed from occupied bins only; an empty bin has no defined accuracy
    and contributes nothing.
    """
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


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
