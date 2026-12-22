"""Three-seed hierarchical (seed x image) paired inference.

Two methods are compared PAIRED within each seed (17/29/43); the seed layer and the image
layer share a common resampling within each replicate. The three seeds are NOT treated as a
large pool of independent observations (no plain t-test). Reports each seed's point estimate,
the cross-seed aggregate, the hierarchical CI, and the valid-replicate count. Frozen bootstrap
seed / replicate count / percentile CI convention.
"""

from __future__ import annotations

import numpy as np

from .bootstrap import percentile_ci
from .paired_bootstrap import METRICS, StatisticsError, validate_aligned, _aligned_rows


def _cluster_rows(image_ids):
    clusters = list(dict.fromkeys(image_ids))
    rbc: dict = {}
    for i, cid in enumerate(image_ids):
        rbc.setdefault(cid, []).append(i)
    return clusters, [np.asarray(rbc[c], dtype=np.int64) for c in clusters]


def three_seed_paired_bootstrap(preds_by_seed_method, method_a: str, method_b: str,
                                metric_name: str, *, n_boot: int = 10_000,
                                seed: int = 0) -> dict:
    """Hierarchical seed x image paired bootstrap of ``metric(method_a) - metric(method_b)``."""
    if metric_name not in METRICS:
        raise StatisticsError(f"unknown metric {metric_name!r}")
    metric = METRICS[metric_name]
    seeds = sorted(preds_by_seed_method)
    if not seeds:
        raise StatisticsError("no seeds given")

    aligned_by_seed, clusters_by_seed, per_seed_point = {}, {}, {}
    for s in seeds:
        pm = preds_by_seed_method[s]
        if method_a not in pm or method_b not in pm:
            raise StatisticsError(f"seed {s}: missing method {method_a!r} or {method_b!r}")
        order = validate_aligned({method_a: pm[method_a], method_b: pm[method_b]})
        aligned = _aligned_rows({method_a: pm[method_a], method_b: pm[method_b]}, order)
        images = [aligned[method_a][i]["image_id"] for i in range(len(order))]
        aligned_by_seed[s] = aligned
        clusters_by_seed[s] = _cluster_rows(images)
        va = metric([aligned[method_a][i] for i in range(len(order))])
        vb = metric([aligned[method_b][i] for i in range(len(order))])
        per_seed_point[s] = (va - vb) if (va is not None and vb is not None) else None

    rng = np.random.default_rng(seed)
    reps, valid = [], 0
    n_seeds = len(seeds)
    for _ in range(n_boot):
        drawn = rng.integers(0, n_seeds, size=n_seeds)          # resample seeds w/ replacement
        diffs, ok = [], True
        for di in drawn:
            s = seeds[int(di)]
            clusters, cluster_rows = clusters_by_seed[s]
            cdraw = rng.integers(0, len(clusters), size=len(clusters))   # resample images
            sel = np.concatenate([cluster_rows[k] for k in cdraw])
            aligned = aligned_by_seed[s]
            va = metric([aligned[method_a][i] for i in sel])
            vb = metric([aligned[method_b][i] for i in sel])
            if va is None or vb is None:
                ok = False
                break
            diffs.append(va - vb)
        if not ok:
            continue
        valid += 1
        reps.append(float(np.mean(diffs)))

    pts = [per_seed_point[s] for s in seeds if per_seed_point[s] is not None]
    return {
        "metric": metric_name, "method_a": method_a, "method_b": method_b,
        "seeds": seeds,
        "per_seed_diff": {str(s): per_seed_point[s] for s in seeds},
        "cross_seed_mean": float(np.mean(pts)) if pts else None,
        "cross_seed_std": float(np.std(pts, ddof=1)) if len(pts) > 1 else None,
        "ci": percentile_ci(np.asarray(reps)),
        "valid_replicates": valid,
        "valid_fraction": (valid / n_boot) if n_boot else 0.0,
        "n_boot": n_boot,
        "note": "hierarchical seed x image paired bootstrap; NOT a t-test over 3 seeds",
    }
