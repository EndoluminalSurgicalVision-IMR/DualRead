"""Cluster and dyadic bootstrap.

Frozen rules:
  * scalar metrics (accuracy, ECE, AUROC, AURC, Brier, HCE): paired *image-cluster*
    bootstrap -- resample image_ids, not QAs; every method uses the SAME cluster
    resamples in a given replicate (so differences are paired);
  * pair metrics (PC/AIC-PC/II-AIC-PC, FM cells): *dyadic* image-cluster bootstrap
    -- resample the two endpoint image nodes of each edge and weight edges by
    endpoint multiplicity;
  * never bootstrap QAs independently; the seed x image hierarchical bootstrap is
    used across the three training seeds.

To keep method differences paired, :func:`make_cluster_resamples` returns the
image-id resamples once; callers map them onto each method's per-row arrays.
"""

from __future__ import annotations

import numpy as np


def make_cluster_resamples(image_ids, n_boot: int = 10_000, seed: int = 0):
    """Yield, for each replicate, a multiset of sampled cluster ids (image ids).

    Returns an int array of shape (n_boot, n_clusters) indexing into the unique
    cluster list; share this across methods for paired inference.
    """
    clusters = list(dict.fromkeys(np.asarray(image_ids, dtype=object).tolist()))
    n = len(clusters)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(n_boot, n))
    return clusters, draws


def _rows_by_cluster(image_ids):
    image_ids = np.asarray(image_ids, dtype=object)
    mapping: dict = {}
    for row, cid in enumerate(image_ids.tolist()):
        mapping.setdefault(cid, []).append(row)
    return mapping


def cluster_bootstrap(stat_fn, per_row: dict, image_ids,
                      n_boot: int = 10_000, seed: int = 0,
                      clusters=None, draws=None):
    """Bootstrap a scalar statistic by resampling image clusters.

    ``stat_fn(sub)`` receives a dict of the same keys as ``per_row`` sliced to the
    resampled rows (with multiplicity) and returns a float (or None -> skipped).
    Pass shared ``clusters``/``draws`` to keep replicates paired across methods.
    """
    if clusters is None or draws is None:
        clusters, draws = make_cluster_resamples(image_ids, n_boot, seed)
    rows_by_cluster = _rows_by_cluster(image_ids)
    cluster_rows = [np.asarray(rows_by_cluster.get(c, []), dtype=np.int64) for c in clusters]

    vals = []
    for b in range(draws.shape[0]):
        idx = np.concatenate([cluster_rows[k] for k in draws[b]]) if len(clusters) else np.array([], dtype=np.int64)
        sub = {key: np.asarray(arr)[idx] for key, arr in per_row.items()}
        v = stat_fn(sub)
        if v is not None:
            vals.append(float(v))
    return np.asarray(vals)


def dyadic_bootstrap(stat_fn, edges, endpoint_images, per_row: dict,
                     n_boot: int = 10_000, seed: int = 0):
    """Dyadic image-cluster bootstrap for pair-edge metrics.

    Resample image nodes; an edge survives with weight = product of its two
    endpoints' resample multiplicities. ``endpoint_images`` is a list of
    (image_i, image_j) per edge; ``stat_fn(edges_sub, weights, per_row)`` returns
    a float.
    """
    endpoints = [(a, b) for (a, b) in endpoint_images]
    images = list({im for pair in endpoints for im in pair})
    n_img = len(images)
    img_index = {im: k for k, im in enumerate(images)}
    rng = np.random.default_rng(seed)

    vals = []
    for _ in range(n_boot):
        mult = np.bincount(rng.integers(0, n_img, size=n_img), minlength=n_img)
        weights = np.array([mult[img_index[a]] * mult[img_index[b]] for (a, b) in endpoints],
                           dtype=np.float64)
        keep = weights > 0
        if not keep.any():
            continue
        v = stat_fn([edges[k] for k in np.where(keep)[0]], weights[keep], per_row)
        if v is not None:
            vals.append(float(v))
    return np.asarray(vals)


def percentile_ci(vals: np.ndarray, alpha: float = 0.05) -> dict:
    if len(vals) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    return {
        "mean": float(np.mean(vals)),
        "lo": float(np.percentile(vals, 100 * alpha / 2)),
        "hi": float(np.percentile(vals, 100 * (1 - alpha / 2))),
        "n": int(len(vals)),
    }


def hierarchical_seed_image_ci(per_seed_values: list[np.ndarray], alpha: float = 0.05) -> dict:
    """Combine per-seed image-cluster bootstrap draws across seeds.

    Do NOT concatenate the three seeds' QAs into a 3x sample; instead pool the
    per-seed bootstrap draws (each already image-clustered) and report the
    seed x image hierarchical CI."""
    pooled = np.concatenate([v for v in per_seed_values if len(v)]) if per_seed_values else np.array([])
    ci = percentile_ci(pooled, alpha)
    ci["per_seed_means"] = [float(np.mean(v)) for v in per_seed_values if len(v)]
    ci["seed_std"] = float(np.std(ci["per_seed_means"])) if ci["per_seed_means"] else None
    return ci
