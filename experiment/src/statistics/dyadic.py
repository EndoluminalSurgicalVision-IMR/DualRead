"""Dyadic image-node bootstrap for PAIR edge concordance.

PAIR edges are NOT independent samples: two edges that share an endpoint image are correlated.
The bootstrap resamples image NODES; an edge's weight in a replicate is the product of its two
endpoint images' resample multiplicities, so all edges incident to a resampled node move
together. This prevents false sample-size inflation from hub images with many edges. Reports
unique endpoint images, edge count, valid-replicate count, and the CI.

Concordance kernel: over discordant edges (exactly one correct side),
``h(c_correct, c_wrong) = 1[c_c>c_w] + 0.5*1[c_c==c_w]``. ``edge_iid_pc_bootstrap`` is a
WRONG-by-design comparator (edges as i.i.d.) provided only so tests can show it under-covers.
"""

from __future__ import annotations

import numpy as np

from .bootstrap import percentile_ci


def _weighted_pc(edges, weights, c, z):
    """Edge-weighted pair concordance over discordant edges; None if no discordant weight."""
    num = den = 0.0
    for (i, j), w in zip(edges, weights):
        if w <= 0 or z[i] == z[j]:
            continue
        c_correct = c[i] if z[i] == 1 else c[j]
        c_wrong = c[j] if z[i] == 1 else c[i]
        h = 1.0 if c_correct > c_wrong else (0.5 if c_correct == c_wrong else 0.0)
        num += w * h
        den += w
    return (num / den) if den > 0 else None


def pair_dyadic_bootstrap(edges, endpoint_images, c, z, *, n_boot: int = 10_000,
                          seed: int = 0) -> dict:
    """Node (image) bootstrap of pair concordance. ``edges`` are (i, j) index pairs into c/z;
    ``endpoint_images`` are (image_i, image_j) per edge."""
    c = np.asarray(c, dtype=np.float64)
    z = np.asarray(z, dtype=np.int64)
    images = list({im for pair in endpoint_images for im in pair})
    idx = {im: k for k, im in enumerate(images)}
    n_img = len(images)
    rng = np.random.default_rng(seed)

    vals, valid = [], 0
    for _ in range(n_boot):
        mult = np.bincount(rng.integers(0, n_img, size=n_img), minlength=n_img)
        weights = np.array([mult[idx[a]] * mult[idx[b]] for (a, b) in endpoint_images],
                           dtype=np.float64)
        v = _weighted_pc(edges, weights, c, z)
        if v is None:
            continue
        valid += 1
        vals.append(v)

    return {
        "pc_point": _weighted_pc(edges, np.ones(len(edges)), c, z),
        "unique_endpoint_images": n_img,
        "n_edges": len(edges),
        "valid_replicates": valid,
        "valid_fraction": (valid / n_boot) if n_boot else 0.0,
        "ci": percentile_ci(np.asarray(vals)),
        "n_boot": n_boot,
    }


def edge_iid_pc_bootstrap(edges, c, z, *, n_boot: int = 10_000, seed: int = 0) -> dict:
    """WRONG-by-design edge-i.i.d. bootstrap (treats edges as independent). Provided ONLY so
    tests can demonstrate it produces a spuriously narrow CI on hub-heavy graphs."""
    c = np.asarray(c, dtype=np.float64)
    z = np.asarray(z, dtype=np.int64)
    rng = np.random.default_rng(seed)
    m = len(edges)
    vals = []
    for _ in range(n_boot):
        draw = rng.integers(0, m, size=m)
        v = _weighted_pc([edges[k] for k in draw], np.ones(m), c, z)
        if v is not None:
            vals.append(v)
    return percentile_ci(np.asarray(vals))
