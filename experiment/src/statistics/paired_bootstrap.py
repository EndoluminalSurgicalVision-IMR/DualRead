"""Paired image-cluster bootstrap for scalar reliability metrics.

Frozen rules:
  * the bootstrap unit is the **image id**, never the QA; all QAs of one image enter or
    leave a replicate together;
  * every method uses the SAME resampled image indices in a replicate (paired difference);
  * each replicate RECOMPUTES the metric from predictions (never bootstrap precomputed
    per-example scores);
  * a replicate whose metric is undefined (missing positive/negative class, or a
    non-computable conditional AUC_W) is an **invalid replicate**: it is dropped and the
    valid-replicate fraction is reported — never silently filled with 0.5;
  * malformed / unpaired inputs (missing qa_id or image_id, duplicate qa_id, method qa-id
    sets that disagree) **fail closed**.

Reuses the shared resampling primitive (``bootstrap.make_cluster_resamples``) and the pure
metric functions (``evaluation.metrics``/``evaluation.fm_audit``) — no training/evaluator code
is touched. Torch-free; unit-tested with synthetic prediction fixtures only.
"""

from __future__ import annotations

import numpy as np

from ..evaluation import metrics as M
from ..evaluation import fm_audit as FM
from .bootstrap import make_cluster_resamples, percentile_ci


class StatisticsError(RuntimeError):
    """Fail-closed error for malformed statistics inputs."""


def _cz(preds):
    c = np.asarray([p["c"] for p in preds], dtype=np.float64)
    z = np.asarray([int(p["z"]) for p in preds], dtype=np.int64)
    return c, z


def _acc(preds):
    if not preds:
        return None
    return float(np.mean([int(p["z"]) for p in preds]))


def _auroc(preds):
    c, z = _cz(preds)
    return M.auroc(c, z)                      # None if a single label -> invalid replicate


def _aurc(preds):
    if not preds:
        return None
    c, z = _cz(preds)
    return M.aurc(c, z)


def _ece(preds):
    if not preds:
        return None
    c, z = _cz(preds)
    return M.ece_10(c, z)


def _ece_width15(preds):
    if not preds:
        return None
    c, z = _cz(preds)
    return M.reliability_equal_width(c, z, n_bins=15)["ece"]


def _ece_mass15(preds):
    if not preds:
        return None
    c, z = _cz(preds)
    return M.reliability_equal_mass(c, z, n_bins=15)["ece"]


def _brier(preds):
    if not preds:
        return None
    c, z = _cz(preds)
    return M.brier(c, z)


def _e_aurc(preds):
    if not preds:
        return None
    c, z = _cz(preds)
    return M.e_aurc(c, z)


def _auroc_tie_rate(preds):
    c, z = _cz(preds)
    return M.auroc_tie_rate(c, z)


def _murphy_reliability(preds):
    if not preds:
        return None
    c, z = _cz(preds)
    return M.murphy_decomposition(c, z)["reliability"]


def _murphy_resolution(preds):
    if not preds:
        return None
    c, z = _cz(preds)
    return M.murphy_decomposition(c, z)["resolution"]


def _endpoint_mass(preds):
    if not preds:
        return None
    c, _ = _cz(preds)
    return M.confidence_distribution_health(c)["endpoint_mass"]


def _hce_09(preds):
    if not preds:
        return None
    c, z = _cz(preds)
    return M.hce_at(c, z, 0.9)


def _auc_w(preds):
    """Pair-weighted within-family AUROC (AUC_W); None if the decomposition is undefined."""
    if not preds:
        return None
    c, z = _cz(preds)
    fam = [p["family"] for p in preds]
    d = FM.fm_decomposition(c, z, fam)
    return None if d is None else d.auc_w


METRICS = {
    "accuracy": _acc,
    "auroc": _auroc,
    "auroc_tie_rate": _auroc_tie_rate,
    "aurc": _aurc,
    "e_aurc": _e_aurc,
    "ece_10": _ece,
    "ece_width15": _ece_width15,
    "ece_mass15": _ece_mass15,
    "brier": _brier,
    "murphy_reliability": _murphy_reliability,
    "murphy_resolution": _murphy_resolution,
    "endpoint_mass": _endpoint_mass,
    "hce_0.9": _hce_09,
    "auc_w": _auc_w,
}
# metrics for which a larger value is better (documented so callers never flip a CI sign)
HIGHER_IS_BETTER = {
    "accuracy": True,
    "auroc": True,
    "auc_w": True,
    "murphy_resolution": True,
    "auroc_tie_rate": False,
    "aurc": False,
    "e_aurc": False,
    "ece_10": False,
    "ece_width15": False,
    "ece_mass15": False,
    "brier": False,
    "murphy_reliability": False,
    "endpoint_mass": False,
    "hce_0.9": False,
}


def validate_aligned(preds_by_method) -> list[str]:
    """Fail-closed: every method shares the same qa-id set, each row has a non-empty qa_id
    and image_id, and no qa_id is duplicated. Returns the sorted common qa-id order."""
    if not preds_by_method:
        raise StatisticsError("no methods given")
    ref_ids = None
    for m, preds in preds_by_method.items():
        ids = [p.get("qa_id") for p in preds]
        if any((not isinstance(i, str)) or (not i) for i in ids):
            raise StatisticsError(f"method {m!r}: missing/invalid qa_id")
        if any(p.get("image_id") in (None, "") for p in preds):
            raise StatisticsError(f"method {m!r}: missing image_id")
        if len(set(ids)) != len(ids):
            raise StatisticsError(f"method {m!r}: duplicate qa_id")
        if ref_ids is None:
            ref_ids = set(ids)
        elif set(ids) != ref_ids:
            raise StatisticsError(f"method {m!r}: qa-id set disagrees with other methods (unpaired)")
    return sorted(ref_ids)


def _aligned_rows(preds_by_method, order):
    idx_of = {q: i for i, q in enumerate(order)}
    aligned = {m: [None] * len(order) for m in preds_by_method}
    for m, preds in preds_by_method.items():
        for p in preds:
            aligned[m][idx_of[p["qa_id"]]] = p
    return aligned


def paired_cluster_bootstrap(preds_by_method, metric_name, *, n_boot: int = 10_000,
                             seed: int = 0) -> dict:
    """Paired image-cluster bootstrap of ``metric_name`` for every method (shared image
    resamples). Returns per-method CIs, pairwise paired-difference CIs, and the
    valid-replicate fraction. Frozen bootstrap seed / replicate count / percentile CI."""
    if metric_name not in METRICS:
        raise StatisticsError(f"unknown metric {metric_name!r}")
    metric = METRICS[metric_name]
    order = validate_aligned(preds_by_method)
    methods = list(preds_by_method)
    aligned = _aligned_rows(preds_by_method, order)
    image_ids = [aligned[methods[0]][i]["image_id"] for i in range(len(order))]

    clusters, draws = make_cluster_resamples(image_ids, n_boot, seed)
    rows_by_cluster: dict = {}
    for i, cid in enumerate(image_ids):
        rows_by_cluster.setdefault(cid, []).append(i)
    cluster_rows = [np.asarray(rows_by_cluster[c], dtype=np.int64) for c in clusters]

    per_method = {m: [] for m in methods}
    diffs: dict = {}
    valid = 0
    for b in range(n_boot):
        sel = np.concatenate([cluster_rows[k] for k in draws[b]]) if clusters else np.array([], int)
        vals, ok = {}, True
        for m in methods:
            v = metric([aligned[m][i] for i in sel])
            if v is None:
                ok = False
                break
            vals[m] = v
        if not ok:
            continue                                    # invalid replicate (reported, not filled)
        valid += 1
        for m in methods:
            per_method[m].append(vals[m])
        for i in range(len(methods)):
            for j in range(i + 1, len(methods)):
                a, b2 = methods[i], methods[j]
                diffs.setdefault((a, b2), []).append(vals[a] - vals[b2])

    return {
        "metric": metric_name,
        "higher_is_better": HIGHER_IS_BETTER[metric_name],
        "n_boot": n_boot,
        "valid_replicates": valid,
        "valid_fraction": (valid / n_boot) if n_boot else 0.0,
        "per_method": {m: percentile_ci(np.asarray(per_method[m])) for m in methods},
        "paired_diff": {f"{a}-{b2}": percentile_ci(np.asarray(v)) for (a, b2), v in diffs.items()},
    }


def qa_iid_bootstrap(preds, metric_name, *, n_boot: int = 10_000, seed: int = 0) -> dict:
    """WRONG-by-design QA-i.i.d. bootstrap (resamples QAs independently). Provided ONLY so
    tests/audits can show it disagrees with the image-cluster bootstrap when an image has
    several questions — never use it for inference."""
    if metric_name not in METRICS:
        raise StatisticsError(f"unknown metric {metric_name!r}")
    metric = METRICS[metric_name]
    rng = np.random.default_rng(seed)
    n = len(preds)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        v = metric([preds[i] for i in idx])
        if v is not None:
            vals.append(v)
    return percentile_ci(np.asarray(vals))
