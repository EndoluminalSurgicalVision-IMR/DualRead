"""Selective prediction: oracle vs certified deployable coverage.

Two clearly separated notions (never conflated):
  * ``oracle_coverage_at_risk`` — optimistic, in-sample empirical coverage whose operating
    threshold is picked on the very set being scored. Report only as an oracle upper bound.
  * ``certified_coverage_at_risk`` — the deployable rule: the largest coverage whose selected
    set has a one-sided Clopper-Pearson UCB95 on the error rate <= ``risk``.

Frozen certified rule (fixes the v1 early-exit bug):
  * sort by confidence descending; a set of equal confidences is accepted or rejected as a
    whole (ties are NEVER split);
  * for every unique threshold tau, the candidate set is exactly {c >= tau} (a full prefix
    of confidence-sorted rows with the tie block intact);
  * compute the one-sided CP UCB95 for each candidate prefix;
  * **scan ALL candidates** (the feasible set is not a prefix because adding lower-confidence
    rows can raise or lower the UCB — do NOT stop at the first failure);
  * return the MAX coverage among candidates with UCB95(risk) <= ``risk``;
  * if no non-empty set qualifies, coverage = 0.

Torch-free; reuses ``evaluation.metrics.clopper_pearson_upper``. No evaluator code is edited.
"""

from __future__ import annotations

import numpy as np

from ..evaluation.metrics import clopper_pearson_upper, oracle_coverage_at_risk  # noqa: F401

_EPS = 1e-12


def certified_coverage_at_risk(c, z, risk: float = 0.05, alpha: float = 0.05) -> dict:
    """Max coverage whose selected set has CP UCB95(error) <= ``risk`` (scans all thresholds)."""
    c = np.asarray(c, dtype=np.float64)
    z = np.asarray(z, dtype=np.int64)
    n = len(c)
    best = {"coverage": 0.0, "threshold": float("inf"), "n_selected": 0,
            "errors": 0, "ucb95": None, "feasible": False, "risk": risk, "alpha": alpha}
    if n == 0:
        return best
    for tau in np.unique(c)[::-1]:                       # high -> low; ties kept whole
        sel = c >= tau                                   # full confidence-sorted prefix
        n_sel = int(sel.sum())
        if n_sel == 0:
            continue
        errors = int((z[sel] == 0).sum())
        ucb = clopper_pearson_upper(errors, n_sel, alpha)
        if ucb is None:
            continue
        if ucb <= risk + _EPS:
            cov = n_sel / n
            if cov > best["coverage"] + _EPS:            # scan ALL; keep the maximum coverage
                best = {"coverage": cov, "threshold": float(tau), "n_selected": n_sel,
                        "errors": errors, "ucb95": float(ucb), "feasible": True,
                        "risk": risk, "alpha": alpha}
    return best


def deployable_threshold_from_validation(c_val, z_val, risk: float = 0.05,
                                         alpha: float = 0.05) -> float:
    """Frozen deployable confidence threshold chosen ON VALIDATION ONLY via the certified
    rule. Apply this returned tau unchanged to test / OOD. Returns +inf (select nothing) if
    no set qualifies."""
    r = certified_coverage_at_risk(c_val, z_val, risk, alpha)
    return r["threshold"] if r["feasible"] else float("inf")


def apply_threshold(c, z, threshold: float) -> dict:
    """Coverage / empirical risk / CP UCB95 of applying a FIXED (validation-derived)
    threshold to a new set. ``threshold`` never re-optimised here."""
    c = np.asarray(c, dtype=np.float64)
    z = np.asarray(z, dtype=np.int64)
    sel = c >= threshold
    n_sel = int(sel.sum())
    cov = n_sel / len(c) if len(c) else 0.0
    if n_sel == 0:
        return {"coverage": 0.0, "risk": None, "risk_ucb95": None, "n_selected": 0}
    errors = int((z[sel] == 0).sum())
    return {"coverage": cov, "risk": errors / n_sel,
            "risk_ucb95": clopper_pearson_upper(errors, n_sel, alpha=0.05),
            "n_selected": n_sel}
