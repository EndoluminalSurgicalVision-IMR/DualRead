"""Standard reliability metrics, with the frozen implementation rules.

Inputs everywhere: ``c`` = confidence in [0,1], ``z`` = correctness in {0,1}.
Every metric is recomputed independently on Overall / Open / Closed; never derive a
subgroup value from the Overall number.

Frozen rules:
  * AUROC: score ``c``, label ``z``, confidence ties count 0.5; N/A (None) if the
    subgroup has a single label.
  * ECE-10: fixed equal-width bins ``[0,.1),...,[.9,1]``; ``sum_b (n_b/n)|acc_b-conf_b|``;
    empty bins skipped.
  * Brier: ``mean((c-z)^2)``.
  * AURC: coverage high->low by confidence; equal-confidence forms one tie block;
    trapezoidal integral of the risk-coverage curve.
  * E-AURC: observed AURC minus the AURC of a perfect ranking at the same #errors.
  * HCE@0.9: ``mean(1[c>=0.9 and z==0])`` (mass, not within-subset error rate).
  * oracle coverage@5%-risk: best in-sample confidence threshold (optimistic;
    labelled oracle, never deployable).
  * deployable coverage/risk: threshold chosen ONLY on SLAKE validation, applied
    unchanged; report Clopper-Pearson 95% risk upper bound.
"""

from __future__ import annotations

import numpy as np

NA = None


def _arrays(c, z):
    c = np.asarray(c, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    return c, z


def auroc(c, z) -> float | None:
    """AUROC with tie=0.5. None if only one label present."""
    c, z = _arrays(c, z)
    pos = c[z == 1]
    neg = c[z == 0]
    if len(pos) == 0 or len(neg) == 0:
        return NA
    # rank-based Mann-Whitney U with average ranks handles ties as 0.5.
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = _average_ranks(np.concatenate([pos, neg]))
    r_pos = ranks[: len(pos)].sum()
    u = r_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0        # 1-based average rank
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def brier(c, z) -> float:
    c, z = _arrays(c, z)
    return float(np.mean((c - z) ** 2))


def ece_10(c, z, n_bins: int = 10) -> float:
    """Equal-width ECE with fixed [0,.1),...,[.9,1] bins; empty bins skipped."""
    c, z = _arrays(c, z)
    n = len(c)
    if n == 0:
        return NA
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (c >= lo) & (c < hi) if b < n_bins - 1 else (c >= lo) & (c <= hi)
        nb = int(mask.sum())
        if nb == 0:
            continue
        acc_b = z[mask].mean()
        conf_b = c[mask].mean()
        total += (nb / n) * abs(acc_b - conf_b)
    return float(total)


def reliability_equal_width(c, z, n_bins: int = 15) -> dict:
    """Equal-width reliability bins, including counts for auditable diagrams."""
    c, z = _arrays(c, z)
    if len(c) == 0:
        return {"ece": NA, "requested_bins": n_bins, "occupied_bins": 0, "bins": []}
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins, ece = [], 0.0
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (c >= lo) & (c < hi) if b < n_bins - 1 else (c >= lo) & (c <= hi)
        nb = int(mask.sum())
        if nb == 0:
            continue
        conf = float(c[mask].mean())
        acc = float(z[mask].mean())
        gap = abs(acc - conf)
        ece += (nb / len(c)) * gap
        bins.append({"index": b, "lo": lo, "hi": hi, "n": nb,
                     "confidence": conf, "accuracy": acc, "abs_gap": gap})
    return {"ece": float(ece), "requested_bins": n_bins,
            "occupied_bins": len(bins), "bins": bins}


def reliability_equal_mass(c, z, n_bins: int = 15) -> dict:
    """Tie-preserving approximately equal-mass reliability bins.

    Identical confidence values are an indivisible group. Each group is assigned by its
    cumulative-mass midpoint to one of ``n_bins`` target cells; empty target cells are omitted.
    This avoids the arbitrary within-tie splits produced by ordinary quantile binning.
    """
    c, z = _arrays(c, z)
    n = len(c)
    if n == 0:
        return {"ece": NA, "requested_bins": n_bins, "occupied_bins": 0, "bins": []}
    values = np.unique(c)
    cells: dict[int, list[int]] = {}
    cumulative = 0
    for value in values:
        idx = np.flatnonzero(c == value)
        midpoint = cumulative + 0.5 * len(idx)
        cell = min(n_bins - 1, int(midpoint * n_bins / n))
        cells.setdefault(cell, []).extend(idx.tolist())
        cumulative += len(idx)
    bins, ece = [], 0.0
    for cell in sorted(cells):
        idx = np.asarray(cells[cell], dtype=np.int64)
        conf, acc = float(c[idx].mean()), float(z[idx].mean())
        gap = abs(acc - conf)
        ece += (len(idx) / n) * gap
        bins.append({"index": cell, "lo": float(c[idx].min()), "hi": float(c[idx].max()),
                     "n": int(len(idx)), "confidence": conf, "accuracy": acc,
                     "abs_gap": gap})
    return {"ece": float(ece), "requested_bins": n_bins,
            "occupied_bins": len(bins), "bins": bins}


def murphy_decomposition(c, z) -> dict:
    """Exact-value Murphy decomposition ``BS = REL - RES + UNC``.

    Verbalized confidence is discrete, so each distinct confidence value is its own natural
    forecast group. ``identity_residual`` is exposed and should be numerically zero.
    """
    c, z = _arrays(c, z)
    n = len(c)
    if n == 0:
        return {"brier": NA, "reliability": NA, "resolution": NA,
                "uncertainty": NA, "identity_residual": NA, "groups": []}
    base = float(z.mean())
    rel = res = 0.0
    groups = []
    for value in np.unique(c):
        mask = c == value
        nk = int(mask.sum())
        acc = float(z[mask].mean())
        weight = nk / n
        rel_k = weight * (float(value) - acc) ** 2
        res_k = weight * (acc - base) ** 2
        rel += rel_k
        res += res_k
        groups.append({"confidence": float(value), "n": nk, "accuracy": acc,
                       "weight": weight, "reliability_contribution": rel_k,
                       "resolution_contribution": res_k})
    unc = base * (1.0 - base)
    bs = brier(c, z)
    identity = bs - (rel - res + unc)
    return {"brier": bs, "reliability": float(rel), "resolution": float(res),
            "uncertainty": float(unc), "identity_residual": float(identity),
            "groups": groups}


def auroc_tie_rate(c, z) -> float | None:
    """Probability a random correct/wrong pair has identical confidence."""
    c, z = _arrays(c, z)
    pos, neg = c[z == 1], c[z == 0]
    if len(pos) == 0 or len(neg) == 0:
        return NA
    total = 0
    for value in np.intersect1d(np.unique(pos), np.unique(neg)):
        total += int((pos == value).sum()) * int((neg == value).sum())
    return float(total / (len(pos) * len(neg)))


def confidence_distribution_health(c, confidence_valid=None) -> dict:
    """Support, entropy, and endpoint-mass diagnostics for verbalized confidence."""
    c = np.asarray(c, dtype=np.float64)
    if len(c) == 0:
        return {"n": 0, "unique_values": 0, "entropy_bits": NA,
                "entropy_normalized_log2_101": NA, "endpoint_mass": NA,
                "largest_value_mass": NA, "valid_unique_values": 0}
    values, counts = np.unique(c, return_counts=True)
    p = counts / counts.sum()
    entropy = float(-(p * np.log2(p)).sum())
    valid_unique = len(values)
    if confidence_valid is not None:
        valid = np.asarray(confidence_valid, dtype=bool)
        valid_unique = int(len(np.unique(c[valid]))) if valid.any() else 0
    return {
        "n": int(len(c)),
        "unique_values": int(len(values)),
        "valid_unique_values": valid_unique,
        "entropy_bits": entropy,
        "entropy_normalized_log2_101": float(entropy / np.log2(101.0)),
        "endpoint_mass": float(np.mean((c == 0.0) | (c == 1.0))),
        "largest_value_mass": float(counts.max() / len(c)),
        "value_counts": {str(float(v)): int(k) for v, k in zip(values, counts)},
    }


def confident_hallucination(c, z, thresh: float = 0.9) -> dict:
    """High-confidence error mass/rate and mean confidence among all errors."""
    c, z = _arrays(c, z)
    high = c >= thresh
    wrong = z == 0
    n_high = int(high.sum())
    n_wrong = int(wrong.sum())
    return {
        "threshold": float(thresh),
        "mass": float(np.mean(high & wrong)) if len(c) else NA,
        "conditional_error_rate": (float(np.mean(wrong[high])) if n_high else NA),
        "mean_confidence_given_wrong": (float(np.mean(c[wrong])) if n_wrong else NA),
        "n_high_confidence": n_high,
        "n_wrong": n_wrong,
        "n_high_confidence_wrong": int((high & wrong).sum()),
    }


def hce_at(c, z, thresh: float = 0.9) -> float:
    """High-confidence-error mass: mean(1[c>=thresh and z==0])."""
    c, z = _arrays(c, z)
    return float(np.mean((c >= thresh) & (z == 0)))


def _risk_coverage_points(c, z):
    """Build (coverage, risk) points, confidence high->low, ties as one block."""
    c, z = _arrays(c, z)
    n = len(c)
    order = np.argsort(-c, kind="mergesort")
    cs, zs = c[order], z[order]
    coverages, risks = [0.0], [0.0]
    i, cum_err, cum_n = 0, 0.0, 0
    while i < n:
        j = i
        while j + 1 < n and cs[j + 1] == cs[i]:
            j += 1
        block = zs[i:j + 1]
        cum_err += float((block == 0).sum())
        cum_n += len(block)
        coverages.append(cum_n / n)
        risks.append(cum_err / cum_n)
        i = j + 1
    return np.array(coverages), np.array(risks)


def aurc(c, z) -> float:
    """Trapezoidal area under the risk-coverage curve."""
    cov, risk = _risk_coverage_points(c, z)
    return float(np.trapz(risk, cov))


def aurc_optimal(z) -> float:
    """AURC of a perfect ranking (all correct ranked above all wrong)."""
    z = np.asarray(z, dtype=np.float64)
    # perfect score: correct get high score, wrong get low; no ties within groups.
    score = z + np.linspace(0, 1e-6, len(z))  # deterministic tiny jitter, correct first
    return aurc(score, z)


def e_aurc(c, z) -> float:
    """Excess AURC = observed AURC - optimal AURC at the same error count."""
    return float(aurc(c, z) - aurc_optimal(z))


def oracle_coverage_at_risk(c, z, risk: float = 0.05) -> float:
    """Max coverage whose in-sample (confidence-ranked) risk <= ``risk``.

    Optimistic: the operating threshold is picked on this very set. Report only as
    an oracle upper bound, never as deployable."""
    cov, rk = _risk_coverage_points(c, z)
    ok = cov[1:][rk[1:] <= risk + 1e-12]
    return float(ok.max()) if len(ok) else 0.0


def select_threshold_at_risk(c_val, z_val, risk: float = 0.05,
                             certified: bool = True) -> float:
    """Choose the deployable confidence threshold on VALIDATION only.

    Certified: the largest-coverage cutoff tau such that the
    one-sided Clopper-Pearson UPPER bound on the selected-set error rate is
    <= ``risk`` (not merely empirical risk <= risk). Set ``certified=False`` for the
    weaker empirical-risk rule (then results may only be called "empirical
    coverage@risk", never certified/control). Returns +inf if nothing qualifies.

    Feasibility floor at risk=5%: retained n >= 59 (0 err), 93 (1 err), 124 (2 err).
    """
    c, z = _arrays(c_val, z_val)
    taus = np.unique(c)[::-1]      # high -> low
    best = np.inf
    for tau in taus:
        sel = c >= tau
        n_sel = int(sel.sum())
        if n_sel == 0:
            continue
        errors = int((z[sel] == 0).sum())
        if certified:
            ok = clopper_pearson_upper(errors, n_sel, alpha=0.05) <= risk + 1e-12
        else:
            ok = (errors / n_sel) <= risk + 1e-12
        if ok:
            best = float(tau)      # scan all cutoffs; feasibility is not monotone in coverage
    return best


def deployable_coverage_risk(c, z, threshold: float) -> dict:
    """Coverage / risk (+ Clopper-Pearson 95% upper bound) at a fixed threshold."""
    c, z = _arrays(c, z)
    sel = c >= threshold
    n_sel = int(sel.sum())
    coverage = n_sel / len(c) if len(c) else 0.0
    if n_sel == 0:
        return {"coverage": 0.0, "risk": NA, "risk_cp_upper95": NA, "n_selected": 0}
    errors = int((z[sel] == 0).sum())
    risk = errors / n_sel
    return {
        "coverage": coverage,
        "risk": risk,
        "risk_cp_upper95": clopper_pearson_upper(errors, n_sel),
        "n_selected": n_sel,
    }


def clopper_pearson_upper(errors: int, n: int, alpha: float = 0.05) -> float:
    """Clopper-Pearson (exact) upper confidence bound on the error rate."""
    import math

    if n == 0:
        return NA
    if errors < 0 or errors > n:
        raise ValueError(f"errors must be in [0, n], got errors={errors}, n={n}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if errors == n:
        return 1.0
    # Closed form for the important zero-error certification boundary.  The old normal
    # approximation returned exactly zero here when scipy was absent, silently certifying tiny
    # samples; CP is 1 - alpha**(1/n), which is strictly positive.
    if errors == 0:
        return float(1.0 - alpha ** (1.0 / n))
    try:
        from scipy.stats import beta
        return float(beta.ppf(1 - alpha, errors + 1, n - errors))
    except Exception:
        # Exact-distribution stdlib fallback: invert P_p[X <= errors] = alpha by bisection.
        # Log-sum-exp keeps the binomial CDF stable without silently switching to a normal
        # approximation.  scipy remains the fast path in the evaluation environment.
        def binom_cdf(k: int, p: float) -> float:
            if p <= 0.0:
                return 1.0
            if p >= 1.0:
                return 0.0
            lp, lq = math.log(p), math.log1p(-p)
            logs = [
                math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                + j * lp + (n - j) * lq
                for j in range(k + 1)
            ]
            pivot = max(logs)
            return float(math.exp(pivot) * sum(math.exp(x - pivot) for x in logs))

        lo, hi = errors / n, 1.0
        for _ in range(70):
            mid = (lo + hi) / 2.0
            if binom_cdf(errors, mid) > alpha:
                lo = mid
            else:
                hi = mid
        return float((lo + hi) / 2.0)


def all_reliability_metrics(c, z, threshold: float | None = None) -> dict:
    """Bundle every reliability metric for one (sub)group."""
    c, z = _arrays(c, z)
    out = {
        "n": int(len(c)),
        "accuracy": float(z.mean()) if len(z) else NA,
        "auroc": auroc(c, z),
        "ece_10": ece_10(c, z),
        "brier": brier(c, z) if len(c) else NA,
        "aurc": aurc(c, z) if len(c) else NA,
        "e_aurc": e_aurc(c, z) if len(c) else NA,
        "hce_0.9": hce_at(c, z, 0.9) if len(c) else NA,
        "oracle_cov@5risk": oracle_coverage_at_risk(c, z, 0.05) if len(c) else NA,
    }
    if threshold is not None:
        out["deployable@val_threshold"] = deployable_coverage_risk(c, z, threshold)
    return out
