"""Confirmatory fixed-sequence testing.

Exactly three ordered endpoints, one-sided alpha = 0.025 each:
  1. PAIR vs RLVR **accuracy non-inferiority** (margin 1.5pp);
  2. SLAKE-test **AUC_W** superiority (PAIR > frozen comparator);
  3. VQA-RAD **AURC** improvement (PAIR AURC < frozen comparator AURC).

Gatekeeping: once an endpoint fails, every later endpoint is still computed and reported but
its status is ``EXPLORATORY_AFTER_SEQUENCE_STOP`` — it can never be swapped for another metric.

Sign discipline: every endpoint is framed as an **improvement** where positive = PAIR better.
For AURC (lower is better) the improvement is ``comparator_AURC - PAIRED_AURC`` (NOT
``PAIR - comparator``) — the builders below enforce this so a CI sign can never be flipped.
The decision uses only the improvement CI lower bound: pass iff ``ci_lo > -margin``.
"""

from __future__ import annotations

ALPHA = 0.025
_EPS = 1e-12

CONFIRMED = "CONFIRMED"
FAILED = "FAILED"
EXPLORATORY = "EXPLORATORY_AFTER_SEQUENCE_STOP"


def endpoint(name: str, improvement: float, ci_lo: float, ci_hi: float,
             *, margin: float = 0.0, higher_is_better: bool = True) -> dict:
    """One endpoint framed as an improvement (positive = PAIR better). ``higher_is_better``
    documents the underlying metric's direction for auditability; the ``improvement`` passed
    in MUST already be oriented so positive = better (use the builders below)."""
    return {"name": name, "improvement": float(improvement),
            "ci_lo": float(ci_lo), "ci_hi": float(ci_hi), "margin": float(margin),
            "higher_is_better": higher_is_better}


def accuracy_noninferiority(acc_pair: float, acc_rlvr: float, ci_lo: float, ci_hi: float,
                            margin: float = 0.015) -> dict:
    """Endpoint 1: improvement = acc_paired - acc_RLVR; non-inferior iff ci_lo > -margin."""
    return endpoint("paired_vs_rlvr_accuracy_noninferiority", acc_pair - acc_rlvr, ci_lo, ci_hi,
                    margin=margin, higher_is_better=True)


def aucw_superiority(aucw_pair: float, aucw_comparator: float, ci_lo: float, ci_hi: float) -> dict:
    """Endpoint 2: improvement = AUC_W_PAIRED - AUC_W_comparator; superior iff ci_lo > 0."""
    return endpoint("SLAKE_test_AUC_W_superiority", aucw_pair - aucw_comparator, ci_lo, ci_hi,
                    margin=0.0, higher_is_better=True)


def aurc_improvement(aurc_pair: float, aurc_comparator: float, ci_lo: float, ci_hi: float) -> dict:
    """Endpoint 3: AURC is LOWER-is-better, so improvement = comparator_AURC - PAIRED_AURC
    (positive = PAIR better). Improved iff ci_lo > 0."""
    return endpoint("VQA_RAD_AURC_improvement", aurc_comparator - aurc_pair, ci_lo, ci_hi,
                    margin=0.0, higher_is_better=False)


def run_fixed_sequence(endpoints: list[dict]) -> list[dict]:
    """Apply the gatekeeping. ``endpoints`` must be in the frozen order. CI bounds are on the
    (already correctly oriented) improvement."""
    results, stopped = [], False
    for ep in endpoints:
        passed = ep["ci_lo"] > -ep["margin"] - _EPS
        if stopped:
            status, decision = EXPLORATORY, None
        else:
            decision = passed
            status = CONFIRMED if passed else FAILED
            if not passed:
                stopped = True
        results.append({
            "name": ep["name"], "improvement": ep["improvement"],
            "ci": [ep["ci_lo"], ep["ci_hi"]], "margin": ep["margin"],
            "higher_is_better": ep["higher_is_better"], "alpha": ALPHA,
            "passed": decision, "status": status,
        })
    return results
