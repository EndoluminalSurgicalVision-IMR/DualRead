"""Endpoint-3 comparator selection + frozen registry (PROTOCOL G).

Copies the frozen rule verbatim (no re-interpretation):
  * candidate allowlist is FIXED = (RLCR, DCPO, VL-Calibration, RAC);
  * reads SLAKE **validation** metrics only;
  * eligibility = accuracy guard (>= same-seed RLVR best accuracy - 1.5pp) with finite metrics;
  * among eligible, the comparator is the LOWEST validation AURC; ties break deterministically
    by fixed allowlist order;
  * fail closed if no eligible comparator;
  * the selection is written ATOMICALLY to ``endpoint3_comparator_registry.json`` with every
    candidate's validation metrics, its exclusion reason, the final comparator, the input
    prediction hash and the selector code hash;
  * once frozen, the test/OOD evaluator only READS this registry — it may never re-select;
  * never define a "strongest baseline" after seeing VQA-RAD.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from .paired_bootstrap import StatisticsError

COMPARATOR_ALLOWLIST: tuple[str, ...] = ("rlcr", "dcpo", "vlcal", "rac")
ACC_GUARD_MARGIN: float = 0.015
_EPS = 1e-12


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def select_endpoint3_comparator(val_metrics_by_method: dict, rlvr_reference_accuracy: float,
                                *, input_pred_hash: str | None = None,
                                selector_code_hash: str | None = None) -> dict:
    """Select the frozen comparator from SLAKE-validation metrics. ``val_metrics_by_method``
    maps method -> {'accuracy':.., 'aurc':..} (its selected-checkpoint validation metrics).
    Fail-closed on a missing/non-finite RLVR reference or an empty eligible set."""
    if not _finite(rlvr_reference_accuracy):
        raise StatisticsError("RLVR reference accuracy missing/non-finite -> fail closed")
    guard = float(rlvr_reference_accuracy) - ACC_GUARD_MARGIN

    candidates = []
    for m in COMPARATOR_ALLOWLIST:
        rec = {"method": m, "accuracy": None, "aurc": None, "eligible": False, "reason": None}
        if m not in val_metrics_by_method:
            rec["reason"] = "absent"
        else:
            met = val_metrics_by_method[m]
            acc, aurc = met.get("accuracy"), met.get("aurc")
            rec["accuracy"], rec["aurc"] = acc, aurc
            if not _finite(acc) or not _finite(aurc):
                rec["reason"] = "non_finite_metric"
            elif acc + _EPS < guard:
                rec["reason"] = "accuracy_guard_failed"
            else:
                rec["eligible"] = True
        candidates.append(rec)

    eligible = [c for c in candidates if c["eligible"]]
    if not eligible:
        raise StatisticsError("no eligible endpoint-3 comparator (accuracy guard) -> fail closed")
    winner = sorted(eligible, key=lambda c: (c["aurc"], COMPARATOR_ALLOWLIST.index(c["method"])))[0]

    return {
        "schema": "endpoint3_comparator_registry_v1",
        "allowlist": list(COMPARATOR_ALLOWLIST),
        "rlvr_reference_accuracy": float(rlvr_reference_accuracy),
        "accuracy_guard_margin": ACC_GUARD_MARGIN,
        "accuracy_guard_threshold": guard,
        "candidates": candidates,
        "comparator": winner["method"],
        "comparator_aurc": winner["aurc"],
        "tie_break": "min AURC, then fixed allowlist order",
        "input_pred_hash": input_pred_hash,
        "selector_code_hash": selector_code_hash,
        "frozen": True,
    }


def write_registry_atomic(path: str | Path, registry: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def load_frozen_comparator(path: str | Path) -> str:
    """READ-ONLY accessor for the test/OOD stage: returns the frozen comparator method.
    Never re-selects; fail-closed if the registry is missing or not frozen."""
    p = Path(path)
    if not p.exists():
        raise StatisticsError(f"comparator registry not found: {p} (must be frozen before test/OOD)")
    reg = json.loads(p.read_text(encoding="utf-8"))
    if not reg.get("frozen") or not reg.get("comparator"):
        raise StatisticsError("comparator registry is not frozen / has no comparator")
    return reg["comparator"]
