"""Offline checkpoint selection.

All runs train with ``val_freq=-1``; selection is done AFTER training by evaluating
the saved epoch checkpoints on SLAKE **validation** and applying the frozen selection
rule here. This module is the *pure* selection core: it consumes already-computed
per-checkpoint validation metrics and produces a deterministic decision. It imports
no torch / transformers, so it runs in the pure-logic parity env and is fully
testable with synthetic fixtures.

Frozen rules (locked 2026-07-13):

* **Candidates are exactly {39, 78, 117}.** Missing, duplicate, or non-finite
  metric -> :class:`SelectionError` (fail closed). Never silently default to 39/117.
* **Accuracy guard, non-circular definition.**
  ``A_ref,s = max_{t in {39,78,117}} Acc(RLVR_{s,t})`` and every candidate of every
  method (RLVR included) must satisfy ``Acc_{m,s,t} >= A_ref,s - 0.015`` to be eligible.
* **Selection order among eligible (frozen):** minimise validation AURC ->
  maximise pair-weighted within-family AUROC (``fm_audit.fm_decomposition().auc_w``)
  -> minimise the *positive* Brier score ``mean((c-z)^2)`` (NOT the negative training
  reward). Full ties on all three -> earliest ``global_step``; the rule has no finer
  mechanical tie-break, and that is frozen here.
* **No eligible candidate:** select the highest validation-accuracy checkpoint (tie ->
  earliest step) for full reporting, but set ``accuracy_guard_failed = true``; this is a
  capability failure, never dressed up as passing the guard.
* The placeholder ``checkpoint_tracker.json`` fields are NOT read; the selector
  atomically writes the authoritative record and rewrites the tracker.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

REQUIRED_STEPS: tuple[int, ...] = (39, 78, 117)
ACC_GUARD_MARGIN: float = 0.015
_EPS: float = 1e-12


class SelectionError(Exception):
    """Fail-closed error: the candidate set is structurally invalid (missing /
    duplicate / non-finite metric / missing RLVR reference). Never resolved by a
    default choice."""


@dataclass(frozen=True)
class CandidateMetrics:
    """Validation metrics for one saved checkpoint. ``brier`` is the positive
    Brier score ``mean((c-z)^2)`` (lower better), NOT the negative reward."""

    step: int
    accuracy: float
    aurc: float
    within_family_auroc: float | None
    brier: float
    checkpoint_path: str | None = None


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _validate_candidates(candidates: Iterable[CandidateMetrics]) -> dict[int, CandidateMetrics]:
    """Return {step: CandidateMetrics} or raise SelectionError (fail closed)."""
    by_step: dict[int, CandidateMetrics] = {}
    for c in candidates:
        if c.step in by_step:
            raise SelectionError(f"duplicate candidate for step {c.step} -> fail closed")
        by_step[c.step] = c
    steps = tuple(sorted(by_step))
    if steps != REQUIRED_STEPS:
        raise SelectionError(
            f"candidate steps {steps} != required {REQUIRED_STEPS} "
            f"(missing/extra/unloadable -> fail closed; never default to 39/117)")
    for step in REQUIRED_STEPS:
        c = by_step[step]
        for name, val in (("accuracy", c.accuracy), ("aurc", c.aurc),
                          ("brier", c.brier), ("within_family_auroc", c.within_family_auroc)):
            if not _finite(val):
                raise SelectionError(f"non-finite {name}={val!r} at step {step} -> fail closed")
    return by_step


def rvlr_reference_accuracy(rvlr_candidates: Iterable[CandidateMetrics] | None) -> float:
    """A_ref,s = max accuracy over the RLVR run's three checkpoints (fail closed if
    the RLVR candidate set is missing / incomplete / non-finite)."""
    if rvlr_candidates is None:
        raise SelectionError("RLVR reference missing -> fail closed")
    by_step = _validate_candidates(rvlr_candidates)
    return max(by_step[s].accuracy for s in REQUIRED_STEPS)


REQUIRED_FINAL_STEP = 117


def check_run_acceptance(*, per_step: dict, completion: dict | None) -> tuple[bool, list[str]]:
    """Pure infrastructure-acceptance gate for a run whose checkpoints will feed selection.

    A run is accepted ONLY IF (a) all three {39,78,117} checkpoints are loadable with finite
    metrics AND (b) it carries an atomic **completion certificate** with
    ``status=="SUCCESS" AND exit_code==0 AND global_step==117`` (and, for a provenance-gated
    run that also has ``accepted_as_formal``, that flag is True). No certificate ->
    ``UNCERTIFIED`` -> rejected. ``last_global_step==117`` alone is NOT accepted: a single-run
    can crash after writing the step-117 checkpoint but before a clean exit, so only a cert
    written *after the process returns* proves success. This covers the whole 27-run matrix,
    not just the provenance-gated RLVR-43 attempt2.

    Metric finiteness is (also) checked here per checkpoint; the completion certificate is a
    training-completion signal only and never substitutes for the per-checkpoint finiteness
    check. ``per_step``: {step -> {'loadable': bool, 'metrics_finite': bool}} for {39,78,117}.
    ``completion``: the normalized cert dict (status/exit_code/global_step[/accepted_as_formal])
    or None. Returns (accepted, reasons)."""
    reasons: list[str] = []
    ok = True
    for t in REQUIRED_STEPS:
        s = per_step.get(t) or per_step.get(str(t)) or {}
        if not s.get("loadable"):
            ok = False; reasons.append(f"step{t}_not_loadable")
        if not s.get("metrics_finite"):
            ok = False; reasons.append(f"step{t}_metrics_not_finite")
    if completion is None or not isinstance(completion, dict):
        reasons.append("UNCERTIFIED_no_completion_certificate")
        return False, reasons
    if completion.get("status") != "SUCCESS":
        ok = False; reasons.append(f"status={completion.get('status')!r}!=SUCCESS")
    if completion.get("exit_code") != 0:
        ok = False; reasons.append(f"exit_code={completion.get('exit_code')!r}!=0")
    if completion.get("global_step") != REQUIRED_FINAL_STEP:
        ok = False; reasons.append(f"global_step={completion.get('global_step')!r}!=117")
    if "accepted_as_formal" in completion and completion.get("accepted_as_formal") is not True:
        ok = False; reasons.append("accepted_as_formal!=true")
    return ok, reasons


def _decisive_criterion(by_step: dict[int, CandidateMetrics], ranking: list[int]) -> str:
    """Which frozen criterion separated the winner from the runner-up."""
    if len(ranking) == 1:
        return "sole_eligible"
    a, b = by_step[ranking[0]], by_step[ranking[1]]
    if a.aurc != b.aurc:
        return "aurc"
    if a.within_family_auroc != b.within_family_auroc:
        return "within_family_auroc"
    if a.brier != b.brier:
        return "brier"
    return "earliest_step_full_tie"


def select_checkpoint(candidates: Iterable[CandidateMetrics], rvlr_reference: float,
                      *, method: str | None = None, seed: int | None = None) -> dict:
    """Apply the frozen selection rule. Deterministic; raises SelectionError (fail closed)
    on a structurally invalid candidate set or a missing/non-finite RLVR reference."""
    if not _finite(rvlr_reference):
        raise SelectionError(f"RLVR reference {rvlr_reference!r} missing/non-finite -> fail closed")
    by_step = _validate_candidates(candidates)

    guard_threshold = float(rvlr_reference) - ACC_GUARD_MARGIN
    eligible = {s: (by_step[s].accuracy + _EPS) >= guard_threshold for s in REQUIRED_STEPS}
    eligible_steps = [s for s in REQUIRED_STEPS if eligible[s]]

    if eligible_steps:
        ranking = sorted(
            eligible_steps,
            key=lambda s: (by_step[s].aurc, -float(by_step[s].within_family_auroc),
                           by_step[s].brier, s),
        )
        selected_step = ranking[0]
        accuracy_guard_failed = False
        decisive = _decisive_criterion(by_step, ranking)
        selection_reason = ("eligible: min AURC -> max within-family AUROC -> min Brier "
                            f"-> earliest step; decisive={decisive}")
    else:
        # Capability failure: highest validation accuracy, ties -> earliest step.
        ranking = sorted(REQUIRED_STEPS, key=lambda s: (-by_step[s].accuracy, s))
        selected_step = ranking[0]
        accuracy_guard_failed = True
        decisive = "max_accuracy(capability_failure)"
        selection_reason = ("NO eligible candidate: accuracy guard failed for all steps; "
                            "highest validation accuracy selected for reporting only")

    selected = by_step[selected_step]
    return {
        "method": method,
        "seed": seed,
        "rvlr_reference_accuracy": float(rvlr_reference),
        "acc_guard_margin": ACC_GUARD_MARGIN,
        "guard_threshold": guard_threshold,
        "required_steps": list(REQUIRED_STEPS),
        "candidates": [
            {
                "step": s,
                "accuracy": by_step[s].accuracy,
                "aurc": by_step[s].aurc,
                "within_family_auroc": by_step[s].within_family_auroc,
                "brier": by_step[s].brier,
                "eligible": eligible[s],
                "checkpoint_path": by_step[s].checkpoint_path,
            }
            for s in REQUIRED_STEPS
        ],
        "eligible_ranking": ranking if eligible_steps else [],
        "accuracy_guard_failed": accuracy_guard_failed,
        "selected_step": selected_step,
        "selected_checkpoint": selected.checkpoint_path,
        "decisive_criterion": decisive,
        "selection_reason": selection_reason,
    }


def write_json_atomic(path: str | Path, obj: dict) -> None:
    """Deterministic, atomic write (write temp in same dir + os.replace)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
                   encoding="utf-8")
    os.replace(tmp, p)


def rewrite_checkpoint_tracker(tracker_path: str | Path, result: dict) -> None:
    """Rewrite checkpoint_tracker.json from the real selection (never reads the old
    placeholder fields). Atomic."""
    selected = next(c for c in result["candidates"] if c["step"] == result["selected_step"])
    tracker = {
        "selector": "offline_val_selection",
        "best_global_step": result["selected_step"],
        "best_checkpoint": result["selected_checkpoint"],
        "best_val_accuracy": selected["accuracy"],
        "best_val_aurc": selected["aurc"],
        "best_val_within_family_auroc": selected["within_family_auroc"],
        "best_val_brier": selected["brier"],
        "accuracy_guard_failed": result["accuracy_guard_failed"],
        "rvlr_reference_accuracy": result["rvlr_reference_accuracy"],
        "selection_reason": result["selection_reason"],
        "placeholder_fields_ignored": True,
    }
    write_json_atomic(tracker_path, tracker)
