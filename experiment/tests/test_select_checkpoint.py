"""Offline checkpoint-selection tests (2026-07-13 correction).

Synthetic metrics fixtures only -- no real validation results are computed here
(that happens later, once, with this frozen code on the 12 trained checkpoints).
"""
from src.evaluation import metrics as M
from src.evaluation import checkpoint_eval as CE
from src.evaluation.select_checkpoint import (
    CandidateMetrics, SelectionError, REQUIRED_STEPS, ACC_GUARD_MARGIN,
    select_checkpoint, rvlr_reference_accuracy, check_run_acceptance,
)


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"expected {exc.__name__}, got {type(e).__name__}: {e}")
    raise AssertionError(f"expected {exc.__name__}, nothing raised")


def _cand(step, acc, aurc, wf, brier):
    return CandidateMetrics(step, acc, aurc, wf, brier, checkpoint_path=f"ckpt/global_step_{step}/actor")


# --------------------------------------------------------------------------- #
# 1. Normal selection: min validation AURC among eligible.
# --------------------------------------------------------------------------- #
def test_normal_selection_min_aurc():
    cands = [_cand(39, 0.70, 0.30, 0.60, 0.20),
             _cand(78, 0.70, 0.25, 0.55, 0.18),   # min AURC
             _cand(117, 0.70, 0.28, 0.70, 0.15)]
    r = select_checkpoint(cands, rvlr_reference=0.70, method="rlcr", seed=43)
    assert r["selected_step"] == 78
    assert r["decisive_criterion"] == "aurc"
    assert r["accuracy_guard_failed"] is False
    assert all(c["eligible"] for c in r["candidates"])
    assert r["selected_checkpoint"].endswith("global_step_78/actor")


# --------------------------------------------------------------------------- #
# 2. Accuracy guard boundary EXACTLY 1.5pp is eligible; just below is not.
# --------------------------------------------------------------------------- #
def test_accuracy_guard_boundary_exact_1p5():
    ref = 0.70
    guard = ref - ACC_GUARD_MARGIN                     # 0.685
    cands = [_cand(39, guard, 0.10, 0.60, 0.20),       # exactly on boundary, best AURC
             _cand(78, 0.70, 0.20, 0.60, 0.20),
             _cand(117, 0.70, 0.20, 0.60, 0.20)]
    r = select_checkpoint(cands, rvlr_reference=ref)
    assert r["candidates"][0]["eligible"] is True       # boundary included (>=)
    assert r["selected_step"] == 39


def test_accuracy_guard_just_below_excluded():
    ref = 0.70
    below = ref - ACC_GUARD_MARGIN - 2e-4               # 0.6848, just under
    cands = [_cand(39, below, 0.01, 0.99, 0.01),        # best on every metric but INELIGIBLE
             _cand(78, 0.70, 0.20, 0.60, 0.20),
             _cand(117, 0.70, 0.25, 0.60, 0.20)]
    r = select_checkpoint(cands, rvlr_reference=ref)
    assert r["candidates"][0]["eligible"] is False
    assert r["selected_step"] == 78                     # not the excluded best-metric step


# --------------------------------------------------------------------------- #
# 3. Brier SIGN: select the smallest POSITIVE Brier, not the largest (neg reward).
# --------------------------------------------------------------------------- #
def test_brier_sign_min_positive():
    # aurc + within-family tied -> Brier decides. If someone (wrongly) selected by
    # the negative training reward (-brier), they'd pick brier=0.30. Correct = 0.10.
    cands = [_cand(39, 0.70, 0.25, 0.60, 0.30),
             _cand(78, 0.70, 0.25, 0.60, 0.10),   # smallest positive Brier
             _cand(117, 0.70, 0.25, 0.60, 0.20)]
    r = select_checkpoint(cands, rvlr_reference=0.70)
    assert r["selected_step"] == 78
    assert r["decisive_criterion"] == "brier"
    sel = next(c for c in r["candidates"] if c["step"] == r["selected_step"])
    assert sel["brier"] == 0.10


# --------------------------------------------------------------------------- #
# 4. No eligible candidate -> highest val accuracy, accuracy_guard_failed=True.
# --------------------------------------------------------------------------- #
def test_no_eligible_capability_failure():
    ref = 0.80                                    # guard 0.785; none reach it
    cands = [_cand(39, 0.60, 0.10, 0.60, 0.10),
             _cand(78, 0.70, 0.40, 0.60, 0.40),   # highest accuracy
             _cand(117, 0.65, 0.05, 0.99, 0.01)]  # best metrics but lower accuracy
    r = select_checkpoint(cands, rvlr_reference=ref)
    assert r["accuracy_guard_failed"] is True
    assert r["selected_step"] == 78               # highest accuracy, NOT best-metric 117
    assert all(c["eligible"] is False for c in r["candidates"])
    assert r["eligible_ranking"] == []


# --------------------------------------------------------------------------- #
# 5. Non-finite metrics -> fail closed (never default to 39/117).
# --------------------------------------------------------------------------- #
def test_nan_inf_none_fail_closed():
    base = [_cand(78, 0.70, 0.20, 0.60, 0.20), _cand(117, 0.70, 0.25, 0.60, 0.20)]
    _raises(SelectionError, select_checkpoint,
            [_cand(39, 0.70, float("nan"), 0.60, 0.20)] + base, 0.70)
    _raises(SelectionError, select_checkpoint,
            [_cand(39, 0.70, 0.20, 0.60, float("inf"))] + base, 0.70)
    _raises(SelectionError, select_checkpoint,
            [_cand(39, 0.70, 0.20, None, 0.20)] + base, 0.70)     # within-family None


# --------------------------------------------------------------------------- #
# 6. Missing / extra / duplicate candidate steps -> fail closed.
# --------------------------------------------------------------------------- #
def test_missing_extra_duplicate_fail_closed():
    _raises(SelectionError, select_checkpoint,
            [_cand(39, 0.7, 0.2, 0.6, 0.2), _cand(78, 0.7, 0.2, 0.6, 0.2)], 0.70)  # missing 117
    _raises(SelectionError, select_checkpoint,
            [_cand(39, 0.7, 0.2, 0.6, 0.2), _cand(78, 0.7, 0.2, 0.6, 0.2),
             _cand(117, 0.7, 0.2, 0.6, 0.2), _cand(150, 0.7, 0.2, 0.6, 0.2)], 0.70)  # extra 150
    _raises(SelectionError, select_checkpoint,
            [_cand(39, 0.7, 0.2, 0.6, 0.2), _cand(39, 0.7, 0.2, 0.6, 0.2),
             _cand(117, 0.7, 0.2, 0.6, 0.2)], 0.70)  # duplicate 39


# --------------------------------------------------------------------------- #
# 7. RLVR reference missing / incomplete / non-finite -> fail closed.
# --------------------------------------------------------------------------- #
def test_rvlr_reference_missing():
    good = [_cand(39, 0.7, 0.2, 0.6, 0.2), _cand(78, 0.7, 0.2, 0.6, 0.2),
            _cand(117, 0.7, 0.2, 0.6, 0.2)]
    _raises(SelectionError, select_checkpoint, good, None)          # None ref
    _raises(SelectionError, select_checkpoint, good, float("nan"))  # nan ref
    _raises(SelectionError, rvlr_reference_accuracy, None)          # missing RLVR run
    _raises(SelectionError, rvlr_reference_accuracy,               # incomplete RLVR run
            [_cand(39, 0.7, 0.2, 0.6, 0.2), _cand(78, 0.7, 0.2, 0.6, 0.2)])
    # valid RLVR reference = max accuracy over its three checkpoints
    ref = rvlr_reference_accuracy([_cand(39, 0.61, 0.2, 0.6, 0.2),
                                   _cand(78, 0.66, 0.2, 0.6, 0.2),
                                   _cand(117, 0.64, 0.2, 0.6, 0.2)])
    assert ref == 0.66


# --------------------------------------------------------------------------- #
# 8. Full tie on all metrics -> earliest global_step.
# --------------------------------------------------------------------------- #
def test_full_tie_earliest_step():
    cands = [_cand(39, 0.70, 0.20, 0.60, 0.20),
             _cand(78, 0.70, 0.20, 0.60, 0.20),
             _cand(117, 0.70, 0.20, 0.60, 0.20)]
    r = select_checkpoint(cands, rvlr_reference=0.70)
    assert r["selected_step"] == 39
    assert r["decisive_criterion"] == "earliest_step_full_tie"


# --------------------------------------------------------------------------- #
# 9. Determinism: same inputs (any order) -> identical result.
# --------------------------------------------------------------------------- #
def test_deterministic_and_order_independent():
    cands = [_cand(39, 0.70, 0.30, 0.60, 0.20),
             _cand(78, 0.70, 0.25, 0.55, 0.18),
             _cand(117, 0.70, 0.28, 0.70, 0.15)]
    r1 = select_checkpoint(cands, rvlr_reference=0.70, method="rlcr", seed=43)
    r2 = select_checkpoint(list(reversed(cands)), rvlr_reference=0.70, method="rlcr", seed=43)
    assert r1 == r2
    assert [c["step"] for c in r1["candidates"]] == list(REQUIRED_STEPS)


# --------------------------------------------------------------------------- #
# metrics_for_selection + zero-touch guard (torch-free path).
# --------------------------------------------------------------------------- #
def test_metrics_for_selection_positive_brier_and_within_family():
    preds = [{"c": 0.9, "z": 1, "family": "organ"},
             {"c": 0.2, "z": 0, "family": "organ"},
             {"c": 0.8, "z": 1, "family": "modality"},
             {"c": 0.3, "z": 0, "family": "modality"}]
    m = CE.metrics_for_selection(preds)
    assert m["accuracy"] == 0.5
    assert abs(m["brier"] - M.brier([0.9, 0.2, 0.8, 0.3], [1, 0, 1, 0])) < 1e-12
    assert m["within_family_auroc"] is not None and 0.0 <= m["within_family_auroc"] <= 1.0


def test_metrics_single_label_within_family_none():
    preds = [{"c": 0.9, "z": 1, "family": "organ"}, {"c": 0.8, "z": 1, "family": "organ"}]
    assert CE.metrics_for_selection(preds)["within_family_auroc"] is None
    _raises(SelectionError, CE.metrics_for_selection, [])


def _ok_per_step():
    return {t: {"loadable": True, "metrics_finite": True} for t in REQUIRED_STEPS}


def _prov_cert(accepted=True, status="SUCCESS", exit_code=0, global_step=117):
    # provenance-gated cert (RLVR-43 attempt2): includes accepted_as_formal
    return {"status": status, "exit_code": exit_code, "global_step": global_step,
            "accepted_as_formal": accepted}


def _run_cert(status="SUCCESS", exit_code=0, global_step=117):
    # run_completion.json cert (the other 26 runs): no accepted_as_formal key
    return {"status": status, "exit_code": exit_code, "global_step": global_step}


def test_run_acceptance_cert_pass_both_kinds():
    assert check_run_acceptance(per_step=_ok_per_step(), completion=_prov_cert()) == (True, [])
    assert check_run_acceptance(per_step=_ok_per_step(), completion=_run_cert()) == (True, [])


def test_run_acceptance_uncertified_rejected():
    # No completion certificate at all -> UNCERTIFIED (last_global_step is NOT a substitute).
    ok, reasons = check_run_acceptance(per_step=_ok_per_step(), completion=None)
    assert ok is False and any("UNCERTIFIED" in r for r in reasons)


def test_run_acceptance_crash_after_step117_before_exit_rejected():
    # Applies to the WHOLE 27-run matrix: step-117 checkpoint written + loadable + finite,
    # but the process crashed before a clean exit, so the cert is FAILED (or absent).
    prov = _prov_cert(accepted=None, status="RUNNING", exit_code=None, global_step=117)
    assert check_run_acceptance(per_step=_ok_per_step(), completion=prov)[0] is False
    run = _run_cert(status="FAILED", exit_code=134, global_step=117)   # single-attempt run
    ok, reasons = check_run_acceptance(per_step=_ok_per_step(), completion=run)
    assert ok is False and any("status=" in r for r in reasons)


def test_run_acceptance_each_cert_field_gate():
    base = _ok_per_step()
    assert check_run_acceptance(per_step=base, completion=_prov_cert(accepted=False))[0] is False
    assert check_run_acceptance(per_step=base, completion=_run_cert(status="FAILED"))[0] is False
    assert check_run_acceptance(per_step=base, completion=_run_cert(exit_code=134))[0] is False
    assert check_run_acceptance(per_step=base, completion=_run_cert(global_step=39))[0] is False


def test_run_acceptance_unloadable_or_nonfinite_rejected():
    bad_load = _ok_per_step(); bad_load[78] = {"loadable": False, "metrics_finite": True}
    assert check_run_acceptance(per_step=bad_load, completion=_run_cert())[0] is False
    bad_fin = _ok_per_step(); bad_fin[117] = {"loadable": True, "metrics_finite": False}
    assert check_run_acceptance(per_step=bad_fin, completion=_run_cert())[0] is False


def test_assert_validation_only_rejects_zero_touch_splits():
    CE.assert_validation_only("manifests/slake_validation.jsonl")          # ok
    _raises(SelectionError, CE.assert_validation_only, "manifests/slake_test.jsonl")
    _raises(SelectionError, CE.assert_validation_only, "vqarad_ood.jsonl")
    _raises(SelectionError, CE.assert_validation_only, "slake_validation_corrupt_T0.2.jsonl")
