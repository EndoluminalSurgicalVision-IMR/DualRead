"""Statistics tests. Synthetic fixtures only — never touches real
SLAKE test / VQA-RAD. Covers the frozen required checks."""
import numpy as np

from src.evaluation.metrics import clopper_pearson_upper
from src.statistics.paired_bootstrap import (
    StatisticsError, paired_cluster_bootstrap, qa_iid_bootstrap, HIGHER_IS_BETTER,
)
from src.statistics.selective import certified_coverage_at_risk
from src.statistics.seed_inference import three_seed_paired_bootstrap
from src.statistics.dyadic import pair_dyadic_bootstrap, edge_iid_pc_bootstrap
from src.statistics.fixed_sequence import (
    accuracy_noninferiority, aucw_superiority, aurc_improvement, run_fixed_sequence,
)
from src.statistics.endpoint3_comparator import select_endpoint3_comparator
from src.statistics.pair_estimator import estimate_ii_aic_pc_only


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"expected {exc.__name__}, got {type(e).__name__}: {e}")
    raise AssertionError(f"expected {exc.__name__}, nothing raised")


def _p(qa, img, c, z, fam="organ"):
    return {"qa_id": qa, "image_id": img, "c": c, "z": z, "family": fam, "answer_type": "open"}


def _w(ci):
    return ci["hi"] - ci["lo"]


# 1. identical methods -> paired difference exactly 0
def test_identical_methods_paired_diff_zero():
    preds = [_p(f"q{i}", f"im{i}", 0.5 + 0.01 * i, i % 2) for i in range(20)]
    r = paired_cluster_bootstrap({"A": preds, "B": [dict(p) for p in preds]}, "accuracy",
                                 n_boot=200, seed=1)
    d = r["paired_diff"]["A-B"]
    assert d["mean"] == 0.0 and d["lo"] == 0.0 and d["hi"] == 0.0


# 2. within-image multi-question: cluster bootstrap != QA-iid bootstrap
def test_cluster_vs_qa_iid_differ():
    preds = []
    for im in range(8):                          # each image's 4 QAs share correctness
        for q in range(4):
            preds.append(_p(f"q{im}_{q}", f"im{im}", 0.6, im % 2))
    cluster = paired_cluster_bootstrap({"A": preds}, "accuracy", n_boot=1000, seed=2)["per_method"]["A"]
    iid = qa_iid_bootstrap(preds, "accuracy", n_boot=1000, seed=2)
    assert _w(cluster) > _w(iid)                 # clustering widens (intra-image correlation)


# 3. confidence ties are never split
def test_confidence_ties_not_split():
    c = [0.9, 0.8, 0.8, 0.8, 0.2]
    z = [1, 1, 0, 1, 0]
    r = certified_coverage_at_risk(c, z, risk=0.6, alpha=0.05)
    if r["feasible"]:
        # selected set is exactly {c >= threshold}: the 0.8 tie block is whole, never partial
        assert r["n_selected"] == int((np.asarray(c) >= r["threshold"]).sum())
        assert r["n_selected"] in {1, 4, 5}      # never 2 or 3 (would split the 0.8 tie)


# 4. zero-error prefix CP-UCB is still > 0 (and cannot certify at small n)
def test_zero_error_ucb_positive():
    assert clopper_pearson_upper(0, 5) > 0.0
    assert clopper_pearson_upper(0, 5) > 0.05    # small n: 0 errors still cannot certify 5%
    assert clopper_pearson_upper(0, 200) < 0.05  # enough n does certify


# 5. non-monotonic feasibility: scan ALL, return the MAX legal coverage (no early exit)
def test_non_monotonic_max_coverage():
    c = [0.9] * 60 + [0.8] * 5 + [0.7] * 300      # A ok, A+B infeasible, A+B+C ok w/ more cov
    z = [1] * 60 + [0] * 5 + [1] * 300
    r = certified_coverage_at_risk(c, z, risk=0.05, alpha=0.05)
    assert r["feasible"] and r["n_selected"] == 365 and abs(r["coverage"] - 1.0) < 1e-9
    # the tau=0.8 prefix (n=65, 5 errors) is infeasible; an early-exit rule would wrongly
    # return the tau=0.9 coverage (60/365) instead of 1.0.


# 6. missing / duplicate / unpaired inputs fail closed
def test_missing_duplicate_fail_closed():
    good = [_p("q1", "im1", 0.5, 1), _p("q2", "im2", 0.5, 0)]
    _raises(StatisticsError, paired_cluster_bootstrap, {"A": [dict(good[0], image_id=None), good[1]]}, "accuracy")
    _raises(StatisticsError, paired_cluster_bootstrap, {"A": [good[0], dict(good[1], qa_id="q1")]}, "accuracy")
    _raises(StatisticsError, paired_cluster_bootstrap, {"A": good, "B": [good[0]]}, "accuracy")


# 7. single-correctness family -> AUC_W invalid replicate; report valid fraction, never 0.5
def test_single_family_correctness_invalid():
    preds = [_p(f"q{i}", f"im{i}", 0.5, 1, "organ") for i in range(10)]   # all correct
    r = paired_cluster_bootstrap({"A": preds}, "auc_w", n_boot=100, seed=3)
    assert r["valid_fraction"] == 0.0 and r["per_method"]["A"]["mean"] is None


# 8. three-seed hierarchical resampling is reproducible
def test_three_seed_reproducible():
    def sd(s):
        return {"PAIR": [_p(f"q{i}", f"im{i}", 0.5, (i + s) % 2) for i in range(12)],
                "RLCR": [_p(f"q{i}", f"im{i}", 0.4, i % 2) for i in range(12)]}
    data = {17: sd(17), 29: sd(29), 43: sd(43)}
    r1 = three_seed_paired_bootstrap(data, "PAIR", "RLCR", "accuracy", n_boot=200, seed=7)
    r2 = three_seed_paired_bootstrap(data, "PAIR", "RLCR", "accuracy", n_boot=200, seed=7)
    assert r1 == r2 and set(r1["per_seed_diff"]) == {"17", "29", "43"}
    assert r1["note"].startswith("hierarchical")


# 9. dyadic shared-node correlation: no false sample-size inflation vs edge-iid
def test_dyadic_shared_node_no_inflation():
    edges, endpoint_images, c, z = [], [], [], []
    for k in range(10):                          # 10 edges all sharing hub image "A", all h=1
        i, j = 2 * k, 2 * k + 1
        edges.append((i, j)); endpoint_images.append(("A", f"b{k}"))
        c += [0.9, 0.1]; z += [1, 0]
    for k in range(10):                          # 10 independent edges, all h=0
        i, j = 20 + 2 * k, 21 + 2 * k
        edges.append((i, j)); endpoint_images.append((f"c{k}", f"d{k}"))
        c += [0.1, 0.9]; z += [1, 0]
    dyad = pair_dyadic_bootstrap(edges, endpoint_images, c, z, n_boot=800, seed=4)
    iid = edge_iid_pc_bootstrap(edges, c, z, n_boot=800, seed=4)
    assert dyad["unique_endpoint_images"] == 31 and dyad["n_edges"] == 20
    assert _w(dyad["ci"]) > _w(iid)              # hub correlation -> wider, not inflated


# 10. comparator: accuracy guard before AURC, full tie -> allowlist order, no eligible -> fail
def test_endpoint3_comparator():
    vm = {"rlcr": {"accuracy": 0.60, "aurc": 0.20}, "dcpo": {"accuracy": 0.59, "aurc": 0.20},
          "vlcal": {"accuracy": 0.50, "aurc": 0.05}, "rac": {"accuracy": 0.62, "aurc": 0.25}}
    reg = select_endpoint3_comparator(vm, 0.60)   # guard 0.585; vlcal(best AURC) fails guard
    assert reg["comparator"] == "rlcr"            # rlcr/dcpo tie 0.20 -> allowlist order
    _raises(StatisticsError, select_endpoint3_comparator,
            {m: {"accuracy": 0.50, "aurc": 0.1} for m in ("rlcr", "dcpo", "vlcal", "rac")}, 0.80)
    _raises(StatisticsError, select_endpoint3_comparator, vm, float("nan"))


# 11. fixed-sequence stops after an endpoint failure
def test_fixed_sequence_stop():
    eps = [accuracy_noninferiority(0.60, 0.65, ci_lo=-0.06, ci_hi=-0.02),   # fails (< -0.015)
           aucw_superiority(0.70, 0.65, ci_lo=0.02, ci_hi=0.08),           # would pass
           aurc_improvement(0.10, 0.15, ci_lo=0.01, ci_hi=0.09)]
    res = run_fixed_sequence(eps)
    assert res[0]["status"] == "FAILED"
    assert res[1]["status"] == "EXPLORATORY_AFTER_SEQUENCE_STOP"
    assert res[2]["status"] == "EXPLORATORY_AFTER_SEQUENCE_STOP"
    ok = run_fixed_sequence([accuracy_noninferiority(0.64, 0.65, ci_lo=-0.01, ci_hi=0.03)])
    assert ok[0]["status"] == "CONFIRMED"


# 12. AURC direction (lower better) framed as comparator - PAIR; CI sign not flipped
def test_aurc_direction_sign():
    assert HIGHER_IS_BETTER["aurc"] is False
    ep = aurc_improvement(aurc_pair=0.10, aurc_comparator=0.15, ci_lo=0.02, ci_hi=0.08)
    assert abs(ep["improvement"] - 0.05) < 1e-9 and ep["higher_is_better"] is False
    worse = aurc_improvement(aurc_pair=0.20, aurc_comparator=0.15, ci_lo=-0.08, ci_hi=-0.02)
    assert worse["improvement"] < 0
    assert run_fixed_sequence([worse])[0]["status"] == "FAILED"


# 13. strict residual-only entry is exactly eligible and uses image-node bootstrap
def test_ii_aic_pc_only_strict_residual():
    records = [
        {"qa_id": "q1", "image_id": "i1", "question_norm": "same question",
         "gold_raw": "yes", "answer_type": "closed", "family": "abnormality",
         "modality": "CT", "body_region": "Chest"},
        {"qa_id": "q2", "image_id": "i2", "question_norm": "same question",
         "gold_raw": "no", "answer_type": "closed", "family": "abnormality",
         "modality": "CT", "body_region": "Chest"},
    ]
    # Both generate "yes": q1 correct, q2 wrong; correct side has larger confidence.
    preds = {"q1": {"c": 0.9, "z": 1, "canon": "yes"},
             "q2": {"c": 0.2, "z": 0, "canon": "yes"}}
    r = estimate_ii_aic_pc_only(records, preds, n_boot=100, seed=9)
    assert r["tier1_candidate_edges"] == 1
    assert r["eligible_edges"] == 1 and r["trigger_rate"] == 1.0
    assert r["concordance"]["point"] == 1.0
    assert abs(r["confspan"]["point"] - 0.7) < 1e-12
    assert r["unique_endpoint_images"] == 2
