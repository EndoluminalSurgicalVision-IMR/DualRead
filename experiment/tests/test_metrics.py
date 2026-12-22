"""Reliability metric tests (frozen rules)."""
import numpy as np
from src.evaluation import metrics as M


def test_auroc_perfect_ties_and_na():
    assert M.auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert M.auroc([0.5, 0.5], [1, 0]) == 0.5           # tie -> 0.5
    assert M.auroc([0.9, 0.8], [1, 1]) is None           # single label -> N/A


def test_brier_and_ece():
    assert abs(M.brier([1.0, 0.0], [1, 0])) < 1e-12
    assert abs(M.brier([0.0, 1.0], [1, 0]) - 1.0) < 1e-12
    # perfectly calibrated within a bin
    assert M.ece_10([0.05, 0.05], [0, 0]) < 0.06


def test_hce():
    # one high-confidence error out of 4
    assert abs(M.hce_at([0.95, 0.99, 0.3, 0.2], [0, 1, 0, 1], 0.9) - 0.25) < 1e-12


def test_aurc_optimal_has_zero_excess():
    c = np.array([0.9, 0.8, 0.7, 0.6])
    z = np.array([1, 1, 0, 0])          # confidence already perfectly ranks correctness
    assert M.e_aurc(c, z) <= 1e-9
    # a bad ranking has positive excess AURC
    c_bad = np.array([0.1, 0.2, 0.9, 0.95])
    assert M.e_aurc(c_bad, z) > 0


def test_coverage_and_threshold():
    c = np.array([0.99, 0.95, 0.9, 0.4, 0.3])
    z = np.array([1, 1, 1, 0, 0])
    assert M.oracle_coverage_at_risk(c, z, 0.05) >= 0.6   # top 3 all correct
    # certified=False (n=5 can't certify via Clopper-Pearson); empirical rule here
    tau = M.select_threshold_at_risk(c, z, 0.05, certified=False)
    d = M.deployable_coverage_risk(c, z, tau)
    assert d["risk"] <= 0.05 + 1e-9
    # certified rule on a tiny sample selects nothing (UCB too wide)
    assert M.select_threshold_at_risk(c, z, 0.05, certified=True) == float("inf")


def test_murphy_exact_value_decomposition_identity():
    c = np.array([0.1, 0.1, 0.8, 0.8, 1.0])
    z = np.array([0, 1, 1, 0, 1])
    d = M.murphy_decomposition(c, z)
    assert len(d["groups"]) == len(np.unique(c))
    assert abs(d["identity_residual"]) < 1e-12
    assert abs(d["brier"] - (d["reliability"] - d["resolution"]
                             + d["uncertainty"])) < 1e-12


def test_adaptive_ece_preserves_confidence_ties():
    # Ordinary quantile binning would arbitrarily split these two large tie groups.
    c = np.array([0.0] * 50 + [1.0] * 50)
    z = np.array([0, 1] * 50)
    d = M.reliability_equal_mass(c, z, n_bins=15)
    assert d["occupied_bins"] == 2
    assert sorted(b["n"] for b in d["bins"]) == [50, 50]
    assert abs(d["ece"] - 0.5) < 1e-12


def test_equal_width_reliability_publishes_occupied_counts():
    d = M.reliability_equal_width([0.0, 0.0, 1.0, 1.0], [0, 1, 0, 1], n_bins=15)
    assert d["requested_bins"] == 15
    assert d["occupied_bins"] == 2
    assert sum(b["n"] for b in d["bins"]) == 4


def test_auroc_tie_rate_is_cross_label_probability():
    # pos={0, 1}, neg={0, 1}: two of four correct/wrong comparisons tie.
    assert M.auroc_tie_rate([0.0, 1.0, 0.0, 1.0], [1, 1, 0, 0]) == 0.5
    assert M.auroc_tie_rate([0.0, 1.0], [1, 1]) is None


def test_confidence_health_and_hallucination():
    c = [0.0, 0.5, 1.0, 1.0]
    health = M.confidence_distribution_health(c, [True, False, True, True])
    assert health["unique_values"] == 3
    assert health["valid_unique_values"] == 2
    assert health["endpoint_mass"] == 0.75
    assert health["largest_value_mass"] == 0.5

    hall = M.confident_hallucination([0.95, 0.90, 0.2], [0, 1, 0], 0.9)
    assert hall["mass"] == 1 / 3
    assert hall["conditional_error_rate"] == 0.5
    assert abs(hall["mean_confidence_given_wrong"] - 0.575) < 1e-12
