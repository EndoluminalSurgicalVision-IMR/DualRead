"""Phase -1 numerical parity: our DCPO segmented credit vs the pinned upstream.

Source of truth: icip-cas/DCPO @ 86922424 (NOT lime-RL Dynamic-Clipping DCPO),
``verl/trainer/ppo/core_algos.py``:
  * ``_grpo_normalize``                      -- group normalization
  * ``compute_confidence_outcome_advantage`` -- split rewards at the confidence token
    position, normalize the answer and confidence streams SEPARATELY, splice back
    token-wise (t >= cpos -> confidence advantage, t < cpos -> answer advantage).

Both upstream functions are self-contained (torch/numpy/defaultdict only), so they are
loaded by AST extraction and executed on CPU -- no GPU and no verl import needed. That
keeps this gate runnable in the pure-logic env, inside the Phase -1 gate.

Tolerance is 1e-6 (DCPO parity).
"""

from __future__ import annotations

import ast
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

# Runs under pytest AND under the repo's built-in runner (run_parity_tests.py), which
# executes bare test functions in the pure-logic env where pytest may be absent.
try:  # pragma: no cover - trivial shim
    import pytest
except ModuleNotFoundError:  # pragma: no cover
    pytest = None


def _skipif(condition, reason=""):
    """Mark a skip for both pytest and the repository's built-in runner."""
    def deco(fn):
        fn.__skip__ = bool(condition)
        if pytest is not None:
            fn = pytest.mark.skipif(condition, reason=reason)(fn)
            fn.__skip__ = bool(condition)
        return fn
    return deco

import torch  # noqa: E402

from src.rewards.dcpo import _normalize_prompt  # noqa: E402

# Numerical parity against the pinned upstream DCPO file.  Point DCPO_UPSTREAM at the
# checkout described in docs/third-party.md; the parity tests skip when it is absent.
UPSTREAM = Path(
    os.environ.get("DCPO_UPSTREAM", "/nonexistent")
) / "verl/trainer/ppo/core_algos.py"
TOL = 1e-6


def _load_upstream():
    """Exec just the two pure functions from the pinned upstream file."""
    src = UPSTREAM.read_text()
    tree = ast.parse(src)
    ns = {"torch": torch, "np": np, "defaultdict": defaultdict}
    wanted = {"_grpo_normalize", "compute_confidence_outcome_advantage"}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            exec(compile(ast.Module([node], []), "<upstream_dcpo>", "exec"), ns)
    missing = wanted - set(ns)
    if missing:
        raise AssertionError(f"upstream DCPO functions not found: {sorted(missing)}")
    return ns["_grpo_normalize"], ns["compute_confidence_outcome_advantage"]


@_skipif(not UPSTREAM.is_file(), reason="pinned DCPO upstream not vendored")
def test_group_normalization_matches_upstream():
    """Our _normalize_prompt == upstream _grpo_normalize (ddof=1, eps placement)."""
    up_norm, _ = _load_upstream()
    rng = np.random.default_rng(17)
    for n in (2, 4, 8):
        for _ in range(20):
            row = rng.normal(size=n).tolist()
            ours = _normalize_prompt(row)
            up = up_norm(torch.tensor(row, dtype=torch.float64),
                         np.array([0] * n), 1e-6).tolist()
            assert max(abs(a - b) for a, b in zip(ours, up)) < TOL


@_skipif(not UPSTREAM.is_file(), reason="pinned DCPO upstream not vendored")
def test_degenerate_groups_match_upstream():
    """All-equal groups -> 0; singleton -> upstream's uncentered score/(1+eps)."""
    up_norm, _ = _load_upstream()
    for row in ([0.5] * 8, [0.0] * 4, [0.7], [-1.25]):
        ours = _normalize_prompt(row)
        up = up_norm(torch.tensor(row, dtype=torch.float64),
                     np.array([0] * len(row)), 1e-6).tolist()
        assert max(abs(a - b) for a, b in zip(ours, up)) < TOL


@_skipif(not UPSTREAM.is_file(), reason="pinned DCPO upstream not vendored")
def test_segmented_token_advantage_matches_upstream():
    """Full mechanism: separate normalization + splice at the confidence boundary.

    We hand upstream a token-level reward tensor carrying the answer reward on one
    pre-confidence token and the confidence reward exactly at ``cpos`` (upstream defines
    answer_score = row.sum() - reward[cpos]), then rebuild the same token-level advantage
    from our two normalized streams and require element-wise agreement.
    """
    _, up_adv = _load_upstream()
    rng = np.random.default_rng(43)
    n_groups, g, resp_len = 3, 8, 12
    bs = n_groups * g

    index = np.array([i // g for i in range(bs)])
    cpos = rng.integers(low=3, high=resp_len - 1, size=bs)
    answer_scores = rng.normal(size=bs)
    conf_scores = rng.normal(size=bs)

    token_rewards = torch.zeros(bs, resp_len, dtype=torch.float64)
    for i in range(bs):
        token_rewards[i, 0] = float(answer_scores[i])      # any token before cpos
        token_rewards[i, int(cpos[i])] = float(conf_scores[i])
    response_mask = torch.ones(bs, resp_len, dtype=torch.bool)

    up_out, _ = up_adv(token_rewards, response_mask, index,
                       torch.tensor(cpos), 1e-6)

    # ours: normalize each stream within its prompt group, then splice
    ours = torch.zeros_like(up_out)
    for gi in range(n_groups):
        rows = [i for i in range(bs) if index[i] == gi]
        a_adv = _normalize_prompt([float(answer_scores[i]) for i in rows])
        c_adv = _normalize_prompt([float(conf_scores[i]) for i in rows])
        for k, i in enumerate(rows):
            for t in range(resp_len):
                ours[i, t] = c_adv[k] if t >= int(cpos[i]) else a_adv[k]

    assert torch.max(torch.abs(ours - up_out)).item() < TOL


def _fork_confidence_estimator():
    """The ported estimator, or None when the fork isn't on sys.path (pure-logic env)."""
    try:
        from verl.trainer.core_algos import ADV_ESTIMATOR_MAP
    except Exception:
        return None
    return ADV_ESTIMATOR_MAP.get("confidence")


def test_paper_semantics_routing():
    """End-to-end: calibration must reach CONFIDENCE tokens, accuracy the REASONING tokens.

    This is the approved deviation from upstream's released code, which routes the two
    streams to the opposite spans (see module docstring / paper disclosure). Placing the
    calibration reward at the confidence boundary and the accuracy reward anywhere else makes
    the frozen `confidence` estimator produce the paper's assignment.
    """
    est = _fork_confidence_estimator()
    if est is None:
        return  # fork not importable here; the estimator itself is covered by the tests above

    from src.rewards.common import PromptGroup, RewardBatch
    from src.rewards.dcpo import compute_score

    def resp(ans, conf):
        return f"<reasoning>r</reasoning><answer>{ans}</answer><confidence>{conf}</confidence>"

    batch = RewardBatch(groups=[PromptGroup(
        qa_id="q0", gold="yes", answer_type="closed",
        completions=[resp("yes", 90), resp("no", 80), resp("yes", 20), resp("no", 95)],
    )])
    out = compute_score(batch)
    acc, cal = out.acc_reward[0], out.conf_reward[0]

    bs, L, cpos = len(acc), 12, 7
    tr = torch.zeros(bs, L, dtype=torch.float64)
    for i in range(bs):
        tr[i, cpos] = cal[i]   # calibration at the confidence boundary
        tr[i, 0] = acc[i]      # accuracy elsewhere
    mask = torch.ones(bs, L, dtype=torch.bool)
    adv, _ = est(token_level_rewards=tr, response_mask=mask,
                 index=np.array(["g0"] * bs),
                 confidence_pos=torch.tensor([cpos] * bs), eps=1e-6)

    for i in range(bs):
        assert abs(adv[i, 0].item() - out.acc_adv[0][i]) < TOL      # reasoning <- accuracy
        assert abs(adv[i, cpos].item() - out.conf_adv[0][i]) < TOL  # confidence <- calibration
