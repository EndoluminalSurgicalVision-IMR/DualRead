"""Resolved-config compliance preflight (PROTOCOL A/B #1).

Verifies the FINAL resolved training config against every frozen protocol-v2 invariant (Hydra
defaults are not proof — the run must pass in its resolved values). Fail-closed on any deviation
so a non-compliant launch (e.g. the v1 clip 0.2/0.3 + dual-clip + betas 0.9/0.999) is refused
before a single GPU step. Also checks the frozen input hashes (prompt/parser/grader/reward,
base checkpoint, schedule registry).
"""

from __future__ import annotations

import math

# Frozen protocol-v2 scientific + system invariants (authoritative; NOT read from shared.yaml,
# which still carries stale val_freq/gmu). Keys are canonical flattened names.
PROTOCOL_V2_CONFIG = {
    "optim.betas": [0.9, 0.95],
    "clip_ratio_low": 0.2,
    "clip_ratio_high": 0.2,
    "clip_ratio_dual": None,             # dual-clip DISABLED for Track A
    "optim.lr": 1.0e-6,
    "optim.weight_decay": 1.0e-2,
    "max_grad_norm": 1.0,
    "rollout.n": 8,                      # G
    "rollout.temperature": 1.0,
    "rollout.top_p": 1.0,
    "global_batch_size": 128,
    "rollout_batch_size": 128,
    "total_epochs": 3,
    "max_steps": 117,
    "save_steps": [39, 78, 117],
    "val_freq": -1,
    "n_gpus_per_node": 4,                # world size 4
    "nnodes": 1,
    "gpu_memory_utilization": 0.75,
    "disable_kl": True,
    "kl_coef": 0.0,
    "adv_estimator": "grpo",
    # Execution amendment v2.1 (registered before any formal v2 result): the frozen backend
    # has no flash_attn package, so every method uses the same PyTorch SDPA kernel.  Recording
    # the executable truth is preferable to a false flash_attention_2 compliance claim.
    "attn_implementation": "sdpa",
    "dtype": "bfloat16",
    "freeze_vision_tower": False,
    "from_step": 0,                      # start from original Qwen3-VL-2B step 0
    "shuffle": False,                    # runtime loader must not reshuffle
}

REQUIRED_HASH_KEYS = ("prompt", "parser", "grader", "reward",
                      "base_checkpoint", "schedule_registry")


class PreflightError(RuntimeError):
    """Fail-closed error: the resolved config / hashes are not protocol-v2 compliant."""


def _match(expected, got) -> bool:
    if expected is None:
        return got in (None, False, "disabled", 0)      # dual-clip disabled
    if isinstance(expected, bool):
        return got is expected
    if isinstance(expected, (int, float)) and isinstance(got, (int, float)) and not isinstance(got, bool):
        return math.isclose(float(expected), float(got), rel_tol=0.0, abs_tol=1e-12)
    if isinstance(expected, list):
        return (isinstance(got, (list, tuple)) and len(got) == len(expected)
                and all(_match(e, g) for e, g in zip(expected, got)))
    return expected == got


def check_resolved_config(resolved: dict, *, expected: dict = PROTOCOL_V2_CONFIG) -> dict:
    """Return {'status','checks','failures'} comparing the resolved config to the invariants."""
    checks, failures = [], []
    for key, exp in expected.items():
        got = resolved.get(key, None)
        ok = _match(exp, got)
        checks.append({"key": key, "expected": exp, "got": got, "ok": ok})
        if not ok:
            failures.append(key)
    return {"status": "PASS" if not failures else "FAIL", "checks": checks, "failures": failures}


def check_hashes(hashes: dict, expected_hashes: dict) -> dict:
    checks, failures = [], []
    for key in REQUIRED_HASH_KEYS:
        exp, got = expected_hashes.get(key), hashes.get(key)
        ok = (exp is not None and got == exp)
        checks.append({"key": f"hash.{key}", "expected": exp, "got": got, "ok": ok})
        if not ok:
            failures.append(f"hash.{key}")
    return {"status": "PASS" if not failures else "FAIL", "checks": checks, "failures": failures}


def preflight(resolved: dict, hashes: dict, expected_hashes: dict, *,
              expected: dict = PROTOCOL_V2_CONFIG) -> dict:
    """Full preflight; ``status`` PASS only if BOTH the config and hashes comply."""
    cfg = check_resolved_config(resolved, expected=expected)
    hsh = check_hashes(hashes, expected_hashes)
    failures = cfg["failures"] + hsh["failures"]
    return {"status": "PASS" if not failures else "FAIL",
            "config": cfg, "hashes": hsh, "failures": failures}


def assert_preflight(resolved: dict, hashes: dict, expected_hashes: dict) -> dict:
    r = preflight(resolved, hashes, expected_hashes)
    if r["status"] != "PASS":
        raise PreflightError(f"protocol-v2 preflight FAILED: {r['failures']}")
    return r
