"""Deterministic seed derivation from the experiment seed (PROTOCOL A/B #2).

Every RNG a run touches (Python, NumPy, Torch CPU, Torch CUDA, vLLM engine, and each
per-request rollout) is derived from the single experiment seed via SHA256 — never the Python
built-in ``hash()`` (which is salted per process). The mapping is a pure function of
(experiment_seed, epoch, qa_id, rollout_index); it does NOT depend on rank, PID, worker count,
or GPU index, so the same (seed, QA, rollout index) yields the same sampling seed in every
method and on every device. Seeds 17/29/43 map to different values.

If vLLM cannot honour a real per-request seed, callers MUST fail closed rather than log a seed
while silently sampling with a fixed engine seed (the v1 ``rollout.seed=1`` failure).
"""

from __future__ import annotations

import hashlib

PROTOCOL_VERSION = "protocol_v2"
SEED_DERIVATION_VERSION = "sha256_seedmap_v1"
_MASK32 = (1 << 32) - 1
_MASK63 = (1 << 63) - 1


class SeedError(RuntimeError):
    """Fail-closed error for seed-derivation / RNG-seeding violations."""


def _digest(*parts) -> bytes:
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()


def _u32(*parts) -> int:
    return int.from_bytes(_digest(*parts)[:8], "big") & _MASK32


def _u63(*parts) -> int:
    return int.from_bytes(_digest(*parts)[:8], "big") & _MASK63


def global_rng_seeds(experiment_seed: int, *, protocol_version: str = PROTOCOL_VERSION) -> dict:
    """The per-run global RNG seeds, all derived from the experiment seed. Rank/PID/GPU
    independent. Includes the derivation version for provenance."""
    p = protocol_version
    return {
        "protocol_version": p,
        "experiment_seed": int(experiment_seed),
        "seed_derivation_version": SEED_DERIVATION_VERSION,
        "python": _u32(p, experiment_seed, "python"),
        "pythonhashseed": _u32(p, experiment_seed, "pythonhashseed"),
        "numpy": _u32(p, experiment_seed, "numpy"),
        "torch_cpu": _u63(p, experiment_seed, "torch_cpu"),
        "torch_cuda": _u63(p, experiment_seed, "torch_cuda"),
        "vllm_engine": _u32(p, experiment_seed, "vllm_engine"),
    }


def rollout_request_seed(experiment_seed: int, epoch: int, qa_id: str, rollout_index: int,
                         *, protocol_version: str = PROTOCOL_VERSION) -> int:
    """SUPERSEDED (2026-07-14 E3 seed amendment) — retained only for the A/B seed-map
    fingerprint. Per-completion seeding (8x n=1) was dropped: a single per-prompt request seed
    with n=8 controls the prompt's whole G=8 sampling stream and preserves shared-prefix/KV
    throughput. Use :func:`prompt_request_seed` for the actual rollout."""
    return _u32(protocol_version, "rollout", experiment_seed, epoch, qa_id, rollout_index)


PROMPT_SEED_DERIVATION_VERSION = "sha256_promptseed_v2"


def prompt_request_seed(experiment_seed: int, epoch: int, schedule_row_id: str,
                        *, protocol_version: str = PROTOCOL_VERSION) -> int:
    """Per-PROMPT rollout request seed s_request = h(protocol, seed, epoch, schedule_row_id),
    used as a single ``SamplingParams(seed=s_request, n=8)`` (E3 seed amendment). The 8
    completions are the ordered output of one controlled RNG stream (rollout_idx 0..7 =
    vLLM's stable return order); they are NOT separately seeded. Keyed by schedule_row_id so a
    padding slot uses its own id and cannot collide with a real row; identical across methods
    for the same (seed, row); different experiment seeds give different streams. Independent of
    rank/PID/worker/GPU."""
    return _u32(protocol_version, "rollout", experiment_seed, epoch, schedule_row_id)


def seed_map_fingerprint(experiment_seed: int, sample_keys, *,
                         protocol_version: str = PROTOCOL_VERSION) -> str:
    """Order-stable hash of a sample of (epoch, qa_id, rollout_index) -> request seed, so a run
    can record and later verify its seed map. ``sample_keys`` = iterable of tuples."""
    rows = [f"{e}|{q}|{r}|{rollout_request_seed(experiment_seed, e, q, r, protocol_version=protocol_version)}"
            for (e, q, r) in sample_keys]
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def assert_vllm_supports_per_request_seed() -> None:
    """Fail closed unless vLLM's SamplingParams exposes a per-request ``seed`` (else the
    per-request derivation cannot actually take effect)."""
    try:
        import inspect

        from vllm import SamplingParams
    except Exception as exc:  # noqa: BLE001
        raise SeedError(f"cannot import vLLM SamplingParams to verify per-request seed: {exc}")
    fields = set(getattr(SamplingParams, "__dataclass_fields__", {}) or {})
    try:
        params = set(inspect.signature(SamplingParams).parameters)
    except (TypeError, ValueError):
        params = set()
    if "seed" not in fields and "seed" not in params:
        raise SeedError("vLLM SamplingParams has no per-request 'seed'; refuse to run with a "
                        "fixed engine seed (would repeat the v1 rollout.seed=1 defect)")


def assert_no_fixed_rollout_seed(resolved_rollout: dict) -> None:
    """Reject a config that pins a single fixed rollout seed (e.g. the v1 ``rollout.seed=1``)
    instead of deriving per-request seeds from the experiment seed."""
    if "seed" in resolved_rollout and resolved_rollout.get("seed") not in (None, "derived"):
        raise SeedError(f"rollout.seed is pinned to {resolved_rollout['seed']!r}; per-request "
                        "seeds must be derived from the experiment seed, not a fixed constant")
