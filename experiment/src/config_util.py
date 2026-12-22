"""Config merge / resolve / hash.

A run's *resolved* config is ``shared.yaml`` deep-merged with the method override
and the seed, then hashed. This is deliberate: never override
scientific hyper-parameters on the command line -- every override lands in the
resolved config on disk, which is what the ``config_hash`` covers.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from .data.hashing import sha256_obj


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base`` (dicts merged, scalars/lists replaced)."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def dump_yaml(obj: dict, path: str | Path) -> None:
    import yaml
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(obj, fh, sort_keys=True, allow_unicode=True)


def set_seed(resolved: dict, seed: int) -> dict:
    """Set the shared seed in every place the backbone reads it."""
    resolved = copy.deepcopy(resolved)
    resolved.setdefault("data", {})["seed"] = seed
    resolved.setdefault("trainer", {})["seed"] = seed
    resolved.setdefault("_meta", {})["seed"] = seed
    return resolved


def resolve_config(shared: dict, method: dict, seed: int) -> dict:
    return set_seed(deep_merge(shared, method), seed)


def config_hash(resolved: dict) -> str:
    """Hash of the resolved config, excluding volatile ``_meta`` bookkeeping."""
    clean = {k: v for k, v in resolved.items() if k != "_meta"}
    return sha256_obj(clean)


def run_id(method: str, track: str, seed: int, cfg_hash: str, code_commit: str) -> str:
    """Frozen run-id format."""
    return (f"medicalvqa__method-{method}__track-{track}__seed-{seed}"
            f"__cfg-{cfg_hash[:12]}__code-{code_commit[:12]}")
