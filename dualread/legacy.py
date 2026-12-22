"""Load the optional reader with a decoder-statistics residual.

Use the seed directory that contains actor/, reader.json and legacy/.
The returned model takes experiment.dualread_portable.FeatureBatch, with
decoder features in STAT_NAMES order. Its predict() method returns NumPy
probabilities for pik, p_natural, p_stats, p_visual and dualread.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from experiment.dualread_portable import STAT_NAMES, DualReadConfig, DualReadModel

LEGACY_VARIANT = "legacy_with_decoder_stats"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_fields(values: dict, expected: dict, source: str) -> None:
    for key, value in expected.items():
        if values.get(key) != value:
            raise ValueError(f"{source} mismatch for {key}")


def load_legacy_reader(seed_folder: str | Path) -> tuple[DualReadModel, dict]:
    """Verify the seed pairing and load the historical reader on the CPU.

    This checks the actor configuration and both reader files. Verify the
    actor weight shards separately using the checkpoint release checksums.
    """
    folder = Path(seed_folder)
    parent = json.loads((folder / "reader.json").read_text(encoding="utf-8"))
    legacy = folder / "legacy"
    meta = json.loads((legacy / "reader.json").read_text(encoding="utf-8"))
    weights = legacy / "reader.safetensors"
    hidden_size = {"qwen": 2048, "medgemma": 2560}.get(parent.get("backbone"))
    if hidden_size is None or parent.get("seed") not in (17, 29, 43):
        raise ValueError("Unknown backbone or seed for the historical release")

    local = meta.get("source") == "local_refit"
    if local:
        if parent.get("source") != "local_refit" or not isinstance(parent.get("step"), int):
            raise ValueError("Expected a paired local fit")
        hidden_size = int(parent["hidden_size"])
    if folder.name != f"seed-{parent['seed']}":
        raise ValueError("Reader seed does not match its directory")
    config = DualReadConfig(include_decoder_stats=True)
    identity = {
        "backbone": parent["backbone"],
        "seed": parent["seed"],
        "step": parent["step"] if local else 117,
        "hidden_size": hidden_size,
        "pool_temperature": config.attention_temperature,
        "actor_config_sha256": _sha256(folder / "actor" / "config.json"),
    }
    parent_sha256 = _sha256(folder / "reader.safetensors")
    if parent.get("variant", "two_branch") != "two_branch" or parent.get("include_decoder_stats", False):
        raise ValueError("Expected the two-branch reader in the seed directory")
    _check_fields(parent, {
        **identity,
        "format": "dualread-v1",
        "reader_sha256": parent_sha256,
    }, "reader.json")
    binding = {
        **identity,
        "variant": LEGACY_VARIANT,
        "parent_reader_sha256": parent_sha256,
    }
    if local:
        binding["source"] = "local_refit"
    _check_fields(meta, {
        **binding,
        "format": "dualread-legacy-v1",
        "include_decoder_stats": True,
        "stat_names": list(STAT_NAMES),
        "fusion_visual_weight": config.fusion_visual_weight,
        "probability_epsilon": config.probability_epsilon,
        "reader_sha256": _sha256(weights),
    }, "legacy/reader.json")
    with safe_open(str(weights), framework="pt", device="cpu") as handle:
        header = handle.metadata() or {}
    _check_fields(header, {k: str(v) for k, v in binding.items()}, "legacy weights")

    state = load_file(str(weights), device="cpu")
    for key, tensor in state.items():
        if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid tensor in legacy reader: {key}")
        if key.endswith(("_scale", "_temperature")) and not (tensor > 0).all():
            raise ValueError(f"Expected positive values for {key}")
    model = DualReadModel(hidden_size, config)
    model.load_state_dict(state, strict=True)
    if not torch.count_nonzero(model.stats.weight):
        raise ValueError("Missing decoder-statistics contribution")
    _check_fields(meta, {
        "psr_temperature": model.pik_temperature.item(),
        "per_temperature": model.pvisual_temperature.item(),
    }, "legacy/reader.json")
    return model.eval(), meta
