"""Protocol compliance record + protocol-v2 completion certification (PROTOCOL A/B #5).

Every formal v2 run emits an atomic ``protocol_compliance.json`` before training. Completion
certification is EXTENDED beyond the infra checks (exit=0 / 117 steps / 3 loadable checkpoints)
to also require: preflight PASS, runtime-consumption-hash match, effective exposure = 14,757,
padding exposure = 219 with gradient-weight sum 0, no schedule reorder, and the resolved config
unchanged during the run. ``run_completion.json`` references the compliance hash. A protocol-v1
pilot has no v2 compliance (its protocol hash differs) and is therefore auto-rejected.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

PROTOCOL_VERSION = "protocol_v2"
EFFECTIVE_EXPOSURE = 14_757          # 3 * 4919
PADDING_EXPOSURE = 219              # 3 * (39*128 - 4919)
FINAL_STEP = 117


class ComplianceError(RuntimeError):
    """Fail-closed error for protocol-compliance / certification violations."""


def protocol_hash(*, config_invariants: dict, schedule_registry_sha256: str,
                  seed_derivation_version: str, code_sha256: dict,
                  protocol_version: str = PROTOCOL_VERSION) -> str:
    """Stable identity of the protocol: a v1 run cannot reproduce it (different config /
    schedule / seed derivation / code), so v1 pilots fail the v2 protocol-hash check."""
    payload = json.dumps({
        "protocol_version": protocol_version,
        "config_invariants": config_invariants,
        "schedule_registry_sha256": schedule_registry_sha256,
        "seed_derivation_version": seed_derivation_version,
        "code_sha256": code_sha256,
    }, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_compliance(*, experiment_seed: int, method: str, protocol_hash_value: str,
                     code_sha256: dict, config_sha256: str, schedule_hashes: dict,
                     resolved_settings: dict, seed_derivation_version: str,
                     first_request_seeds: list, expected_steps: int, real_exposure: int,
                     padding_exposure: int, loader_contract: str, base_checkpoint: dict,
                     env_identity: dict, preflight_result: dict) -> dict:
    """Assemble the protocol_compliance.json content with a per-item PASS/FAIL summary."""
    items = {
        "preflight_pass": preflight_result.get("status") == "PASS",
        "expected_steps_117": expected_steps == FINAL_STEP,
        "real_exposure_14757": real_exposure == EFFECTIVE_EXPOSURE,
        "padding_exposure_219": padding_exposure == PADDING_EXPOSURE,
        "has_schedule_hashes": bool(schedule_hashes),
        "has_seed_derivation": bool(seed_derivation_version),
        "base_from_step0": base_checkpoint.get("from_step") == 0,
    }
    status = "PASS" if all(items.values()) else "FAIL"
    return {
        "schema": "protocol_compliance_v1",
        "protocol_version": PROTOCOL_VERSION,
        "protocol_hash": protocol_hash_value,
        "experiment_seed": experiment_seed,
        "method": method,
        "code_sha256": code_sha256,
        "config_sha256": config_sha256,
        "schedule_hashes": schedule_hashes,
        "resolved_settings": resolved_settings,
        "seed_derivation_version": seed_derivation_version,
        "first_request_seeds": first_request_seeds,
        "expected_steps": expected_steps,
        "real_exposure": real_exposure,
        "padding_exposure": padding_exposure,
        "loader_contract": loader_contract,
        "base_checkpoint": base_checkpoint,
        "env_identity": env_identity,
        "preflight": preflight_result,
        "checklist": items,
        "status": status,
    }


def _write_atomic(path: str | Path, obj: dict) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_compliance(path: str | Path, compliance: dict) -> str:
    """Atomically write protocol_compliance.json; returns its content hash (for run_completion)."""
    if compliance.get("status") != "PASS":
        # still write it (audit trail) but signal caller
        _write_atomic(path, compliance)
        raise ComplianceError(f"protocol compliance FAILED: {[k for k,v in compliance['checklist'].items() if not v]}")
    return _write_atomic(path, compliance)


def assert_protocol(compliance: dict | None) -> None:
    """Reject anything that is not a PASSing protocol-v2 compliance (auto-rejects v1 pilots,
    which have no such record / a different protocol version)."""
    if not compliance:
        raise ComplianceError("no protocol_compliance record (protocol-v1 run?) -> rejected")
    if compliance.get("protocol_version") != PROTOCOL_VERSION:
        raise ComplianceError(f"protocol_version {compliance.get('protocol_version')!r} != {PROTOCOL_VERSION}")
    if compliance.get("status") != "PASS":
        raise ComplianceError("protocol compliance status != PASS")


def certify_v2_completion(*, exit_code: int, final_step: int, three_loadable: bool,
                          compliance_hash: str, preflight_pass: bool, runtime_hash_match: bool,
                          real_exposure: int, padding_exposure: int,
                          padding_gradient_weight_sum: float, no_reorder: bool,
                          config_unchanged: bool) -> dict:
    """Extended v2 completion certificate. accepted only if ALL hold. ``run_completion.json``
    must embed the returned dict (which references ``compliance_hash``)."""
    crit = {
        "exit_0": exit_code == 0,
        "steps_117_complete": final_step == FINAL_STEP,
        "three_checkpoints_loadable": bool(three_loadable),
        "preflight_pass": bool(preflight_pass),
        "runtime_consumption_hash_match": bool(runtime_hash_match),
        "effective_exposure_14757": real_exposure == EFFECTIVE_EXPOSURE,
        "padding_exposure_219": padding_exposure == PADDING_EXPOSURE,
        "padding_zero_gradient": float(padding_gradient_weight_sum) == 0.0,
        "no_schedule_reorder": bool(no_reorder),
        "resolved_config_unchanged": bool(config_unchanged),
    }
    return {
        "protocol_version": PROTOCOL_VERSION,
        "compliance_hash": compliance_hash,
        "status": "SUCCESS" if all(crit.values()) else "FAILED",
        "accepted": all(crit.values()),
        "acceptance_criteria": crit,
    }
