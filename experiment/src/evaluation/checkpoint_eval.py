"""Offline validation evaluation + selection driver.

For each run and each saved checkpoint in {39, 78, 117}:
  1. verify the FSDP checkpoint is loadable (else it is dropped -> selector fails closed);
  2. merge FSDP shards -> HF into a TEMP dir (EasyR1 ``model_merger``, symlinked shards so
     the original checkpoint is untouched);
  3. greedy (temp-0) evaluate on SLAKE **validation** with the shared parser + correct_v2;
  4. compute the selection metrics (accuracy, AURC, within-family AUROC, positive Brier);
  5. record frozen-input hashes;
  6. delete the temp merged model; keep the original checkpoint, predictions and metrics.
Then :mod:`select_checkpoint` picks the checkpoint per the frozen rule.

Zero-touch discipline (hard-guarded): only SLAKE validation is ever read here; test /
VQA-RAD / corruption manifests are refused. The heavy steps (merge, vLLM/HF generation)
run AFTER all training finishes; the pure metric/hashing/selection path is torch-free and
unit-tested with synthetic fixtures.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..data.hashing import sha256_file, sha256_obj
from ..data.schema import read_manifest
from . import metrics as M
from . import fm_audit as FM
from . import run as evalrun
from .select_checkpoint import (
    CandidateMetrics, SelectionError, REQUIRED_STEPS, REQUIRED_FINAL_STEP,
    select_checkpoint, rvlr_reference_accuracy, check_run_acceptance,
    write_json_atomic, rewrite_checkpoint_tracker,
)

EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = EXPERIMENT_ROOT.parent
VALIDATION_MANIFEST = EXPERIMENT_ROOT / "manifests" / "slake_validation.jsonl"

# Frozen-input source files hashed for provenance (requirement 8).
_FROZEN_SOURCES = {
    "family_map": EXPERIMENT_ROOT / "src" / "data" / "family_map.py",
    "prompt": EXPERIMENT_ROOT / "configs" / "prompts" / "shared_prompt.jinja",
    "parser": EXPERIMENT_ROOT / "src" / "data" / "parser.py",
    "grader": EXPERIMENT_ROOT / "src" / "data" / "correct_v2.py",
}
_CODE_SOURCES = {
    "select_checkpoint": Path(__file__).with_name("select_checkpoint.py"),
    "checkpoint_eval": Path(__file__),
    "metrics": Path(__file__).with_name("metrics.py"),
    "fm_audit": Path(__file__).with_name("fm_audit.py"),
    "run": Path(__file__).with_name("run.py"),
}

_FORBIDDEN_MANIFEST_TOKENS = ("test", "vqa", "rad", "ood", "corrupt")


# --------------------------------------------------------------------------- #
# Guards
# --------------------------------------------------------------------------- #

def assert_validation_only(manifest_path: str | Path) -> None:
    """Refuse anything that is not the SLAKE validation manifest (zero-touch)."""
    name = Path(manifest_path).name.lower()
    if "validation" not in name:
        raise SelectionError(f"selection may only read SLAKE validation; got {name!r}")
    if any(tok in name for tok in _FORBIDDEN_MANIFEST_TOKENS):
        raise SelectionError(f"forbidden (test/OOD/corruption) manifest for selection: {name!r}")


# --------------------------------------------------------------------------- #
# Metrics from predictions (torch-free; unit-tested with synthetic predictions)
# --------------------------------------------------------------------------- #

def metrics_for_selection(predictions: list[dict]) -> dict:
    """Compute the four selection metrics on the overall validation set.

    ``within_family_auroc`` = AUC_W from the exact family-marginal decomposition
    (``None`` if the set has a single correctness label -> selector fails closed).
    ``brier`` is the positive Brier score (lower better)."""
    if not predictions:
        raise SelectionError("empty predictions -> fail closed")
    c = np.asarray([p["c"] for p in predictions], dtype=np.float64)
    z = np.asarray([int(p["z"]) for p in predictions], dtype=np.int64)
    fam = [p["family"] for p in predictions]
    decomp = FM.fm_decomposition(c, z, fam)
    return {
        "n": int(len(z)),
        "accuracy": float(z.mean()),
        "aurc": M.aurc(c, z),
        "within_family_auroc": (decomp.auc_w if decomp is not None else None),
        "brier": M.brier(c, z),
    }


# --------------------------------------------------------------------------- #
# Loadability + merge (torch / subprocess; run at batch time)
# --------------------------------------------------------------------------- #

def check_loadable(actor_dir: str | Path, world_size: int = 4) -> bool:
    """Cheap integrity check: every extra_state shard torch-loads and every model
    shard is a valid archive with a data.pkl (no full tensor read)."""
    import zipfile
    import torch

    actor = Path(actor_dir)
    for r in range(world_size):
        es = actor / f"extra_state_world_size_{world_size}_rank_{r}.pt"
        mp = actor / f"model_world_size_{world_size}_rank_{r}.pt"
        if not es.exists() or not mp.exists():
            return False
        try:
            torch.load(es, map_location="cpu", weights_only=False)
            with zipfile.ZipFile(mp) as zf:
                if not any(n.endswith("data.pkl") for n in zf.namelist()):
                    return False
        except Exception:
            return False
    return True


def merge_checkpoint(actor_dir: str | Path, work_root: str | Path, tag: str,
                     backend_python: str, merger_script: str,
                     world_size: int = 4) -> Path:
    """Merge FSDP shards -> HF into a temp dir (original checkpoint untouched).

    Returns the merged HF dir. Symlinks the big shard files and copies the small
    ``huggingface/`` config/tokenizer, so nothing is written back into the run dir."""
    actor = Path(actor_dir)
    work_dir = Path(work_root) / tag
    tmp_actor = work_dir / "actor"
    if tmp_actor.exists():
        shutil.rmtree(work_dir)
    tmp_actor.mkdir(parents=True)
    for r in range(world_size):
        for kind in ("model", "optim", "extra_state"):
            src = actor / f"{kind}_world_size_{world_size}_rank_{r}.pt"
            if src.exists():
                (tmp_actor / src.name).symlink_to(src.resolve())
    shutil.copytree(actor / "huggingface", tmp_actor / "huggingface")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    subprocess.run([backend_python, merger_script, "--local_dir", str(tmp_actor)],
                   check=True, env=env)
    merged = tmp_actor / "huggingface"
    if not (merged / "config.json").exists() or not list(merged.glob("*.safetensors")):
        raise SelectionError(f"merge produced no HF weights in {merged}")
    return merged


def cleanup_merged(work_root: str | Path, tag: str) -> None:
    """Delete the temp merged model; keep original checkpoint / predictions / metrics."""
    wd = Path(work_root) / tag
    if wd.exists():
        shutil.rmtree(wd)


# --------------------------------------------------------------------------- #
# Provenance hashing (requirement 8)
# --------------------------------------------------------------------------- #

def frozen_input_hashes(actor_dir: str | Path, merged_dir: str | Path | None,
                        manifest: str | Path, eval_config: dict,
                        world_size: int = 4) -> dict:
    actor = Path(actor_dir)
    shards = sorted([p for p in actor.glob(f"*_world_size_{world_size}_rank_*.pt")])
    original_shards = [{"name": p.name, "size": p.stat().st_size, "sha256": sha256_file(p)}
                       for p in shards]
    merged = None
    if merged_dir is not None:
        md = Path(merged_dir)
        merged = {p.name: sha256_file(p)
                  for p in sorted(list(md.glob("*.safetensors")) + [md / "config.json"])
                  if p.exists()}
    return {
        "original_shards": original_shards,
        "merged_model": merged,
        "validation_manifest": {"path": str(manifest), "sha256": sha256_file(manifest)},
        "frozen_sources": {k: sha256_file(v) for k, v in _FROZEN_SOURCES.items() if v.exists()},
        "evaluator_config": {"config": eval_config, "sha256": sha256_obj(eval_config)},
        "code_version": {k: sha256_file(v) for k, v in _CODE_SOURCES.items() if v.exists()},
    }


# --------------------------------------------------------------------------- #
# Per-checkpoint evaluation
# --------------------------------------------------------------------------- #

def evaluate_checkpoint(actor_dir: str | Path, engine: evalrun.Engine, *,
                        manifest: str | Path = VALIDATION_MANIFEST,
                        merged_dir: str | Path | None = None,
                        predictions_out: str | Path | None = None,
                        eval_config: dict | None = None,
                        vl_native: bool = False) -> dict:
    """Greedy-evaluate one (already-merged) checkpoint on SLAKE validation and return
    {metrics, hashes, n}. ``engine`` implements run.Engine; injected fake in tests.
    ``vl_native`` selects the VL-Calibration dual-confidence parser."""
    assert_validation_only(manifest)
    eval_config = eval_config or {"decoder": "greedy", "temperature": 0.0,
                                  "manifest": Path(manifest).name,
                                  "parser": "vl_native" if vl_native else "shared"}
    records = read_manifest(manifest)
    provenance = {"checkpoint": str(actor_dir), "evaluation": "offline_validation"}
    rows = evalrun.generate_and_score(
        records, engine, provenance, greedy=True, vl_native=vl_native)
    if predictions_out is not None:
        evalrun.write_predictions(rows, str(predictions_out))
    metrics = metrics_for_selection(rows)
    hashes = frozen_input_hashes(actor_dir, merged_dir, manifest, eval_config)
    return {"metrics": metrics, "hashes": hashes, "n": metrics["n"],
            "predictions": None if predictions_out else rows}


# --------------------------------------------------------------------------- #
# Selection over a run's three checkpoints
# --------------------------------------------------------------------------- #

def candidate_from_eval(step: int, actor_dir: str | Path, eval_result: dict) -> CandidateMetrics:
    m = eval_result["metrics"]
    return CandidateMetrics(
        step=step, accuracy=m["accuracy"], aurc=m["aurc"],
        within_family_auroc=m["within_family_auroc"], brier=m["brier"],
        checkpoint_path=str(actor_dir),
    )


def select_and_write(run_dir: str | Path, candidates: list[CandidateMetrics],
                     rvlr_reference: float, *, method: str, seed: int,
                     per_checkpoint: dict | None = None) -> dict:
    """Run the frozen selector and atomically write the authoritative record +
    rewrite checkpoint_tracker.json. ``per_checkpoint`` (step -> {metrics,hashes}) is
    stored alongside for provenance."""
    result = select_checkpoint(candidates, rvlr_reference, method=method, seed=seed)
    result["per_checkpoint"] = per_checkpoint or {}
    run_dir = Path(run_dir)
    write_json_atomic(run_dir / "checkpoint_selection.json", result)
    rewrite_checkpoint_tracker(run_dir / "ckpt" / "checkpoint_tracker.json", result)
    return result


# --------------------------------------------------------------------------- #
# Per-checkpoint state machine (PENDING -> MERGED -> EVALUATED -> VERIFIED ->
# CLEANED; FAILED on error). State + metrics + hashes persist under the run dir;
# only the temp merged model is deleted. All CLI logic lives here (bash only
# orchestrates GPUs/parallelism -- see scripts/offline_select.sh).
# --------------------------------------------------------------------------- #

STATES = ("PENDING", "MERGED", "EVALUATED", "VERIFIED", "CLEANED", "FAILED")
_RESUME_KEYS = ("validation_manifest", "code_version", "frozen_sources",
                "original_shards", "evaluator_config")
_EXPECTED_PATH = EXPERIMENT_ROOT / "manifests" / "offline_selection_expected.json"


def _expected() -> dict:
    return json.loads(_EXPECTED_PATH.read_text(encoding="utf-8"))


def _write_text_atomic(path: str | Path, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def _state_dir(run_dir: str | Path, step: int) -> Path:
    return Path(run_dir) / "offline_eval" / f"step_{step}"


def read_state(run_dir: str | Path, step: int) -> str | None:
    f = _state_dir(run_dir, step) / "state"
    return f.read_text(encoding="utf-8").strip() if f.exists() else None


def write_state(run_dir: str | Path, step: int, state: str) -> None:
    assert state in STATES, state
    _write_text_atomic(_state_dir(run_dir, step) / "state", state)


def _is_finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _resume_valid(run_dir, step, actor, manifest, eval_config) -> bool:
    """A checkpoint may be reused only if state is VERIFIED/CLEANED AND every resume
    hash matches the current inputs. Partial states never count as success."""
    if read_state(run_dir, step) not in ("VERIFIED", "CLEANED"):
        return False
    sd = _state_dir(run_dir, step)
    hp, mp = sd / "hashes.json", sd / "metrics.json"
    if not hp.exists() or not mp.exists():
        return False
    try:
        saved = json.loads(hp.read_text(encoding="utf-8"))
        cur = frozen_input_hashes(actor, None, manifest, eval_config)
    except Exception:
        return False
    return all(saved.get(k) == cur.get(k) for k in _RESUME_KEYS)


def eval_one(run_id: str, run_dir: str | Path, step: int, *, gpu: str,
             work_root: str | Path, backend_python: str, merger_script: str,
             repo_root: str, manifest: str | Path, merge_lock: str | Path,
             vl_native: bool = False, prompt_path: str | None = None,
             resume: bool = True) -> dict:
    """Evaluate one checkpoint through the atomic state machine. Merges are
    serialized across workers by ``merge_lock`` (flock); everything else runs on the
    caller-assigned GPU. Raises on failure (leaving state FAILED + error.txt)."""
    actor = Path(run_dir) / "ckpt" / f"global_step_{step}" / "actor"
    sd = _state_dir(run_dir, step)
    sd.mkdir(parents=True, exist_ok=True)
    tag = f"{run_id}__step{step}"
    eval_config = {"decoder": "greedy", "temperature": 0.0,
                   "manifest": Path(manifest).name,
                   "parser": "vl_native" if vl_native else "shared"}
    try:
        assert_validation_only(manifest)
        if not actor.is_dir():
            raise SelectionError(f"missing actor dir {actor}")
        if resume and _resume_valid(run_dir, step, actor, manifest, eval_config):
            return {"step": step, "state": read_state(run_dir, step), "reused": True}
        write_state(run_dir, step, "PENDING")
        if not check_loadable(actor):
            raise SelectionError(f"checkpoint not loadable: {actor}")

        import fcntl  # serialize merges (shared-disk I/O)
        with open(merge_lock, "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                merged = merge_checkpoint(actor, work_root, tag, backend_python, merger_script)
                write_state(run_dir, step, "MERGED")
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)

        from .hf_engine import HFQwen3VLEngine
        engine = HFQwen3VLEngine(str(merged), repo_root, prompt_path=prompt_path)
        res = evaluate_checkpoint(actor, engine, manifest=manifest, merged_dir=merged,
                                  predictions_out=sd / "predictions.jsonl",
                                  eval_config=eval_config, vl_native=vl_native)
        write_state(run_dir, step, "EVALUATED")

        m, exp = res["metrics"], _expected()
        if res["n"] != exp["n"] or not all(_is_finite(m[k]) for k in ("accuracy", "aurc", "brier")):
            raise SelectionError(f"eval produced n={res['n']} (expected {exp['n']}) "
                                 f"or non-finite metrics {m}")
        write_json_atomic(sd / "metrics.json", m)
        write_json_atomic(sd / "hashes.json", res["hashes"])
        write_state(run_dir, step, "VERIFIED")
        cleanup_merged(work_root, tag)          # only the script-created temp dir
        write_state(run_dir, step, "CLEANED")
        return {"step": step, "state": "CLEANED", "reused": False, "metrics": m}
    except Exception as e:  # noqa: BLE001
        _write_text_atomic(sd / "error.txt", f"{type(e).__name__}: {e}\n")
        write_state(run_dir, step, "FAILED")
        cleanup_merged(work_root, tag)          # never touches original shards
        raise


def _load_run_candidates(run_dir: str | Path) -> list[CandidateMetrics]:
    """Build the 3 CandidateMetrics from VERIFIED per-checkpoint metrics; raise if any
    step is not VERIFIED or its metrics/hashes are missing (-> run stays INCOMPLETE)."""
    cands = []
    for t in REQUIRED_STEPS:
        sd = _state_dir(run_dir, t)
        if read_state(run_dir, t) not in ("VERIFIED", "CLEANED"):
            raise SelectionError(f"{Path(run_dir).name} step {t} not VERIFIED")
        mp, hp = sd / "metrics.json", sd / "hashes.json"
        if not mp.exists() or not hp.exists():
            raise SelectionError(f"{Path(run_dir).name} step {t} missing metrics/hashes")
        m = json.loads(mp.read_text(encoding="utf-8"))
        cands.append(CandidateMetrics(
            step=t, accuracy=m["accuracy"], aurc=m["aurc"],
            within_family_auroc=m["within_family_auroc"], brier=m["brier"],
            checkpoint_path=str(Path(run_dir) / "ckpt" / f"global_step_{t}" / "actor")))
    return cands


def _step_metrics_finite(run_dir: str | Path, step: int) -> bool:
    mp = _state_dir(run_dir, step) / "metrics.json"
    if not mp.exists():
        return False
    m = json.loads(mp.read_text(encoding="utf-8"))
    return (all(_is_finite(m.get(k)) for k in ("accuracy", "aurc", "brier"))
            and m.get("within_family_auroc") is not None and _is_finite(m.get("within_family_auroc")))


def read_completion_cert(run_dir: str | Path) -> dict | None:
    """Normalized completion certificate for a run, or None (UNCERTIFIED). Sources: the
    provenance acceptance block (provenance-gated run, e.g. RLVR-43 attempt2), else the
    atomic ``run_completion.json`` written after the training subprocess returns."""
    run_dir = Path(run_dir)
    prov_p = run_dir / "provenance.json"
    if prov_p.exists():
        p = json.loads(prov_p.read_text(encoding="utf-8"))
        pa = p.get("physical_attempt_id", "attempt2")
        a = p.get(pa, {}) or {}
        return {"status": a.get("status"), "exit_code": a.get("exit_code"),
                "global_step": a.get("global_step"),
                "accepted_as_formal": a.get("accepted_as_formal"), "source": f"provenance:{pa}"}
    rc_p = run_dir / "run_completion.json"
    if rc_p.exists():
        c = json.loads(rc_p.read_text(encoding="utf-8"))
        c.setdefault("source", "run_completion.json")
        return c
    return None


def assert_run_accepted(run_dir: str | Path) -> dict:
    """Fail-closed infra-acceptance gate (raises SelectionError if the run may not feed
    selection). Enforces 3 checkpoints loadable + finite metrics AND an atomic completion
    certificate (status=SUCCESS / exit_code=0 / global_step=117, + accepted_as_formal for a
    provenance-gated run). No certificate -> UNCERTIFIED -> rejected."""
    run_dir = Path(run_dir)
    completion = read_completion_cert(run_dir)
    per_step = {}
    for t in REQUIRED_STEPS:
        actor = run_dir / "ckpt" / f"global_step_{t}" / "actor"
        per_step[t] = {"loadable": bool(actor.is_dir() and check_loadable(actor)),
                       "metrics_finite": _step_metrics_finite(run_dir, t)}
    ok, reasons = check_run_acceptance(per_step=per_step, completion=completion)
    if not ok:
        raise SelectionError(f"run {run_dir.name} NOT accepted (infra gate): {reasons}")
    return {"accepted": True, "cert_source": (completion or {}).get("source")}


def _loadable_map(run_dir: Path) -> dict:
    return {t: (run_dir / "ckpt" / f"global_step_{t}" / "actor").is_dir()
            and check_loadable(run_dir / "ckpt" / f"global_step_{t}" / "actor")
            for t in REQUIRED_STEPS}


def write_run_completion(run_dir: str | Path, exit_code: int, final_step: int,
                         source: str = "queue_wrapper") -> dict:
    """Atomically write ``run_completion.json`` for a NON-provenance run (the whole 27-run
    matrix except RLVR-43 attempt2). SUCCESS only if exit_code==0 AND final_step==117 AND all
    three checkpoints loadable. Checkpoint metric *finiteness* is intentionally NOT part of
    this training-completion cert — it stays a separate selection-stage check."""
    run_dir = Path(run_dir)
    loadable = _loadable_map(run_dir)
    crit = {"exit_0": exit_code == 0, "steps_117_complete": final_step == REQUIRED_FINAL_STEP,
            "three_checkpoints_loadable": all(loadable.values())}
    success = all(crit.values())
    cert = {"status": "SUCCESS" if success else "FAILED", "exit_code": exit_code,
            "global_step": final_step, "acceptance_criteria": crit,
            "certified_utc": datetime.now(timezone.utc).isoformat(), "source": source,
            "note": "training-completion certificate; metric finiteness checked separately at selection"}
    write_json_atomic(run_dir / "run_completion.json", cert)
    return cert


def certify_run_completion(run_dir: str | Path, exit_code: int, final_global_step: int) -> dict:
    """At attempt completion, atomically set the PROVENANCE acceptance block (RLVR-43
    attempt2). SUCCESS/accepted_as_formal=true ONLY IF exit_code==0 AND
    final_global_step==117 AND all three checkpoints loadable; else FAILED. This is a
    TRAINING-COMPLETION certificate — checkpoint metric *finiteness* is deliberately NOT
    checked here (it is checked separately at the selection stage, after offline eval, in
    check_run_acceptance). Matches write_run_completion for consistency. Never mistakes a
    post-117 crash for formal (exit_code / final_step gate)."""
    run_dir = Path(run_dir)
    prov_p = run_dir / "provenance.json"
    if not prov_p.exists():
        raise SelectionError(f"no provenance.json in {run_dir}")
    p = json.loads(prov_p.read_text(encoding="utf-8"))
    pa = p.get("physical_attempt_id", "attempt2")
    loadable = _loadable_map(run_dir)
    crit = {"exit_0": exit_code == 0, "steps_117_complete": final_global_step == REQUIRED_FINAL_STEP,
            "three_checkpoints_loadable": all(loadable.values())}
    accepted = all(crit.values())
    p[pa].update({"exit_code": exit_code, "global_step": final_global_step,
                  "status": "SUCCESS" if accepted else "FAILED",
                  "accepted_as_formal": accepted, "acceptance_criteria": crit})
    p["status"] = f"{pa}_{'accepted' if accepted else 'failed'}"
    write_json_atomic(prov_p, p)
    return {"accepted_as_formal": accepted, "acceptance_criteria": crit}


def certify(run_dir: str | Path, exit_code: int, final_step: int) -> dict:
    """Unified completion certifier: provenance-gated run -> update provenance acceptance;
    otherwise -> write run_completion.json. Returns {accepted, ...}."""
    run_dir = Path(run_dir)
    if (run_dir / "provenance.json").exists():
        r = certify_run_completion(run_dir, exit_code, final_step)
        return {"accepted": r["accepted_as_formal"], **r, "kind": "provenance"}
    cert = write_run_completion(run_dir, exit_code, final_step, source="certify")
    return {"accepted": cert["status"] == "SUCCESS", "status": cert["status"],
            "acceptance_criteria": cert["acceptance_criteria"], "kind": "run_completion"}


def select_run(run_id: str, run_dir: str | Path, rlvr_run_dir: str | Path,
               method: str, seed: int) -> dict:
    """Select this run's checkpoint. Refuses (fail closed) unless BOTH this run and its
    same-seed RLVR reference pass the infra-acceptance gate; tracker is rewritten ONLY when
    all 3 method candidates + the RLVR reference (VERIFIED, hashes present, accepted) resolve."""
    assert_run_accepted(run_dir)
    assert_run_accepted(rlvr_run_dir)
    method_cands = _load_run_candidates(run_dir)
    rlvr_cands = _load_run_candidates(rlvr_run_dir)
    ref = rvlr_reference_accuracy(rlvr_cands)
    per_ck = {str(t): {"metrics": json.loads((_state_dir(run_dir, t) / "metrics.json").read_text()),
                       "hashes": json.loads((_state_dir(run_dir, t) / "hashes.json").read_text())}
              for t in REQUIRED_STEPS}
    return select_and_write(run_dir, method_cands, ref, method=method, seed=seed,
                            per_checkpoint=per_ck)


def preflight(run_dirs: dict[str, str], manifest: str | Path) -> dict:
    """Torch-free preflight: env metrics import, validation-manifest hash + n vs the
    frozen expected, frozen code/source hashes present, and each listed run's three
    checkpoint dirs + shard files exist. GPU-free check is done in bash."""
    checks, ok = [], True

    def add(name, passed, detail=""):
        nonlocal ok
        ok = ok and passed
        checks.append({"check": name, "ok": bool(passed), "detail": detail})

    exp = _expected()
    cur_sha = sha256_file(manifest)
    n = sum(1 for line in open(manifest, encoding="utf-8") if line.strip())
    add("validation_manifest_hash", cur_sha == exp["sha256"] and n == exp["n"],
        f"n={n} sha={cur_sha[:12]} expected n={exp['n']} sha={exp['sha256'][:12]}")
    add("frozen_source_hashes", all(v.exists() for v in _FROZEN_SOURCES.values()),
        {k: sha256_file(v)[:12] for k, v in _FROZEN_SOURCES.items() if v.exists()})
    add("frozen_code_hashes", all(v.exists() for v in _CODE_SOURCES.values()),
        {k: sha256_file(v)[:12] for k, v in _CODE_SOURCES.items() if v.exists()})
    for run_id, rd in run_dirs.items():
        for t in REQUIRED_STEPS:
            actor = Path(rd) / "ckpt" / f"global_step_{t}" / "actor"
            n_shard = len(list(actor.glob("model_world_size_*_rank_*.pt")))
            add(f"{run_id}:step{t}:checkpoint", actor.is_dir() and n_shard == 4,
                f"{actor} shards={n_shard}")
    return {"ok": ok, "manifest": str(manifest), "checks": checks}


def main(argv=None):
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="Offline checkpoint eval/select worker (orchestrated by scripts/offline_select.sh)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("eval-one", help="evaluate one checkpoint through the state machine")
    pe.add_argument("--run-id", required=True); pe.add_argument("--run-dir", required=True)
    pe.add_argument("--step", type=int, required=True); pe.add_argument("--gpu", required=True)
    pe.add_argument("--work-root", required=True); pe.add_argument("--backend-python", required=True)
    pe.add_argument("--merger-script", required=True); pe.add_argument("--repo-root", required=True)
    pe.add_argument("--manifest", default=str(VALIDATION_MANIFEST))
    pe.add_argument("--merge-lock", required=True)
    pe.add_argument("--vl-native", action="store_true"); pe.add_argument("--prompt", default=None)
    pe.add_argument("--no-resume", action="store_true")

    ps = sub.add_parser("select-run", help="select this run's checkpoint (needs RLVR ref)")
    ps.add_argument("--run-id", required=True); ps.add_argument("--run-dir", required=True)
    ps.add_argument("--rlvr-run-dir", required=True)
    ps.add_argument("--method", required=True); ps.add_argument("--seed", type=int, required=True)

    pf = sub.add_parser("preflight", help="env/manifest/checkpoint/code-hash preflight")
    pf.add_argument("--manifest", default=str(VALIDATION_MANIFEST))
    pf.add_argument("--run", action="append", default=[], metavar="RUN_ID=RUN_DIR")

    pc = sub.add_parser("certify", help="set provenance acceptance at run completion")
    pc.add_argument("--run-dir", required=True)
    pc.add_argument("--exit-code", type=int, required=True)
    pc.add_argument("--final-step", type=int, required=True)

    a = ap.parse_args(argv)
    if a.cmd == "eval-one":
        r = eval_one(a.run_id, a.run_dir, a.step, gpu=a.gpu, work_root=a.work_root,
                     backend_python=a.backend_python, merger_script=a.merger_script,
                     repo_root=a.repo_root, manifest=a.manifest, merge_lock=a.merge_lock,
                     vl_native=a.vl_native, prompt_path=a.prompt, resume=not a.no_resume)
        print(json.dumps(r)); return 0
    if a.cmd == "select-run":
        r = select_run(a.run_id, a.run_dir, a.rlvr_run_dir, a.method, a.seed)
        print(json.dumps({"selected_step": r["selected_step"],
                          "accuracy_guard_failed": r["accuracy_guard_failed"],
                          "decisive": r["decisive_criterion"]})); return 0
    if a.cmd == "preflight":
        run_dirs = dict(x.split("=", 1) for x in a.run)
        rep = preflight(run_dirs, a.manifest)
        print(json.dumps(rep, indent=2)); return 0 if rep["ok"] else 3
    if a.cmd == "certify":
        r = certify(a.run_dir, a.exit_code, a.final_step)
        print(json.dumps(r)); return 0 if r["accepted"] else 3
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
