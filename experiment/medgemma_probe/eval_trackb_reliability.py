#!/usr/bin/env python3
"""Aligned 3-seed reliability table for the MedGemma Track-B baselines (DCPO, VL-Calibration).

This is a generalization of ``scripts/finalize_medgemma_multiseed.py`` (which built the
published DualRead / RLVR / RLCR rows) to the Track-B methods, so DCPO and VL go through the
*identical* evaluation framework: the same evaluator (``scripts/eval_final_vlm_reliability.py``),
the same six-metric suite (ACC / ECE-15 / Brier / AUROC / AURC), the same manifests
(``slake_test``, ``vqa_rad_600``), the same bootstrap seed, and the same ``tie_aware_aurc``.
No new metric code — only the per-method confidence field differs:

    DCPO            : verbalized token confidence -> confidence_field="c" (shared contract)
    VL-Calibration  : native dual confidence, frozen harmonic aggregation
                      -> confidence_field="c" as well (the generator writes the harmonic value
                         into "c" via parse_vl_native.confidence_for_reward; see the harness doc)

The per-seed predictions.jsonl consumed here is produced on GPU beforehand by the aligned
greedy generator (natural answer + shared parser + correct_v2) — see TRACKB_EVAL_HARNESS.md.
This script itself is CPU-only: it builds the reliability configs, runs the shared evaluator,
and aggregates the three actor seeds to mean +/- std. It refuses to run until every seed's
predictions exist, so it can be queued to fire the moment generation finishes.

Usage:
    python -m medgemma_probe.eval_trackb_reliability --method dcpo \
        --pred-root medgemma_probe/trackb_eval/dcpo \
        --out medgemma_probe/trackb_eval/dcpo/reliability_3seed.json

Layout expected under --pred-root:
    seed{17,29,43}/{slake_test,vqa_rad_600}/predictions.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
EVALUATOR = EXP / "scripts" / "eval_final_vlm_reliability.py"
MANIFESTS = {
    "slake_test": EXP / "manifests" / "slake_test.jsonl",
    "vqa_rad_600": EXP / "manifests" / "vqa_rad_600.jsonl",
}
METRICS = ("accuracy", "ece_width15", "brier", "auroc", "aurc")
SEEDS = (17, 29, 43)
# Frozen to match the published MedGemma DualRead/RLVR/RLCR table exactly.
N_BOOT = 10000
BOOT_SEED = "20260720"

sys.path.insert(0, str(EXP))
from scripts.compare_locked_reliability_systems import tie_aware_aurc  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def predictions_path(pred_root: Path, seed: int, split: str) -> Path:
    return pred_root / f"seed{seed}" / split / "predictions.jsonl"


def evaluate(method: str, pred_root: Path, out_dir: Path, seed: int, split: str,
             confidence_field: str) -> Path:
    system = f"medgemma_{method}_seed{seed}"
    # Absolute paths: eval_final_vlm_reliability.py resolves relative paths against the config
    # file's own directory, which double-prepends when pred_root is relative.
    pred = predictions_path(pred_root, seed, split).resolve()
    config_path = out_dir / f"seed{seed}_{split}_config.json"
    output_path = out_dir / f"seed{seed}_{split}.json"
    config = {
        "schema": "final_vlm_reliability_config_v1",
        "deployment": {
            "dataset": f"{split} MedGemma {method} seed{seed}",
            "manifest": str(MANIFESTS[split].resolve()),
            "systems": {
                system: {
                    "architecture": "gemma3_medgemma",
                    "predictions": str(pred),
                    "confidence_field": confidence_field,
                    "correctness_field": "z",
                }
            },
        },
    }
    atomic_json(config_path, config)
    if not output_path.is_file():
        subprocess.run(
            [sys.executable, str(EVALUATOR), "--config", str(config_path),
             "--output", str(output_path), "--normalized-dir", str(out_dir / "normalized"),
             "--n-boot", str(N_BOOT), "--seed", BOOT_SEED],
            check=True,
        )
    return output_path


def point(result_path: Path, pred_root: Path, method: str, seed: int, split: str,
          confidence_field: str) -> dict[str, float]:
    data = json.loads(result_path.read_text())
    system = f"medgemma_{method}_seed{seed}"
    values = data["deployment"]["evaluation"]["scopes"]["overall"]["point"][system]
    out = {m: float(values[m]) for m in METRICS if m in values}
    # AURC recomputed from the raw confidence via the same tie-aware routine as the published
    # table, so the number is identical in provenance to DualRead's.
    rows = [json.loads(l) for l in predictions_path(pred_root, seed, split).read_text().splitlines()
            if l.strip()]
    out["aurc"] = tie_aware_aurc(
        np.asarray([float(r[confidence_field]) for r in rows], float),
        np.asarray([int(r["z"]) for r in rows], int),
    )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["dcpo", "vl_calibration"])
    ap.add_argument("--pred-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--confidence-field", default="c",
                    help="prediction field holding confidence in [0,1] (DCPO verbalized / VL harmonic)")
    a = ap.parse_args(argv)
    out_dir = a.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fail closed: every seed x split prediction must exist before any evaluation.
    missing = [str(predictions_path(a.pred_root, s, sp))
               for s in SEEDS for sp in MANIFESTS
               if not predictions_path(a.pred_root, s, sp).is_file()]
    if missing:
        print("[trackb-eval] predictions not ready; NOT evaluating:\n  " + "\n  ".join(missing))
        return 2

    per_seed: dict[str, dict[str, dict[str, float]]] = {}
    sources: dict[str, dict[str, dict[str, str]]] = {}
    for seed in SEEDS:
        per_seed[str(seed)] = {}
        sources[str(seed)] = {}
        for split in MANIFESTS:
            rp = evaluate(a.method, a.pred_root, out_dir, seed, split, a.confidence_field)
            per_seed[str(seed)][split] = point(rp, a.pred_root, a.method, seed, split,
                                               a.confidence_field)
            sources[str(seed)][split] = {"path": str(rp.resolve()), "sha256": sha256(rp)}

    # 3-seed mean +/- std, identical aggregation to the published table.
    agg: dict[str, dict[str, dict[str, float]]] = {}
    for split in MANIFESTS:
        agg[split] = {}
        for metric in METRICS:
            vals = [per_seed[str(s)][split][metric] for s in SEEDS
                    if metric in per_seed[str(s)][split]]
            agg[split][metric] = {
                "mean": statistics.mean(vals),
                "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
                "seeds": {str(s): per_seed[str(s)][split].get(metric) for s in SEEDS},
            }

    atomic_json(a.out, {
        "schema": "trackb_reliability_3seed_v1",
        "method": a.method,
        "backbone": "medgemma_gemma3_2gpu",
        "framework": "identical to scripts/finalize_medgemma_multiseed.py (shared evaluator, "
                     "manifests, metrics, bootstrap, tie_aware_aurc)",
        "metrics": list(METRICS),
        "n_boot": N_BOOT,
        "bootstrap_seed": BOOT_SEED,
        "aggregate": agg,
        "per_seed": per_seed,
        "sources": sources,
    })
    print(f"[trackb-eval] wrote {a.out}")
    for split in MANIFESTS:
        row = "  ".join(f"{m}={agg[split][m]['mean']:.4f}+/-{agg[split][m]['std']:.4f}"
                        for m in METRICS)
        print(f"  {split}: {row}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
