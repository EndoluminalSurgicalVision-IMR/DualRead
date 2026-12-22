#!/usr/bin/env python3
"""Materialize the preregistered MedGemma three-actor-seed reliability table."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import statistics
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(os.environ.get("DUALREAD_REPO", Path(__file__).resolve().parents[2]))
EXP = ROOT / "experiment"
OUT = EXP / "artifacts" / "natural_visual_verifier" / "medgemma_2gpu_3seed_prospective_v1"
EVALUATOR = EXP / "scripts" / "eval_final_vlm_reliability.py"
MANIFESTS = {
    "slake_test": EXP / "manifests" / "slake_test.jsonl",
    "vqa_rad_600": EXP / "manifests" / "vqa_rad_600.jsonl",
}
RUNS = {
    43: EXP / "medgemma_probe" / "dualread_runs" /
        "medgemma_dualread_existing_rlvr_seed43_gpu23_v2",
    17: EXP / "medgemma_probe" / "dualread_runs" /
        "medgemma_dualread_seed17_2gpu_prospective1",
    29: EXP / "medgemma_probe" / "dualread_runs" /
        "medgemma_dualread_seed29_2gpu_prospective1",
}
ACTORS = {
    43: EXP / "medgemma_probe" / "runs" / "medgemma_rlvr_seed43_2gpu" /
        "ckpt" / "global_step_117" / "actor" / "huggingface",
    17: EXP / "medgemma_probe" / "runs" / "medgemma_rlvr_seed17_2gpu_prospective1" /
        "ckpt" / "global_step_117" / "actor" / "huggingface",
    29: EXP / "medgemma_probe" / "runs" / "medgemma_rlvr_seed29_2gpu_prospective1" /
        "ckpt" / "global_step_117" / "actor" / "huggingface",
}
METRICS = ("accuracy", "ece_width15", "brier", "auroc", "aurc")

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


def validate_run(seed: int) -> None:
    run = RUNS[seed]
    completion = json.loads((run / "run_completion.json").read_text())
    if completion.get("status") != "COMPLETE":
        raise RuntimeError(f"MedGemma seed{seed} DualRead is not complete")
    actor = ACTORS[seed]
    if not (actor / "config.json").is_file() or not list(actor.glob("*.safetensors")):
        raise RuntimeError(f"MedGemma seed{seed} actor is incomplete: {actor}")
    prediction = run / "dualread" / "slake_test" / "predictions.jsonl"
    if not prediction.is_file():
        raise RuntimeError(f"MedGemma seed{seed} predictions are absent")


def evaluate(seed: int, split: str) -> Path:
    system = f"medgemma_dualread_seed{seed}"
    run = RUNS[seed]
    config_path = OUT / f"seed{seed}_{split}_config.json"
    output_path = OUT / f"seed{seed}_{split}.json"
    config = {
        "schema": "final_vlm_reliability_config_v1",
        "deployment": {
            "dataset": f"{split} MedGemma DualRead seed{seed}",
            "manifest": str(MANIFESTS[split]),
            "systems": {
                system: {
                    "architecture": "gemma3_medgemma",
                    "checkpoint": str(ACTORS[seed]),
                    "predictions": str(run / "dualread" / split / "predictions.jsonl"),
                    "confidence_field": "dualread",
                }
            },
        },
    }
    atomic_json(config_path, config)
    if not output_path.is_file():
        subprocess.run(
            [sys.executable, str(EVALUATOR), "--config", str(config_path),
             "--output", str(output_path), "--normalized-dir", str(OUT / "normalized"),
             "--n-boot", "10000", "--seed", "20260720"],
            check=True,
        )
    return output_path


def point(path: Path, seed: int, split: str) -> dict[str, float]:
    data = json.loads(path.read_text())
    system = f"medgemma_dualread_seed{seed}"
    values = data["deployment"]["evaluation"]["scopes"]["overall"]["point"][system]
    output = {metric: float(values[metric]) for metric in METRICS}
    rows = [
        json.loads(line) for line in
        (RUNS[seed] / "dualread" / split / "predictions.jsonl").read_text().splitlines()
        if line.strip()
    ]
    output["aurc"] = tie_aware_aurc(
        np.asarray([row["dualread"] for row in rows], float),
        np.asarray([row["z"] for row in rows], int),
    )
    return output


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in (43, 17, 29):
        validate_run(seed)

    per_seed: dict[str, dict[str, dict[str, float]]] = {}
    sources: dict[str, dict[str, dict[str, str]]] = {}
    for seed in (43, 17, 29):
        per_seed[str(seed)] = {}
        sources[str(seed)] = {}
        for split in MANIFESTS:
            result_path = evaluate(seed, split)
            per_seed[str(seed)][split] = point(result_path, seed, split)
            sources[str(seed)][split] = {
                "path": str(result_path.resolve()),
                "sha256": sha256(result_path),
            }

    aggregate: dict[str, dict[str, dict[str, float]]] = {}
    for split in MANIFESTS:
        aggregate[split] = {}
        for metric in METRICS:
            values = [per_seed[str(seed)][split][metric] for seed in (43, 17, 29)]
            aggregate[split][metric] = {
                "mean": statistics.mean(values),
                "sample_std": statistics.stdev(values),
                "values": values,
            }

    result = {
        "schema": "medgemma_two_gpu_three_actor_seed_prospective_v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scientific_role": "prospective_cross_architecture_robustness",
        "world_size": 2,
        "seeds": [43, 17, 29],
        "metrics": list(METRICS),
        "aurc_definition": "expected risk under uniform random ordering within confidence ties",
        "per_seed": per_seed,
        "aggregate": aggregate,
        "sources": sources,
        "freeze": str((EXP / "reports" / "natural_visual_verifier" /
                       "MEDGEMMA_MULTISEED_PROSPECTIVE_FREEZE_20260720.md").resolve()),
    }
    result_path = OUT / "result.json"
    atomic_json(result_path, result)

    def cell(split: str, metric: str) -> str:
        value = aggregate[split][metric]
        return f"{value['mean']:.3f} $\\pm$ {value['sample_std']:.3f}"

    rows = (
        "\\textbf{MedGemma + DualRead} & "
        + " & ".join(cell("slake_test", metric) for metric in METRICS)
        + " \\\\\n"
        "\\textbf{MedGemma + DualRead (VQA-RAD)} & "
        + " & ".join(cell("vqa_rad_600", metric) for metric in METRICS)
        + " \\\\\n"
    )
    (OUT / "rows.tex").write_text(rows)
    atomic_json(OUT / "pipeline_completion.json", {
        "schema": "medgemma_two_gpu_three_seed_completion_v1",
        "status": "COMPLETE",
        "result": str(result_path.resolve()),
        "result_sha256": sha256(result_path),
        "rows": str((OUT / "rows.tex").resolve()),
    })
    print(json.dumps(result["aggregate"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
