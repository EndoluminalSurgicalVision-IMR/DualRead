#!/usr/bin/env python3
"""Finalize the exact-four-GPU Qwen three-seed submission tables.

This script is deliberately fail-closed.  It consumes only the headline
RLVR/DualRead artifacts and matched-seed exact-four-GPU RLCR predictions for
seeds 43, 17, and 29.  It performs no fitting and writes a machine-readable
result plus ready-to-paste LaTeX rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiment"

import sys

sys.path.insert(0, str(EXP))
from scripts.compare_locked_reliability_systems import metrics  # noqa: E402
from scripts.eval_frozen_dual_state_fusion import bootstrap  # noqa: E402


def read_rows(path: Path) -> dict[str, dict]:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = str(row["qa_id"])
        if key in rows:
            raise ValueError(f"duplicate qa_id {key} in {path}")
        rows[key] = row
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mean_std(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std_sample": float(array.std(ddof=1)),
        "values_seed43_17_29": [float(value) for value in array],
    }


def confidence_metrics(rows: dict[str, dict], field: str) -> dict:
    keys = sorted(rows)
    confidence = np.asarray([float(rows[key][field]) for key in keys], dtype=np.float64)
    z = np.asarray([int(rows[key]["z"]) for key in keys], dtype=np.int64)
    return metrics(confidence, z)


def aligned_arrays(treatment: dict[str, dict], control: dict[str, dict]) -> tuple:
    keys = sorted(treatment)
    if set(keys) != set(control):
        raise ValueError("DualRead/RLCR QA key mismatch")
    image_ids = np.asarray([str(treatment[key]["image_id"]) for key in keys], object)
    tc = np.asarray([float(treatment[key]["dual_state"]) for key in keys], float)
    tz = np.asarray([int(treatment[key]["z"]) for key in keys], int)
    cc = np.asarray([float(control[key]["c"]) for key in keys], float)
    cz = np.asarray([int(control[key]["z"]) for key in keys], int)
    return tc, tz, cc, cz, image_ids


def fmt(value: dict) -> str:
    return f"${value['mean']:.3f}_{{\\pm{value['std_sample']:.3f}}}$"


def load_base_logits(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    point = payload["deployment"]["evaluation"]["scopes"]["overall"]["point"]["Base_V"]
    return {
        "accuracy": float(point["accuracy"]),
        "auroc": float(point["auroc"]),
        "aurc": float(point["aurc"]),
        "ece15": float(point["ece_width15"]),
        "brier": float(point["brier"]),
        "confidence_interface": "normalized logits over elicited verbal-confidence tokens",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260719 + 500_000)
    args = parser.parse_args()

    split_files = {
        "slake_test": "slake_test",
        "vqa_rad_600": "vqa_rad_600",
    }
    configurations = {
        43: {
            "pvisual": EXP / "artifacts/natural_visual_verifier/final_v1_1",
            "dual": EXP / "artifacts/natural_visual_verifier/dual_state_v1",
            "rlcr": EXP / "raw_predictions/final_locked",
            "rlcr_pattern": "rlcr_s117_{split}.jsonl",
            "rlcr_completion": EXP / "runs_protocol/v2__rlcr__seed43/run_completion.json",
        },
        17: {
            "pvisual": EXP / "artifacts/natural_visual_verifier/final_seed17_fourgpu_v1",
            "dual": EXP / "artifacts/natural_visual_verifier/dual_state_seed17_fourgpu_v1",
            "rlcr": EXP / "raw_predictions/rlcr_exact4_same_seed/seed17",
            "rlcr_pattern": "rlcr_s117_{split}.jsonl",
            "rlcr_completion": EXP / "raw_predictions/rlcr_exact4_same_seed/seed17/pipeline_completion.json",
        },
        29: {
            "pvisual": EXP / "artifacts/natural_visual_verifier/final_seed29_fourgpu_v1",
            "dual": EXP / "artifacts/natural_visual_verifier/dual_state_seed29_fourgpu_v1",
            "rlcr": EXP / "raw_predictions/rlcr_exact4_same_seed/seed29",
            "rlcr_pattern": "rlcr_s117_{split}.jsonl",
            "rlcr_completion": EXP / "raw_predictions/rlcr_exact4_same_seed/seed29/pipeline_completion.json",
        },
    }
    grounding_path = (
        EXP
        / "artifacts/natural_visual_verifier/qwen_hardneg_ccg_fourgpu_3seed_v1/result.json"
    )
    grounding = json.loads(grounding_path.read_text(encoding="utf-8"))
    if grounding["cross_seed_gate"]["verdict"] != "PASS":
        raise RuntimeError("hard-negative CCG gate is not PASS")

    base_paths = {
        "slake_test": EXP / "medgemma_probe/eval/unified_qwen/result_slake_test.json",
        "vqa_rad_600": EXP / "medgemma_probe/eval/unified_qwen/result_vqa_rad_600.json",
    }
    base = {split: load_base_logits(path) for split, path in base_paths.items()}
    per_seed: dict[str, dict] = {}
    hashes: dict[str, str] = {
        "grounding": sha256(grounding_path),
        **{f"base_{split}": sha256(path) for split, path in base_paths.items()},
    }
    expected_rows = {"slake_test": 1061, "vqa_rad_600": 600}
    systems = ("rlvr_token", "p_visual", "dualread", "rlcr")
    for seed_index, seed in enumerate((43, 17, 29)):
        config = configurations[seed]
        completion = config["rlcr_completion"]
        if not completion.is_file():
            raise FileNotFoundError(f"RLCR exact completion pending: {completion}")
        hashes[f"seed{seed}_rlcr_completion"] = sha256(completion)
        per_seed[str(seed)] = {}
        for split_index, (split, stem) in enumerate(split_files.items()):
            pvisual_path = config["pvisual"] / stem / "predictions.jsonl"
            dual_path = config["dual"] / f"{stem}_predictions.jsonl"
            rlcr_path = config["rlcr"] / config["rlcr_pattern"].format(split=stem)
            for name, path in (("pvisual", pvisual_path), ("dual", dual_path), ("rlcr", rlcr_path)):
                hashes[f"seed{seed}_{split}_{name}"] = sha256(path)
            pvisual = read_rows(pvisual_path)
            dual = read_rows(dual_path)
            rlcr = read_rows(rlcr_path)
            if not (len(pvisual) == len(dual) == len(rlcr) == expected_rows[split]):
                raise ValueError(f"row count mismatch: seed{seed}/{split}")
            if not (set(pvisual) == set(dual) == set(rlcr)):
                raise ValueError(f"QA identity mismatch: seed{seed}/{split}")
            if any(int(pvisual[key]["z"]) != int(dual[key]["z"]) for key in pvisual):
                raise ValueError(f"P-visual/DualRead actor labels differ: seed{seed}/{split}")
            block = {
                "rlvr_token": confidence_metrics(pvisual, "rlvr_verbalized"),
                "p_visual": confidence_metrics(pvisual, "p_visual"),
                "dualread": confidence_metrics(dual, "dual_state"),
                "rlcr": confidence_metrics(rlcr, "c"),
            }
            tc, tz, cc, cz, image_ids = aligned_arrays(dual, rlcr)
            block["dualread_minus_rlcr_image_cluster_bootstrap"] = bootstrap(
                tc,
                tz,
                cc,
                cz,
                image_ids,
                args.n_bootstrap,
                args.seed + seed_index * 100 + split_index * 10,
            )
            per_seed[str(seed)][split] = block

    metric_names = {
        "accuracy": "accuracy",
        "auroc": "auroc",
        "aurc": "aurc_tie_aware",
        "ece15": "ece15_equal_width",
        "brier": "brier",
    }
    aggregate: dict[str, dict] = {}
    for split in split_files:
        aggregate[split] = {}
        for system in systems:
            aggregate[split][system] = {
                public_name: mean_std(
                    [
                        float(per_seed[str(seed)][split][system][artifact_name])
                        for seed in (43, 17, 29)
                    ]
                )
                for public_name, artifact_name in metric_names.items()
            }

    result = {
        "schema": "qwen_fourgpu_three_seed_submission_tables_v1",
        "analysis_class": "FINAL_EXACT_PARALLELISM_NO_FIT_AGGREGATION",
        "seeds": [43, 17, 29],
        "seed_order_in_values": [43, 17, 29],
        "n_bootstrap": args.n_bootstrap,
        "bootstrap_seed": args.seed,
        "per_seed": per_seed,
        "aggregate": aggregate,
        "base_logits": base,
        "grounding": grounding["aggregate"],
        "grounding_gate": grounding["cross_seed_gate"],
        "input_hashes": hashes,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "result.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    bid, bod = base["slake_test"], base["vqa_rad_600"]
    perf_lines = [
        f" & Base & {bid['accuracy']:.3f} & {bid['auroc']:.3f} & {bid['aurc']:.3f} "
        f"& {bod['accuracy']:.3f} & {bod['auroc']:.3f} & {bod['aurc']:.3f} \\\\"
    ]
    calib_lines = [
        f" & Base & {bid['ece15']:.3f} & {bid['brier']:.3f} "
        f"& {bod['ece15']:.3f} & {bod['brier']:.3f} \\\\"
    ]
    labels = {
        "rlvr_token": "RLVR",
        "p_visual": "P-visual",
        "dualread": "\\textbf{DualRead}",
        "rlcr": "RLCR",
    }
    for system in systems:
        sid, sod = aggregate["slake_test"][system], aggregate["vqa_rad_600"][system]
        perf_lines.append(
            f" & {labels[system]} & {fmt(sid['accuracy'])} & {fmt(sid['auroc'])} & {fmt(sid['aurc'])} "
            f"& {fmt(sod['accuracy'])} & {fmt(sod['auroc'])} & {fmt(sod['aurc'])} \\\\" 
        )
        calib_lines.append(
            f" & {labels[system]} & {fmt(sid['ece15'])} & {fmt(sid['brier'])} "
            f"& {fmt(sod['ece15'])} & {fmt(sod['brier'])} \\\\" 
        )
    (args.output / "qwen_performance_rows.tex").write_text("\n".join(perf_lines) + "\n")
    (args.output / "qwen_calibration_rows.tex").write_text("\n".join(calib_lines) + "\n")

    lines = [
        "# Qwen exact-4GPU three-seed submission table",
        "",
        "Seeds are ordered 43 / 17 / 29; uncertainty is sample standard deviation across seeds.",
        "",
    ]
    for split in split_files:
        lines += [
            f"## {split}",
            "",
            "| system | Acc | AUROC | AURC | ECE-15 | Brier |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        value = base[split]
        lines.append(
            f"| base_logits | {value['accuracy']:.4f} | {value['auroc']:.4f} "
            f"| {value['aurc']:.4f} | {value['ece15']:.4f} | {value['brier']:.4f} |"
        )
        for system in systems:
            value = aggregate[split][system]
            lines.append(
                f"| {system} | {value['accuracy']['mean']:.4f}±{value['accuracy']['std_sample']:.4f} "
                f"| {value['auroc']['mean']:.4f}±{value['auroc']['std_sample']:.4f} "
                f"| {value['aurc']['mean']:.4f}±{value['aurc']['std_sample']:.4f} "
                f"| {value['ece15']['mean']:.4f}±{value['ece15']['std_sample']:.4f} "
                f"| {value['brier']['mean']:.4f}±{value['brier']['std_sample']:.4f} |"
            )
        lines.append("")
    lines += [
        "## Grounding",
        "",
        f"Hard-negative CCG gate: **{grounding['cross_seed_gate']['verdict']}**.",
        f"DualRead CCG {grounding['aggregate']['dualread_ccg']['mean']:.4f}±{grounding['aggregate']['dualread_ccg']['std_sample']:.4f}; "
        f"token {grounding['aggregate']['token_ccg']['mean']:.4f}±{grounding['aggregate']['token_ccg']['std_sample']:.4f}; "
        f"paired delta {grounding['aggregate']['paired_delta']['mean']:+.4f}±{grounding['aggregate']['paired_delta']['std_sample']:.4f}.",
        "",
    ]
    (args.output / "RESULT.md").write_text("\n".join(lines), encoding="utf-8")
    completion = {
        "schema": "qwen_fourgpu_submission_table_completion_v1",
        "status": "COMPLETE",
        "result": str(result_path.resolve()),
        "result_sha256": sha256(result_path),
        "grounding_gate": grounding["cross_seed_gate"]["verdict"],
    }
    (args.output / "pipeline_completion.json").write_text(
        json.dumps(completion, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(completion, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
