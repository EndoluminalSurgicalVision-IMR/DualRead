#!/usr/bin/env python3
"""Rescore natural and strict-same-answer CCG for every paper baseline.

This is an offline analysis over frozen predictions/features.  RLVR token,
prompted readers, prior hidden-state readers, and DualRead share the RLVR
actor-defined denominator.  RLCR, DCPO, and VL-Calibration are evaluated on
their own actor-defined decisive and strict-same-answer denominators.

The deployed DualRead scores in this analysis use the current two-branch
P-State + visual-residual implementation; decoder statistics are excluded.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path

import numpy as np


EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from scripts.finalize_qwen_hardneg_ccg import score_pik  # noqa: E402
from src.data.correct_v2 import canonicalize  # noqa: E402


SEEDS = (43, 17, 29)
BACKBONES = ("qwen", "medgemma")
N_BOOT = 10_000

DISPLAY = (
    ("verbalized_token", "Verbalized token", "RLVR"),
    ("rlcr", "Verbalized token", "RLCR"),
    ("dcpo", "Verbalized token", "DCPO"),
    ("vl_calibration", "Verbalized token", "VL-Calibration"),
    ("p_true", "Prompted self-check", "P(True)"),
    ("self_probing", "Prompted self-check", "Self-probing"),
    ("prompt_ensemble", "Prompted self-check", "Prompt ensemble"),
    ("saplma", "Hidden state", "SAPLMA"),
    ("bicr", "Hidden state", "BICR"),
    ("dualread", "Hidden state", "DualRead"),
)


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def row_map(path: Path) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for row in read_rows(path):
        key = str(row["qa_id"])
        if key in result:
            raise ValueError(f"duplicate qa_id {key}: {path}")
        result[key] = row
    return result


def paired(real_path: Path, hard_path: Path) -> tuple[list[str], dict[str, dict], dict[str, dict]]:
    real, hard = row_map(real_path), row_map(hard_path)
    if not set(hard).issubset(real):
        raise ValueError(f"hard-negative ids absent from real predictions: {hard_path}")
    keys = sorted(hard)
    if not keys:
        raise ValueError(f"empty hard-negative file: {hard_path}")
    for key in keys:
        left, right = real[key], hard[key]
        if left.get("question") != right.get("question"):
            raise ValueError(f"question mismatch for {key}")
        if str(left.get("image_id")) == str(right.get("image_id")):
            raise ValueError(f"counterfactual image unchanged for {key}")
    return keys, real, hard


def answer(row: dict) -> str:
    return str(row.get("parsed_answer", row.get("pred", "")))


def compare(real: np.ndarray, hard: np.ndarray) -> np.ndarray:
    return (real > hard).astype(np.float64) + 0.5 * (real == hard).astype(np.float64)


def cluster_mean(
    values: np.ndarray,
    clusters: np.ndarray,
    *,
    seed: int,
    n_boot: int,
) -> dict:
    values = np.asarray(values, np.float64)
    clusters = np.asarray(clusters, object)
    if len(values) == 0:
        raise ValueError("empty CCG subset")
    unique, inverse = np.unique(clusters.astype(str), return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(unique))
    counts = np.bincount(inverse, minlength=len(unique))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(unique), size=(n_boot, len(unique)))
    draws = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return {
        "point": float(values.mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "rows": int(len(values)),
        "source_image_clusters": int(len(unique)),
        "bootstrap_unit": "source_image_id",
        "bootstrap_replicates": int(n_boot),
    }


def mean_std(values: list[float]) -> dict:
    return {
        "mean": float(statistics.mean(values)),
        "std_sample": float(statistics.stdev(values)),
        "values": [float(value) for value in values],
    }


def logodds_mean(left: float, right: float) -> float:
    epsilon = 1e-6
    left = min(max(float(left), epsilon), 1.0 - epsilon)
    right = min(max(float(right), epsilon), 1.0 - epsilon)
    logit = 0.5 * (
        math.log(left / (1.0 - left)) + math.log(right / (1.0 - right))
    )
    return float(1.0 / (1.0 + math.exp(-logit)))


def scalar_map(path: Path, field: str) -> dict[str, float]:
    return {key: float(row[field]) for key, row in row_map(path).items()}


def assert_complete(name: str, keys: list[str], values: dict[str, float]) -> None:
    missing = set(keys) - set(values)
    if missing:
        raise ValueError(f"{name}: {len(missing)} scores missing; example={sorted(missing)[:3]}")


def qwen_bicr(seed: int) -> tuple[dict[str, float], dict[str, float]]:
    if seed == 43:
        real_features = EXP / "artifacts/natural_visual_verifier/bicr_features_v1/slake_test"
        hard_features = (
            EXP
            / "medgemma_probe/grounding_pilot/qwen_seed43"
            / "hardneg_prompt_features_seed43/slake_test"
        )
        checkpoint = (
            EXP / "artifacts/natural_visual_verifier/bicr_baseline_v1/bicr/best_model.pt"
        )
    else:
        real_features = (
            EXP / f"artifacts/natural_visual_verifier/bicr_features_seed{seed}_v1/slake_test"
        )
        hard_features = (
            EXP
            / "medgemma_probe/grounding_pilot/qwen_seed43"
            / f"hardneg_prompt_features_seed{seed}/slake_test"
        )
        checkpoint = (
            EXP
            / f"artifacts/natural_visual_verifier/bicr_baseline_seed{seed}_v1"
            / "bicr/best_model.pt"
        )
    real = score_pik(real_features, checkpoint)
    hard = score_pik(hard_features, checkpoint)
    return (
        {key: float(value["pik_temperature_scaled"]) for key, value in real.items()},
        {key: float(value["pik_temperature_scaled"]) for key, value in hard.items()},
    )


def medgemma_bicr(seed: int) -> tuple[dict[str, float], dict[str, float]]:
    root = EXP / "medgemma_probe/bicr_3seed_v1" / f"seed{seed}"
    checkpoint = root / "bicr/best_model.pt"
    real = score_pik(root / "features/slake_test", checkpoint)
    hard = score_pik(root / "features_hardneg_bicr/slake_test", checkpoint)
    return (
        {key: float(value["pik_temperature_scaled"]) for key, value in real.items()},
        {key: float(value["pik_temperature_scaled"]) for key, value in hard.items()},
    )


def rlvr_paths(backbone: str, seed: int) -> tuple[Path, Path]:
    if backbone == "qwen":
        root = EXP / "artifacts/natural_visual_verifier/qwen_hardneg_ccg_exact4gpu_3seed_v1"
        return root / f"seed{seed}_real.jsonl", root / f"seed{seed}_hardneg.jsonl"
    root = (
        EXP
        / "medgemma_probe/grounding_hardneg/medgemma_exact2gpu_3seed_v1"
        / f"seed{seed}"
    )
    return root / "real_predictions.jsonl", root / "hardneg_predictions.jsonl"


def prompted_paths(backbone: str, seed: int, condition: str) -> Path:
    return (
        EXP
        / "artifacts/natural_visual_verifier/prompted_ccg_v1"
        / backbone
        / f"seed{seed}/{condition}/predictions.jsonl"
    )


def ptrue_path(backbone: str, seed: int, condition: str) -> Path:
    if backbone == "qwen":
        return (
            EXP
            / f"artifacts/natural_visual_verifier/ptrue_seed{seed}_v1"
            / f"ccg_{condition}_predictions.jsonl"
        )
    return (
        EXP
        / f"medgemma_probe/ptrue_medgemma_seed{seed}_v1"
        / f"ccg_{condition}_predictions.jsonl"
    )


def saplma_path(backbone: str, seed: int, condition: str) -> Path:
    return (
        EXP
        / "artifacts/natural_visual_verifier/saplma_states_v1/ccg_predictions"
        / f"{backbone}_seed{seed}_{condition}.jsonl"
    )


def current_dualread_maps(
    backbone: str, seed: int, keys: list[str], actor_real: dict[str, dict], actor_hard: dict[str, dict]
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    if backbone == "qwen":
        root = (
            EXP
            / "artifacts/natural_visual_verifier/two_branch_no_decoder_stats_v1/qwen"
            / f"seed{seed}"
        )
        real_state = row_map(root / "final/slake_test/predictions.jsonl")
        real_dual = row_map(root / "dual/slake_test_predictions.jsonl")
        hard_state = row_map(
            EXP
            / "artifacts/natural_visual_verifier/ccg_current_two_branch_v1/qwen"
            / f"seed{seed}/hardneg/predictions.jsonl"
        )
        real = {
            key: {
                "p_state": float(real_state[key]["p_natural"]),
                "p_visual": float(real_state[key]["p_visual"]),
                "pik": float(real_dual[key]["pik"]),
            }
            for key in keys
        }
        hard = {
            key: {
                "p_state": float(hard_state[key]["p_natural"]),
                "p_visual": float(hard_state[key]["p_visual"]),
                # PIK is unchanged by removing the decoder-statistics residual.
                "pik": float(actor_hard[key]["pik"]),
            }
            for key in keys
        }
    else:
        root = (
            EXP
            / "artifacts/natural_visual_verifier/two_branch_no_decoder_stats_v1/medgemma"
            / f"seed{seed}"
        )
        real_rows = row_map(root / "slake_test/predictions.jsonl")
        hard_rows = row_map(
            EXP
            / "artifacts/natural_visual_verifier/ccg_current_two_branch_v1/medgemma"
            / f"seed{seed}/hardneg_predictions.jsonl"
        )
        real = {
            key: {
                "p_state": float(real_rows[key]["p_natural"]),
                "p_visual": float(real_rows[key]["p_visual"]),
                "pik": float(real_rows[key]["pik"]),
            }
            for key in keys
        }
        hard = {
            key: {
                "p_state": float(hard_rows[key]["p_natural"]),
                "p_visual": float(hard_rows[key]["p_visual"]),
                "pik": float(hard_rows[key]["pik"]),
            }
            for key in keys
        }
    for condition in (real, hard):
        for values in condition.values():
            values["dualread"] = logodds_mean(values["pik"], values["p_visual"])
    return real, hard


def summarize_scores(
    keys: list[str],
    real_rows: dict[str, dict],
    hard_rows: dict[str, dict],
    real_scores: dict[str, dict[str, float]],
    hard_scores: dict[str, dict[str, float]],
    *,
    seed: int,
    n_boot: int,
) -> dict:
    for system, values in real_scores.items():
        assert_complete(f"{system}/real", keys, values)
        assert_complete(f"{system}/hardneg", keys, hard_scores[system])
    rz = np.asarray([int(real_rows[key]["z"]) for key in keys])
    hz = np.asarray([int(hard_rows[key]["z"]) for key in keys])
    source = np.asarray([str(real_rows[key]["image_id"]) for key in keys], object)
    rcanon = np.asarray(
        [
            canonicalize(answer(real_rows[key]), real_rows[key].get("answer_type"))
            for key in keys
        ],
        object,
    )
    hcanon = np.asarray(
        [
            canonicalize(answer(hard_rows[key]), hard_rows[key].get("answer_type"))
            for key in keys
        ],
        object,
    )
    decisive = (rz == 1) & (hz == 0)
    strict = decisive & (rcanon != "") & (rcanon == hcanon)
    masks = {
        "natural_decisive": decisive,
        "same_canonical_answer_decisive": strict,
    }
    block: dict = {
        "counterfactual_rows": len(keys),
        "decisive_rows": int(decisive.sum()),
        "same_canonical_answer_rows": int(strict.sum()),
        "subsets": {},
    }
    for subset_index, (subset, mask) in enumerate(masks.items()):
        subset_block = {
            "rows": int(mask.sum()),
            "source_images": int(len(set(source[mask].tolist()))),
            "systems": {},
            "paired_deltas": {},
        }
        ccg_items: dict[str, np.ndarray] = {}
        for system_index, system in enumerate(real_scores):
            rc = np.asarray([real_scores[system][key] for key in keys], float)[mask]
            hc = np.asarray([hard_scores[system][key] for key in keys], float)[mask]
            items = compare(rc, hc)
            ccg_items[system] = items
            subset_block["systems"][system] = {
                "ccg": cluster_mean(
                    items,
                    source[mask],
                    seed=seed + subset_index * 1000 + system_index,
                    n_boot=n_boot,
                ),
                "mean_confidence_drop": cluster_mean(
                    rc - hc,
                    source[mask],
                    seed=seed + subset_index * 1000 + 100 + system_index,
                    n_boot=n_boot,
                ),
                "tie_rate": float(np.mean(rc == hc)),
            }
        contrasts = (
            ("p_visual_minus_p_state", "p_visual", "p_state"),
            ("dualread_minus_token", "dualread", "verbalized_token"),
            ("dualread_minus_bicr", "dualread", "bicr"),
        )
        for contrast_index, (name, left, right) in enumerate(contrasts):
            if left not in ccg_items or right not in ccg_items:
                continue
            subset_block["paired_deltas"][name] = cluster_mean(
                ccg_items[left] - ccg_items[right],
                source[mask],
                seed=seed + subset_index * 1000 + 300 + contrast_index,
                n_boot=n_boot,
            )
        block["subsets"][subset] = subset_block
    return block


def rlvr_seed(backbone: str, actor_seed: int, *, n_boot: int) -> dict:
    real_path, hard_path = rlvr_paths(backbone, actor_seed)
    keys, real_rows, hard_rows = paired(real_path, hard_path)
    current_real, current_hard = current_dualread_maps(
        backbone, actor_seed, keys, real_rows, hard_rows
    )
    ptrue_real = scalar_map(ptrue_path(backbone, actor_seed, "real"), "p_true")
    ptrue_hard = scalar_map(ptrue_path(backbone, actor_seed, "hardneg"), "p_true")
    prompted_real = row_map(prompted_paths(backbone, actor_seed, "real"))
    prompted_hard = row_map(prompted_paths(backbone, actor_seed, "hardneg"))
    saplma_real = scalar_map(saplma_path(backbone, actor_seed, "real"), "saplma")
    saplma_hard = scalar_map(saplma_path(backbone, actor_seed, "hardneg"), "saplma")
    bicr_real, bicr_hard = (
        qwen_bicr(actor_seed) if backbone == "qwen" else medgemma_bicr(actor_seed)
    )
    real_scores = {
        "verbalized_token": {
            key: float(real_rows[key]["verbalized_confidence"]) for key in keys
        },
        "p_true": ptrue_real,
        "self_probing": {
            key: float(prompted_real[key]["self_probing"]) for key in keys
        },
        "prompt_ensemble": {
            key: float(prompted_real[key]["prompt_ensemble"]) for key in keys
        },
        "saplma": saplma_real,
        "bicr": bicr_real,
        **{
            name: {key: current_real[key][name] for key in keys}
            for name in ("pik", "p_state", "p_visual", "dualread")
        },
    }
    hard_scores = {
        "verbalized_token": {
            key: float(hard_rows[key]["verbalized_confidence"]) for key in keys
        },
        "p_true": ptrue_hard,
        "self_probing": {
            key: float(prompted_hard[key]["self_probing"]) for key in keys
        },
        "prompt_ensemble": {
            key: float(prompted_hard[key]["prompt_ensemble"]) for key in keys
        },
        "saplma": saplma_hard,
        "bicr": bicr_hard,
        **{
            name: {key: current_hard[key][name] for key in keys}
            for name in ("pik", "p_state", "p_visual", "dualread")
        },
    }
    return summarize_scores(
        keys,
        real_rows,
        hard_rows,
        real_scores,
        hard_scores,
        seed=20260726 + (0 if backbone == "qwen" else 100_000) + actor_seed * 100,
        n_boot=n_boot,
    )


def trained_paths(backbone: str, method: str, seed: int, condition: str) -> Path:
    if backbone == "qwen":
        suffix = {"rlcr": "rlcr", "dcpo": "dcpo", "vl_calibration": "vl"}[method]
        return (
            EXP
            / f"artifacts/natural_visual_verifier/qwen_{suffix}_ccg_v1"
            / f"seed{seed}/{condition}/predictions.jsonl"
        )
    return (
        EXP
        / "medgemma_probe/trackb_eval/ccg"
        / method
        / f"seed{seed}/{condition}/predictions.jsonl"
    )


def trained_seed(backbone: str, method: str, actor_seed: int, *, n_boot: int) -> dict:
    keys, real_rows, hard_rows = paired(
        trained_paths(backbone, method, actor_seed, "real"),
        trained_paths(backbone, method, actor_seed, "hardneg"),
    )
    return summarize_scores(
        keys,
        real_rows,
        hard_rows,
        {method: {key: float(real_rows[key]["c"]) for key in keys}},
        {method: {key: float(hard_rows[key]["c"]) for key in keys}},
        seed=20260726 + 200_000 + actor_seed * 100,
        n_boot=n_boot,
    )


def aggregate_seed_blocks(per_seed: dict[str, dict], systems: tuple[str, ...]) -> dict:
    aggregate: dict = {}
    for subset in ("natural_decisive", "same_canonical_answer_decisive"):
        aggregate[subset] = {"systems": {}, "paired_deltas": {}}
        for system in systems:
            values = [
                per_seed[str(seed)]["subsets"][subset]["systems"][system]["ccg"]["point"]
                for seed in SEEDS
            ]
            aggregate[subset]["systems"][system] = mean_std(values)
        delta_names = set.intersection(
            *[
                set(per_seed[str(seed)]["subsets"][subset]["paired_deltas"])
                for seed in SEEDS
            ]
        )
        for name in sorted(delta_names):
            values = [
                per_seed[str(seed)]["subsets"][subset]["paired_deltas"][name]["point"]
                for seed in SEEDS
            ]
            aggregate[subset]["paired_deltas"][name] = mean_std(values)
    return aggregate


def fmt(block: dict) -> str:
    return f"{block['mean']:.3f}±{block['std_sample']:.3f}"


def latex_fmt(block: dict, bold: bool = False) -> str:
    mean = f"{block['mean']:.3f}"
    spread = f"\\pm.{int(round(block['std_sample'] * 1000)):03d}"
    return f"$\\mathbf{{{mean}}}_{{{spread}}}$" if bold else f"${mean}_{{{spread}}}$"


def write_reports(payload: dict, output: Path) -> None:
    lines = [
        "# CCG causal controls: all baselines",
        "",
        "Current reader protocol: P-State plus answer-conditioned visual residual; "
        "decoder statistics excluded. Natural and strict columns use the same frozen "
        "scores. Trained confidence baselines use their own actor-defined denominators.",
        "",
        "| Backbone | Interface | System | Natural CCG | Strict same-answer CCG | Strict rows (43/17/29) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for backbone in BACKBONES:
        for system, interface, label in DISPLAY:
            group = "rlvr" if system not in ("rlcr", "dcpo", "vl_calibration") else system
            agg = payload["backbones"][backbone][group]["aggregate"]
            natural = agg["natural_decisive"]["systems"][system]
            strict = agg["same_canonical_answer_decisive"]["systems"][system]
            counts = "/".join(
                str(
                    payload["backbones"][backbone][group]["per_seed"][str(seed)][
                        "same_canonical_answer_rows"
                    ]
                )
                for seed in SEEDS
            )
            lines.append(
                f"| {backbone} | {interface} | {label} | {fmt(natural)} | "
                f"{fmt(strict)} | {counts} |"
            )
    lines += ["", "## Paired P-Visual minus P-State CCG", ""]
    for backbone in BACKBONES:
        for subset, label in (
            ("natural_decisive", "Natural"),
            ("same_canonical_answer_decisive", "Strict same-answer"),
        ):
            aggregate = payload["backbones"][backbone]["rlvr"]["aggregate"][subset][
                "paired_deltas"
            ]["p_visual_minus_p_state"]
            seed_cis = ", ".join(
                f"{seed}: "
                f"[{payload['backbones'][backbone]['rlvr']['per_seed'][str(seed)]['subsets'][subset]['paired_deltas']['p_visual_minus_p_state']['ci_low']:.3f}, "
                f"{payload['backbones'][backbone]['rlvr']['per_seed'][str(seed)]['subsets'][subset]['paired_deltas']['p_visual_minus_p_state']['ci_high']:.3f}]"
                for seed in SEEDS
            )
            lines.append(f"- {backbone}, {label}: {fmt(aggregate)}; per-seed 95% CIs: {seed_cis}.")
    (output / "RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    latex = [
        r"\begin{table}[t]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{@{}cllcc@{}}",
        r"\toprule",
        r"& \shortstack{Confidence\\proxy} & System & Natural & Strict\\",
        r"\midrule",
    ]
    for backbone_index, backbone in enumerate(BACKBONES):
        for row_index, (system, interface, label) in enumerate(DISPLAY):
            if row_index > 0 and interface != DISPLAY[row_index - 1][1]:
                latex.append(r"\addlinespace[2pt]")
            group = "rlvr" if system not in ("rlcr", "dcpo", "vl_calibration") else system
            agg = payload["backbones"][backbone][group]["aggregate"]
            natural = agg["natural_decisive"]["systems"][system]
            strict = agg["same_canonical_answer_decisive"]["systems"][system]
            actor = (
                rf"\multirow{{{len(DISPLAY)}}}{{*}}{{\rotatebox[origin=c]{{90}}{{"
                + ("Qwen3VL-2B" if backbone == "qwen" else "MedGemma1.5-4B")
                + "}}"
                if row_index == 0
                else ""
            )
            interface_tex = {
                "Verbalized token": r"\shortstack{Verbalized\\token}",
                "Prompted self-check": r"\shortstack{Prompted\\self-check}",
                "Hidden state": "Hidden state",
            }[interface]
            proxy = (
                rf"\multirow{{{sum(item[1] == interface for item in DISPLAY)}}}{{*}}{{{interface_tex}}}"
                if row_index == 0 or interface != DISPLAY[row_index - 1][1]
                else ""
            )
            latex.append(
                f"{actor} & {proxy} & {label} & "
                f"{latex_fmt(natural, system == 'dualread')} & "
                f"{latex_fmt(strict, (backbone == 'qwen' and system == 'dualread') or (backbone == 'medgemma' and system == 'bicr'))}\\\\"
            )
        if backbone_index == 0:
            latex.append(r"\midrule")
    latex += [
        r"\bottomrule",
        r"\end{tabular}",
        (
            r"\caption{Natural and strict-same-answer counterfactual confidence "
            r"grounding. Strict pairs require the same non-empty canonical actor answer "
            r"on the real and hard-negative image. RLVR-side readers share the frozen "
            r"RLVR actor and denominator; RLCR, DCPO, and VL-Calibration use their own "
            r"actor-defined denominators. Entries are CCG-AUC mean and sample standard "
            r"deviation over three actor seeds; $0.5$ is chance.}"
        ),
        r"\label{tab:grounding}",
        r"\end{table}",
    ]
    (output / "table.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            EXP
            / "artifacts/natural_visual_verifier"
            / "ccg_causal_controls_all_baselines_v1"
        ),
    )
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOT)
    args = parser.parse_args()

    payload = {
        "schema": "ccg_causal_controls_all_baselines_v1",
        "analysis_class": "FROZEN_OFFLINE_RESCORING",
        "seeds": list(SEEDS),
        "reader_protocol": {
            "p_state": "calibrated answer-closing-state head",
            "p_visual": "p_state logit plus answer-conditioned visual residual",
            "decoder_statistics_included": False,
            "dualread_fusion": "fixed symmetric log-odds mean of PIK and P-Visual",
        },
        "estimands": {
            "natural_decisive": "z_real=1 and z_hardneg=0 under natural generation",
            "strict_same_answer": (
                "natural decisive and non-empty correct_v2 canonical generated answers equal"
            ),
            "ccg": "P(c_real>c_hardneg)+0.5*P(tie)",
            "bootstrap": (
                f"{args.n_bootstrap} paired source-image-cluster bootstrap replicates per seed"
            ),
            "trained_baseline_boundary": (
                "RLCR, DCPO, and VL-Calibration use their own frozen actors and "
                "actor-specific decisive/strict denominators"
            ),
        },
        "backbones": {},
    }
    rlvr_systems = (
        "verbalized_token",
        "p_true",
        "self_probing",
        "prompt_ensemble",
        "saplma",
        "bicr",
        "pik",
        "p_state",
        "p_visual",
        "dualread",
    )
    for backbone in BACKBONES:
        backbone_block: dict = {}
        rlvr_per_seed = {}
        for seed in SEEDS:
            print(f"[{backbone}] RLVR-side readers seed {seed}", flush=True)
            rlvr_per_seed[str(seed)] = rlvr_seed(
                backbone, seed, n_boot=args.n_bootstrap
            )
        backbone_block["rlvr"] = {
            "denominator_actor": "RLVR",
            "per_seed": rlvr_per_seed,
            "aggregate": aggregate_seed_blocks(rlvr_per_seed, rlvr_systems),
        }
        for method in ("rlcr", "dcpo", "vl_calibration"):
            per_seed = {}
            for seed in SEEDS:
                print(f"[{backbone}] {method} actor seed {seed}", flush=True)
                per_seed[str(seed)] = trained_seed(
                    backbone, method, seed, n_boot=args.n_bootstrap
                )
            backbone_block[method] = {
                "denominator_actor": method,
                "per_seed": per_seed,
                "aggregate": aggregate_seed_blocks(per_seed, (method,)),
            }
        payload["backbones"][backbone] = backbone_block

    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "result.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, target)
    write_reports(payload, args.output)
    print(json.dumps({"result": str(target), "report": str(args.output / 'RESULT.md')}, indent=2))


if __name__ == "__main__":
    main()
