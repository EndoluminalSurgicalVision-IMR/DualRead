#!/usr/bin/env python3
"""Build the paper-style 10-method Natural/Strict CCG tables for OOD data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiment"
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(ROOT))

from dualread.reader import is_calibration_image  # noqa: E402
from scripts import analyze_ood_ccg as core  # noqa: E402
from scripts.fit_saplma_probe import (  # noqa: E402
    FIT_SEED,
    LAYERS,
    load as load_saplma_states,
)
from src.evaluation import metrics as reliability_metrics  # noqa: E402

SEEDS = (43, 17, 29)
METHODS = (
    "rlvr",
    "rlcr",
    "dcpo",
    "vl_calibration",
    "p_true",
    "self_probing",
    "prompt_ensemble",
    "saplma",
    "bicr",
    "dualread",
)
METHOD_NAMES = {
    "rlvr": "RLVR",
    "rlcr": "RLCR",
    "dcpo": "DCPO",
    "vl_calibration": "VL-Calibration",
    "p_true": "P(True)",
    "self_probing": "Self-probing",
    "prompt_ensemble": "Prompt ensemble",
    "saplma": "SAPLMA",
    "bicr": "BICR",
    "dualread": "DualRead",
}
METHOD_GROUPS = (
    ("Verbalized\\\\token", ("rlvr", "rlcr", "dcpo", "vl_calibration")),
    ("Prompted\\\\self-check", ("p_true", "self_probing", "prompt_ensemble")),
    ("Hidden state", ("saplma", "bicr", "dualread")),
)
BACKBONE_NAMES = {
    "qwen": "Qwen3VL-2B",
    "medgemma": "MedGemma1.5-4B",
}
DATASET_NAMES = {
    "pathvqa": "PathVQA",
    "vqamed2019": "VQA-Med 2019",
    "vqa_rad": "VQA-RAD",
}
PTRUE_TAG = os.environ.get("CCG_PTRUE_TAG", "ood_ccg_paired_v1")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def overlay_scores(
    shared: dict[str, dict],
    rows: list[dict],
    *,
    score_field: str,
    valid_field: str | None,
    source: Path,
) -> dict[str, dict]:
    indexed = {str(row["qa_id"]): row for row in rows}
    if set(indexed) != set(shared):
        missing = sorted(set(shared) - set(indexed))
        extra = sorted(set(indexed) - set(shared))
        raise ValueError(
            f"auxiliary/shared QA mismatch for {source}: "
            f"missing={missing[:3]} extra={extra[:3]}"
        )
    source_hash = sha256_file(source)
    result = {}
    for qa_id, base in shared.items():
        row = indexed[qa_id]
        valid = True if valid_field is None else bool(row.get(valid_field, False))
        value = float(row[score_field]) if valid else 0.5
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            value = 0.5
        result[qa_id] = {
            **base,
            "confidence": value,
            "source": str(source.resolve()),
            "source_sha256": source_hash,
        }
    return result


def ptrue_path(backbone: str, seed: int) -> Path:
    if backbone == "qwen":
        return (
            EXP
            / "artifacts"
            / "natural_visual_verifier"
            / f"ptrue_seed{seed}_v1"
            / f"{PTRUE_TAG}_predictions.jsonl"
        )
    return (
        EXP
        / "medgemma_probe"
        / f"ptrue_medgemma_seed{seed}_v1"
        / f"{PTRUE_TAG}_predictions.jsonl"
    )


def fit_saplma_scores(
    backbone: str,
    seed: int,
    *,
    split: str,
    device: str,
) -> tuple[list[dict], np.ndarray, dict]:
    import torch
    from scipy.optimize import minimize_scalar
    from torch import nn

    train_h, train_z, train_rows = load_saplma_states(backbone, seed, "train")
    flags = np.asarray(
        [is_calibration_image(str(row["image_id"])) for row in train_rows]
    )
    fit_index = np.flatnonzero(~flags)
    calibration_index = np.flatnonzero(flags)

    torch.manual_seed(FIT_SEED)
    np.random.seed(FIT_SEED)
    mean = train_h[fit_index].mean(0)
    scale = train_h[fit_index].std(0)
    scale[scale < 1e-6] = 1.0

    def standardize(array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(
            (array - mean) / scale,
            dtype=torch.float32,
            device=device,
        )

    dimensions = [train_h.shape[1], *LAYERS]
    blocks: list[nn.Module] = []
    for left, right in zip(dimensions[:-1], dimensions[1:]):
        blocks.extend([nn.Linear(left, right), nn.ReLU()])
    blocks.append(nn.Linear(dimensions[-1], 1))
    model = nn.Sequential(*blocks).to(device)

    x_fit = standardize(train_h[fit_index])
    x_calibration = standardize(train_h[calibration_index])
    y_fit = torch.as_tensor(
        train_z[fit_index], dtype=torch.float32, device=device
    )
    z_calibration = train_z[calibration_index]
    positives = float((y_fit == 1).sum())
    negatives = float((y_fit == 0).sum())
    positive_weight = torch.as_tensor(
        [negatives / max(positives, 1.0)], device=device
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=1e-4, weight_decay=2e-6
    )

    best = -math.inf
    best_epoch = -1
    best_state = None
    patience = 0
    for epoch in range(200):
        model.train()
        order = torch.randperm(len(fit_index), device=device)
        for start in range(0, len(fit_index), 32):
            index = order[start : start + 32]
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(x_fit[index]).squeeze(-1),
                y_fit[index],
                pos_weight=positive_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            probability = (
                torch.sigmoid(model(x_calibration).squeeze(-1))
                .float()
                .cpu()
                .numpy()
            )
        score = 0.6 * reliability_metrics.auroc(
            probability, z_calibration
        ) + 0.4 * (
            1.0
            - float(
                reliability_metrics.ece_10(
                    probability, z_calibration
                )
            )
        )
        if score > best:
            best = score
            best_epoch = epoch + 1
            patience = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            patience += 1
            if patience >= 20:
                break
    if best_state is None:
        raise RuntimeError("SAPLMA fitting did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.eval()

    with torch.inference_mode():
        calibration_logits = (
            model(x_calibration)
            .squeeze(-1)
            .float()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
    calibration_target = z_calibration.astype(np.float64)

    def objective(log_temperature: float) -> float:
        scaled = calibration_logits / float(np.exp(log_temperature))
        return float(
            np.mean(
                np.maximum(scaled, 0.0)
                - scaled * calibration_target
                + np.log1p(np.exp(-np.abs(scaled)))
            )
        )

    temperature = float(
        np.exp(
            minimize_scalar(
                objective, bounds=(-4, 4), method="bounded"
            ).x
        )
    )
    evaluation_h, _, evaluation_rows = load_saplma_states(
        backbone, seed, split
    )
    with torch.inference_mode():
        logits = (
            model(standardize(evaluation_h))
            .squeeze(-1)
            .float()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
    confidence = 1.0 / (
        1.0 + np.exp(-np.clip(logits / temperature, -40, 40))
    )
    audit = {
        "best_epoch": best_epoch,
        "temperature": temperature,
        "fit_source": "SLAKE-train image-disjoint fitting partition",
        "calibration_source": "SLAKE-train image-disjoint calibration partition",
        "ood_refit": False,
    }
    return evaluation_rows, confidence, audit


def saplma_predictions(
    backbone: str,
    seed: int,
    shared: dict[str, dict],
    *,
    split: str,
    device: str,
    cache_root: Path,
) -> tuple[dict[str, dict], dict]:
    cache = cache_root / backbone / f"seed{seed}" / "saplma_predictions.jsonl"
    audit_path = cache.with_suffix(".audit.json")
    if cache.is_file() and audit_path.is_file():
        rows = core.read_jsonl(cache)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        metadata, confidence, audit = fit_saplma_scores(
            backbone, seed, split=split, device=device
        )
        rows = [
            {
                "qa_id": str(row["qa_id"]),
                "saplma": float(confidence[index]),
            }
            for index, row in enumerate(metadata)
        ]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            "".join(
                json.dumps(row, sort_keys=True) + "\n" for row in rows
            ),
            encoding="utf-8",
        )
        audit.update(
            {
                "schema": "saplma_ood_ccg_predictions_v1",
                "rows": len(rows),
                "backbone": backbone,
                "seed": seed,
                "split": split,
            }
        )
        audit_path.write_text(
            json.dumps(audit, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return (
        overlay_scores(
            shared,
            rows,
            score_field="saplma",
            valid_field=None,
            source=cache,
        ),
        audit,
    )


def build_system_predictions(
    evaluation_root: Path,
    probe_root: Path,
    output_root: Path,
    *,
    device: str,
) -> tuple[dict, dict]:
    systems = {}
    saplma_audits = {}
    for backbone in ("qwen", "medgemma"):
        hidden = {
            seed: core.load_hidden(evaluation_root, backbone, seed)
            for seed in SEEDS
        }
        by_method = {
            method: {
                seed: core.load_verbalized(
                    evaluation_root, backbone, method, seed
                )
                for seed in SEEDS
            }
            for method in ("rlcr", "dcpo", "vl_calibration")
        }
        by_method.update(
            {
                method: {
                    seed: hidden[seed][method] for seed in SEEDS
                }
                for method in ("rlvr", "bicr", "dualread")
            }
        )
        for method in ("p_true", "self_probing", "prompt_ensemble", "saplma"):
            by_method[method] = {}

        saplma_audits[backbone] = {}
        for seed in SEEDS:
            shared = hidden[seed]["rlvr"]
            path = ptrue_path(backbone, seed)
            by_method["p_true"][seed] = overlay_scores(
                shared,
                core.read_jsonl(path),
                score_field="p_true",
                valid_field="valid",
                source=path,
            )
            prompted = (
                probe_root / backbone / f"seed{seed}" / "prompted.jsonl"
            )
            prompted_rows = core.read_jsonl(prompted)
            for method in ("self_probing", "prompt_ensemble"):
                by_method[method][seed] = overlay_scores(
                    shared,
                    prompted_rows,
                    score_field=method,
                    valid_field=f"{method}_valid",
                    source=prompted,
                )
            (
                by_method["saplma"][seed],
                saplma_audits[backbone][str(seed)],
            ) = saplma_predictions(
                backbone,
                seed,
                shared,
                split=PTRUE_TAG,
                device=device,
                cache_root=output_root / "score_cache",
            )
        systems[backbone] = by_method
    return systems, saplma_audits


def metric_parts(block: dict) -> tuple[str, str | None]:
    mean = block["ccg_auc_mean"]
    standard_deviation = block["ccg_auc_std"]
    if mean is None:
        return "--", None
    return f"{mean:.3f}", (
        None
        if standard_deviation is None
        else f"{standard_deviation:.3f}".removeprefix("0")
    )


def metric_cell(block: dict, *, bold: bool) -> str:
    mean, standard_deviation = metric_parts(block)
    if mean == "--":
        return "--"
    displayed_mean = f"\\mathbf{{{mean}}}" if bold else mean
    if standard_deviation is None:
        return f"${displayed_mean}$"
    return f"${displayed_mean}_{{\\pm{standard_deviation}}}$"


def latex_table(dataset: str, backbone_results: dict) -> str:
    lines = [
        "\\begin{table}[!t]",
        "\\centering\\footnotesize",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\begin{tabular}{@{}cllcc@{}}",
        "\\toprule",
        (
            "& \\shortstack{Confidence\\\\proxy} & Methods"
            "&\\shortstack{Natural\\\\CCG-AUC} "
            "&\\shortstack{Strict\\\\CCG-AUC}\\\\"
        ),
        "\\midrule",
    ]
    for backbone_index, backbone in enumerate(("qwen", "medgemma")):
        available = backbone_results[backbone]
        natural_best = max(
            (
                available[method]["aggregate"]["natural"]["ccg_auc_mean"]
                for method in METHODS
                if available[method]["aggregate"]["natural"][
                    "ccg_auc_mean"
                ]
                is not None
            ),
            default=None,
        )
        strict_best = max(
            (
                available[method]["aggregate"]["strict"]["ccg_auc_mean"]
                for method in METHODS
                if available[method]["aggregate"]["strict"][
                    "ccg_auc_mean"
                ]
                is not None
            ),
            default=None,
        )
        first_backbone_row = True
        for group_index, (group, methods) in enumerate(METHOD_GROUPS):
            for method_index, method in enumerate(methods):
                prefix = " "
                if first_backbone_row:
                    prefix = (
                        f"\\multirow{{10}}{{*}}{{\\rotatebox[origin=c]{{90}}"
                        f"{{{BACKBONE_NAMES[backbone]}}}}}"
                    )
                    first_backbone_row = False
                group_cell = (
                    f"\\multirow{{{len(methods)}}}{{*}}"
                    f"{{\\shortstack{{{group}}}}}"
                    if method_index == 0 and group != "Hidden state"
                    else (
                        f"\\multirow{{{len(methods)}}}{{*}}{{{group}}}"
                        if method_index == 0
                        else ""
                    )
                )
                natural_block = available[method]["aggregate"]["natural"]
                strict_block = available[method]["aggregate"]["strict"]
                natural = metric_cell(
                    natural_block,
                    bold=(
                        natural_best is not None
                        and natural_block["ccg_auc_mean"] is not None
                        and abs(
                            natural_block["ccg_auc_mean"] - natural_best
                        )
                        < 5e-12
                    ),
                )
                strict = metric_cell(
                    strict_block,
                    bold=(
                        strict_best is not None
                        and strict_block["ccg_auc_mean"] is not None
                        and abs(
                            strict_block["ccg_auc_mean"] - strict_best
                        )
                        < 5e-12
                    ),
                )
                lines.append(
                    f"{prefix} & {group_cell} & {METHOD_NAMES[method]} "
                    f"& {natural} & {strict}\\\\"
                )
            if group_index < len(METHOD_GROUPS) - 1:
                lines.append("\\addlinespace[2pt]")
        if backbone_index == 0:
            lines.append("\\midrule")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            (
                "\\caption{Natural and strict-same-answer OOD "
                f"counterfactual confidence grounding on {DATASET_NAMES[dataset]}. "
                "Strict pairs require the same non-empty canonical actor "
                "answer on the real and hard-negative image. $0.5$ is chance.}"
            ),
            f"\\label{{tab:grounding_{dataset}}}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--probe-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_rows = core.read_jsonl(args.manifest)
    pairs = core.pair_index(manifest_rows)
    datasets = sorted(
        {str(row["dataset_slug"]) for row in manifest_rows}
    )
    systems, saplma_audits = build_system_predictions(
        args.evaluation_root,
        args.probe_root,
        args.output_root,
        device=args.device,
    )

    results = {
        "schema": "ood_ccg_full_roster_v1",
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "methods": list(METHODS),
        "bootstrap": {
            "draws": args.bootstrap_draws,
            "cluster": "source_image_id",
            "interval": "percentile 95%",
        },
        "saplma_fit": saplma_audits,
        "datasets": {},
    }
    all_details = []
    for dataset_index, dataset in enumerate(datasets):
        dataset_result = {}
        for backbone_index, backbone in enumerate(("qwen", "medgemma")):
            backbone_result = {}
            for method_index, method in enumerate(METHODS):
                per_seed = {}
                for seed in SEEDS:
                    block, details = core.evaluate(
                        systems[backbone][method][seed],
                        pairs,
                        dataset=dataset,
                        bootstrap_seed=(
                            20260728
                            + dataset_index * 10_000
                            + backbone_index * 1_000
                            + method_index * 100
                            + seed
                        ),
                        bootstrap_draws=args.bootstrap_draws,
                    )
                    per_seed[str(seed)] = block
                    all_details.extend(
                        {
                            **row,
                            "backbone": backbone,
                            "method": method,
                            "seed": seed,
                        }
                        for row in details
                    )
                backbone_result[method] = {
                    "per_seed": per_seed,
                    "aggregate": core.aggregate_method(per_seed),
                }
            dataset_result[backbone] = backbone_result
        results["datasets"][dataset] = dataset_result

    results_path = args.output_root / "results_full_roster.json"
    results_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    detail_path = args.output_root / "per_pair_full_roster.jsonl"
    detail_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in all_details
        ),
        encoding="utf-8",
    )
    for dataset in datasets:
        (args.output_root / f"table_full_{dataset}.tex").write_text(
            latex_table(dataset, results["datasets"][dataset]),
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "results": str(results_path.resolve()),
                "results_sha256": sha256_file(results_path),
                "per_pair": str(detail_path.resolve()),
                "per_pair_sha256": sha256_file(detail_path),
                "tables": [
                    str(
                        (
                            args.output_root
                            / f"table_full_{dataset}.tex"
                        ).resolve()
                    )
                    for dataset in datasets
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
