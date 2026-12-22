#!/usr/bin/env python3
"""Fit the frozen SAPLMA head on SLAKE and export per-question OOD6 scores.

This is the row-producing companion to ``fit_saplma_probe.py``.  The fitting
protocol is intentionally identical: image-disjoint SLAKE-train fit/calibration,
the preregistered 256-128-64 MLP, calibration-only epoch selection, and one
calibration-only scalar temperature.  OOD states are inference-only.

The output layout matches ``aggregate_ood6_reliability.py``:

  <output-root>/<domain>/<backbone>/seed<seed>/saplma.jsonl

Each row contains ``qa_id``, ``z``, and calibrated ``saplma`` confidence.
Existing valid prediction files are reused; an invalid one is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(ROOT))

from dualread.reader import is_calibration_image  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402

SEEDS = (43, 17, 29)
BACKBONES = ("qwen", "medgemma")
LAYERS = (256, 128, 64)
FIT_SEED = 20260717

SPLITS = {
    "ood6ov_pathvqa_1000": ("pathvqa_1000", 1000),
    "ood6ov_pmcvqa_mc_text_1000": ("pmcvqa_mc_text_1000", 1000),
    "ood6ov_omnimedvqa_mc_text_920": ("omnimedvqa_mc_text_920", 920),
    "ood6ov_rexvqa_mc_text_1000": ("rexvqa_mc_text_1000", 1000),
    "ood6ov_vqamed2019_full496": ("vqamed2019_full496", 496),
}


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_states(state_root: Path, backbone: str, seed: int, split: str):
    npz_path = state_root / backbone / f"seed{seed}" / f"{split}.npz"
    jsonl_path = state_root / backbone / f"seed{seed}" / f"{split}.jsonl"
    with np.load(npz_path) as payload:
        hidden = payload["h"].astype(np.float32)
        labels = payload["z"].astype(np.int64)
        keys = payload["keys"].astype(str).tolist()
    rows = read_jsonl(jsonl_path)
    row_keys = [str(row["qa_id"]) for row in rows]
    if keys != row_keys:
        raise ValueError(f"metadata/state misalignment for {backbone}/{seed}/{split}")
    if hidden.shape[0] != len(keys) or labels.shape[0] != len(keys):
        raise ValueError(f"array/state row mismatch for {backbone}/{seed}/{split}")
    if not np.array_equal(labels, np.asarray([int(row["z"]) for row in rows])):
        raise ValueError(f"label/state mismatch for {backbone}/{seed}/{split}")
    return hidden, labels, rows


def fit_and_predict(
    state_root: Path,
    backbone: str,
    seed: int,
    device: str,
) -> tuple[dict, dict[str, list[dict]]]:
    import torch
    from scipy.optimize import minimize_scalar
    from torch import nn

    train_h, train_z, train_rows = load_states(
        state_root, backbone, seed, "train"
    )
    calibration_flags = np.asarray(
        [is_calibration_image(str(row["image_id"])) for row in train_rows]
    )
    fit_indices = np.flatnonzero(~calibration_flags)
    calibration_indices = np.flatnonzero(calibration_flags)
    if not len(fit_indices) or not len(calibration_indices):
        raise ValueError(f"empty SAPLMA fit/calibration split for {backbone}/seed{seed}")

    torch.manual_seed(FIT_SEED)
    np.random.seed(FIT_SEED)
    mean = train_h[fit_indices].mean(0)
    scale = train_h[fit_indices].std(0)
    scale[scale < 1e-6] = 1.0

    def standardise(values: np.ndarray):
        return torch.as_tensor(
            (values - mean) / scale, dtype=torch.float32, device=device
        )

    dimensions = [train_h.shape[1], *LAYERS]
    blocks: list[nn.Module] = []
    for left, right in zip(dimensions[:-1], dimensions[1:]):
        blocks.extend([nn.Linear(left, right), nn.ReLU()])
    blocks.append(nn.Linear(dimensions[-1], 1))
    model = nn.Sequential(*blocks).to(device)

    x_fit = standardise(train_h[fit_indices])
    x_calibration = standardise(train_h[calibration_indices])
    y_fit = torch.as_tensor(
        train_z[fit_indices], dtype=torch.float32, device=device
    )
    z_calibration = train_z[calibration_indices]
    positives = float((y_fit == 1).sum())
    negatives = float((y_fit == 0).sum())
    positive_weight = torch.as_tensor(
        [negatives / max(positives, 1.0)], device=device
    )
    optimiser = torch.optim.Adam(
        model.parameters(), lr=1e-4, weight_decay=2e-6
    )

    best_score = -math.inf
    best_epoch = -1
    best_state = None
    patience = 0
    for epoch in range(200):
        model.train()
        order = torch.randperm(len(fit_indices), device=device)
        for start in range(0, len(fit_indices), 32):
            indices = order[start : start + 32]
            optimiser.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(x_fit[indices]).squeeze(-1),
                y_fit[indices],
                pos_weight=positive_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
        model.eval()
        with torch.inference_mode():
            probabilities = (
                torch.sigmoid(model(x_calibration).squeeze(-1))
                .float()
                .cpu()
                .numpy()
            )
        score = 0.6 * M.auroc(probabilities, z_calibration) + 0.4 * (
            1.0 - float(M.ece_10(probabilities, z_calibration))
        )
        if score > best_score:
            best_score = score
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
        raise RuntimeError(f"SAPLMA fit produced no checkpoint for {backbone}/seed{seed}")
    model.load_state_dict(best_state)
    model.eval()

    with torch.inference_mode():
        calibration_logits = (
            model(x_calibration).squeeze(-1).float().cpu().numpy().astype(np.float64)
        )
    calibration_targets = z_calibration.astype(np.float64)

    def objective(log_temperature: float) -> float:
        scaled = calibration_logits / float(np.exp(log_temperature))
        return float(
            np.mean(
                np.maximum(scaled, 0.0)
                - scaled * calibration_targets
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

    metrics: dict[str, dict[str, float]] = {}
    predictions: dict[str, list[dict]] = {}
    for split, (_domain, expected_rows) in SPLITS.items():
        hidden, labels, rows = load_states(state_root, backbone, seed, split)
        if len(rows) != expected_rows:
            raise ValueError(
                f"{backbone}/seed{seed}/{split}: "
                f"expected {expected_rows} rows, found {len(rows)}"
            )
        with torch.inference_mode():
            logits = (
                model(standardise(hidden))
                .squeeze(-1)
                .float()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
        confidence = 1.0 / (
            1.0 + np.exp(-np.clip(logits / temperature, -40, 40))
        )
        predictions[split] = [
            {
                "qa_id": str(row["qa_id"]),
                "saplma": float(probability),
                "z": int(label),
            }
            for row, probability, label in zip(rows, confidence, labels)
        ]
        metrics[split] = {
            "rows": len(rows),
            "accuracy": float(np.mean(labels)),
            "auroc": float(M.auroc(confidence, labels)),
            "ece15": float(M.ece_10(confidence, labels, n_bins=15)),
            "brier": float(M.brier(confidence, labels)),
        }
    return {
        "best_epoch": best_epoch,
        "temperature": temperature,
        "splits": metrics,
    }, predictions


def validate_existing_prediction(path: Path, rows: list[dict]) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    existing = read_jsonl(path)
    if len(existing) != len(rows):
        raise ValueError(f"{path}: existing row count differs")
    expected_keys = [str(row["qa_id"]) for row in rows]
    existing_keys = [str(row.get("qa_id", "")) for row in existing]
    if existing_keys != expected_keys:
        raise ValueError(f"{path}: existing qa_id order differs")
    for row in existing:
        if "saplma" not in row or "z" not in row:
            raise ValueError(f"{path}: existing row lacks saplma/z")
    return True


def write_jsonl_exclusive(path: Path, rows: list[dict]) -> None:
    if validate_existing_prediction(path, rows):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(temporary, path)


def write_summary_exclusive(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing summary: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--state-root",
        type=Path,
        default=EXP / "artifacts/natural_visual_verifier/saplma_states_v1",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    per_seed: dict[str, dict[str, dict]] = {}
    for backbone in BACKBONES:
        per_seed[backbone] = {}
        for seed in SEEDS:
            result, predictions = fit_and_predict(
                args.state_root, backbone, seed, args.device
            )
            per_seed[backbone][str(seed)] = result
            for split, rows in predictions.items():
                domain = SPLITS[split][0]
                destination = (
                    args.output_root
                    / domain
                    / backbone
                    / f"seed{seed}"
                    / "saplma.jsonl"
                )
                write_jsonl_exclusive(destination, rows)
                print(f"[saplma] wrote/validated {destination} ({len(rows)} rows)")

    aggregate = {
        backbone: {
            split: {
                metric: {
                    "mean": st.mean(
                        per_seed[backbone][str(seed)]["splits"][split][metric]
                        for seed in SEEDS
                    ),
                    "std_sample": st.stdev(
                        per_seed[backbone][str(seed)]["splits"][split][metric]
                        for seed in SEEDS
                    ),
                }
                for metric in ("auroc", "ece15", "brier")
            }
            for split in SPLITS
        }
        for backbone in BACKBONES
    }
    write_summary_exclusive(
        args.summary_output,
        {
            "schema": "ood6_saplma_predictions_v1",
            "classifier": {
                "hidden_layers": list(LAYERS),
                "selection": "0.6*AUROC+0.4*(1-ECE10) on SLAKE calibration images",
            },
            "protocol": (
                "image-disjoint SLAKE-train fit/calibration; "
                "temperature on SLAKE calibration only; OOD inference only"
            ),
            "splits": SPLITS,
            "aggregate": aggregate,
            "per_seed": per_seed,
        },
    )
    print(args.summary_output)


if __name__ == "__main__":
    main()
