#!/usr/bin/env python3
"""Fit the SAPLMA classifier on mid-layer statement activations.

SAPLMA's classifier is a small feedforward network (256-128-64, ReLU, sigmoid)
over a hidden-layer activation.  We keep that architecture and apply this
paper's shared fitting protocol so the row is comparable with every other probe:
the same image-disjoint fit/calibration partition of SLAKE-train, the same
epoch-selection rule, and the same scalar temperature fitted on calibration
images only.  Test and OOD data are never used for selection.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP.parent))

from dualread.reader import is_calibration_image  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402

ROOT = EXP / "artifacts/natural_visual_verifier/saplma_states_v1"
SEEDS = (43, 17, 29)
# Splits the fitted probe is applied to; the fit itself always uses SLAKE-train.
EVAL_SPLITS = ["slake_test", "vqa_rad_600"]
LAYERS = (256, 128, 64)
FIT_SEED = 20260717


def load(backbone: str, seed: int, split: str):
    payload = np.load(ROOT / backbone / f"seed{seed}" / f"{split}.npz")
    rows = [
        json.loads(line)
        for line in (ROOT / backbone / f"seed{seed}" / f"{split}.jsonl").read_text().splitlines()
        if line.strip()
    ]
    keys = payload["keys"].astype(str).tolist()
    if [r["qa_id"] for r in rows] != keys:
        raise ValueError(f"metadata/state misalignment for {backbone}/{seed}/{split}")
    return payload["h"].astype(np.float32), payload["z"].astype(np.int64), rows


def fit_one(backbone: str, seed: int, device: str, eval_splits=None) -> dict:
    import torch
    from torch import nn

    train_h, train_z, train_rows = load(backbone, seed, "train")
    flags = np.asarray([is_calibration_image(str(r["image_id"])) for r in train_rows])
    fit_i, cal_i = np.flatnonzero(~flags), np.flatnonzero(flags)

    torch.manual_seed(FIT_SEED)
    np.random.seed(FIT_SEED)
    mean = train_h[fit_i].mean(0)
    scale = train_h[fit_i].std(0)
    scale[scale < 1e-6] = 1.0
    standardise = lambda x: torch.as_tensor((x - mean) / scale, dtype=torch.float32, device=device)

    dims = [train_h.shape[1], *LAYERS]
    blocks: list[nn.Module] = []
    for left, right in zip(dims[:-1], dims[1:]):
        blocks.extend([nn.Linear(left, right), nn.ReLU()])
    blocks.append(nn.Linear(dims[-1], 1))
    model = nn.Sequential(*blocks).to(device)

    x_fit, x_cal = standardise(train_h[fit_i]), standardise(train_h[cal_i])
    y_fit = torch.as_tensor(train_z[fit_i], dtype=torch.float32, device=device)
    z_cal = train_z[cal_i]
    positives, negatives = float((y_fit == 1).sum()), float((y_fit == 0).sum())
    pos_weight = torch.as_tensor([negatives / max(positives, 1.0)], device=device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=2e-6)

    best, best_epoch, best_state, patience = -math.inf, -1, None, 0
    for epoch in range(200):
        model.train()
        order = torch.randperm(len(fit_i), device=device)
        for start in range(0, len(fit_i), 32):
            index = order[start : start + 32]
            optimiser.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(x_fit[index]).squeeze(-1), y_fit[index], pos_weight=pos_weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
        model.eval()
        with torch.inference_mode():
            probability = torch.sigmoid(model(x_cal).squeeze(-1)).float().cpu().numpy()
        score = 0.6 * M.auroc(probability, z_cal) + 0.4 * (1.0 - float(M.ece_10(probability, z_cal)))
        if score > best:
            best, best_epoch, patience = score, epoch + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 20:
                break
    model.load_state_dict(best_state)
    model.eval()

    from scipy.optimize import minimize_scalar

    with torch.inference_mode():
        cal_logits = model(x_cal).squeeze(-1).float().cpu().numpy().astype(np.float64)
    target = z_cal.astype(np.float64)

    def objective(log_temperature: float) -> float:
        scaled = cal_logits / float(np.exp(log_temperature))
        return float(np.mean(
            np.maximum(scaled, 0.0) - scaled * target + np.log1p(np.exp(-np.abs(scaled)))
        ))

    temperature = float(np.exp(minimize_scalar(objective, bounds=(-4, 4), method="bounded").x))

    out = {"best_epoch": best_epoch, "temperature": temperature, "splits": {}}
    for split in (eval_splits or EVAL_SPLITS):
        h, z, _ = load(backbone, seed, split)
        with torch.inference_mode():
            logits = model(standardise(h)).squeeze(-1).float().cpu().numpy().astype(np.float64)
        c = 1.0 / (1.0 + np.exp(-np.clip(logits / temperature, -40, 40)))
        out["splits"][split] = {
            "auroc": float(M.auroc(c, z)),
            "ece15": float(M.ece_10(c, z, n_bins=15)),
            "brier": float(M.brier(c, z)),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "probe_result.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval-splits", nargs="+", default=EVAL_SPLITS,
                        help="splits to apply the fitted probe to")
    args = parser.parse_args()

    per_seed = {
        backbone: {str(s): fit_one(backbone, s, args.device, args.eval_splits) for s in SEEDS}
        for backbone in ("qwen", "medgemma")
    }
    aggregate = {
        backbone: {
            split: {
                metric: {
                    "mean": st.mean([per_seed[backbone][str(s)]["splits"][split][metric] for s in SEEDS]),
                    "std_sample": st.stdev([per_seed[backbone][str(s)]["splits"][split][metric] for s in SEEDS]),
                }
                for metric in ("auroc", "ece15", "brier")
            }
            for split in args.eval_splits
        }
        for backbone in per_seed
    }
    args.output.write_text(json.dumps({
        "schema": "saplma_probe_v1",
        "classifier": {"hidden_layers": list(LAYERS), "selection": "0.6*AUROC+0.4*(1-ECE10) on calibration images"},
        "protocol": "image-disjoint fit/calibration split of SLAKE-train; temperature on calibration images only",
        "aggregate": aggregate, "per_seed": per_seed,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for backbone in aggregate:
        for split in aggregate[backbone]:
            a = aggregate[backbone][split]
            print(f'{backbone:9s} {split:12s} ' + '  '.join(
                f'{m}={a[m]["mean"]:.3f}±{a[m]["std_sample"]:.3f}' for m in ("auroc", "ece15", "brier")))


if __name__ == "__main__":
    main()
