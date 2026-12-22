#!/usr/bin/env python3
"""Train the frozen same-actor PIK/BICR comparator on cached prompt states.

The model and objective mirror the official BICR implementation.  The only data
adaptation is our already-frozen image-level train/calibration split and our
shared actor/prompt/correctness protocol.  Run this script once with ``--arm
pik`` and once with ``--arm bicr`` on identical feature roots.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
# Keep the environment's NumPy/SciPy ahead of the project-local dependency
# bundle; only packages absent from the environment (notably Optuna) resolve here.
sys.path.append(str(EXP / "vendor"))

from scripts import train_eval_confidence_heads as H  # noqa: E402
from scripts import train_eval_bidir_heads as B  # noqa: E402
from scripts import train_eval_natural_visual_verifier as N  # noqa: E402
from scripts.compare_locked_reliability_systems import tie_aware_aurc  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402

LAYERS = ("0", "256", "512", "256,128", "512,256", "1024,512", "1024,512,256")
DROPOUTS = (0.0, 0.1, 0.3, 0.5)


def load_features(root: Path) -> tuple[dict[str, np.ndarray], list[dict]]:
    paths = sorted(root.glob("shard_*_of_*/chunk_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no BICR chunks below {root}")
    arrays = {name: [] for name in ("keys", "h_real", "h_blank", "z")}
    rows: list[dict] = []
    seen: set[str] = set()
    for path in paths:
        metadata = [
            json.loads(line) for line in path.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        with np.load(path) as payload:
            for name in arrays:
                arrays[name].append(payload[name].copy())
            keys = payload["keys"].astype(str).tolist()
        if len(keys) != len(metadata):
            raise ValueError(f"feature/metadata mismatch: {path}")
        for key, row in zip(keys, metadata):
            if key in seen or key != str(row["qa_id"]):
                raise ValueError(f"duplicate or misaligned key: {key}")
            seen.add(key)
            rows.append(row)
    combined = {name: np.concatenate(parts, axis=0) for name, parts in arrays.items()}
    order = np.argsort(combined["keys"].astype(str))
    combined = {name: value[order] for name, value in combined.items()}
    rows = [rows[index] for index in order]
    if combined["keys"].astype(str).tolist() != [str(row["qa_id"]) for row in rows]:
        raise ValueError("global BICR feature alignment failed")
    if not np.array_equal(combined["z"].astype(int), np.asarray([row["z"] for row in rows])):
        raise ValueError("BICR target alignment failed")
    return combined, rows


def ece10(z: np.ndarray, c: np.ndarray) -> float:
    value = 0.0
    for lower, upper in zip(np.linspace(0.0, 0.9, 10), np.linspace(0.1, 1.0, 10)):
        mask = (c > lower) & (c <= upper)
        if mask.any():
            value += float(mask.mean()) * abs(float(c[mask].mean()) - float(z[mask].mean()))
    return float(value)


def scalar_metrics(z: np.ndarray, c: np.ndarray) -> dict:
    unique, counts = np.unique(c, return_counts=True)
    aurc = tie_aware_aurc(c, z)
    return {
        "n": int(len(z)),
        "accuracy_actor_frozen": float(z.mean()),
        "auroc": float(M.auroc(c, z)),
        "brier": float(M.brier(c, z)),
        "aurc_tie_aware": float(aurc),
        "eaurc_tie_aware": float(aurc - M.aurc_optimal(z)),
        "ece10_official_equal_width": ece10(z, c),
        "ece15_equal_width": H.ece(c, z, 15),
        "unique_confidence_values": int(len(unique)),
        "largest_tie_mass": float(counts.max() / len(c)),
        "confidence_mean": float(c.mean()),
        "confidence_std": float(c.std()),
    }


def count_parameters(h_dim: int, layer_string: str) -> int:
    hidden = [] if layer_string == "0" else [int(value) for value in layer_string.split(",")]
    dims = [h_dim, *hidden, 1]
    return int(sum(dims[index] * dims[index + 1] + dims[index + 1] for index in range(len(dims) - 1)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("pik", "bicr"), required=True)
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--validation-features", type=Path, required=True)
    parser.add_argument("--test-features", type=Path, required=True)
    parser.add_argument("--vqarad-features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument(
        "--fixed-params",
        type=Path,
        help=(
            "optional frozen JSON hyperparameter mapping; when supplied, enqueue exactly "
            "this configuration and run one trial instead of a new search"
        ),
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import optuna
    import torch

    optuna.logging.set_verbosity(optuna.logging.INFO)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    class SharedMLP(torch.nn.Module):
        def __init__(self, h_dim: int, layer_string: str, dropout: float):
            super().__init__()
            if layer_string == "0":
                self.net = torch.nn.Linear(h_dim, 1)
            else:
                hidden = [int(value) for value in layer_string.split(",")]
                dims = [h_dim, *hidden]
                blocks = []
                for left, right in zip(dims[:-1], dims[1:]):
                    blocks.extend([torch.nn.Linear(left, right), torch.nn.ReLU()])
                    if dropout > 0:
                        blocks.append(torch.nn.Dropout(dropout))
                blocks.append(torch.nn.Linear(dims[-1], 1))
                self.net = torch.nn.Sequential(*blocks)

        def forward(self, value):
            return self.net(value).squeeze(-1)

    train, train_rows = load_features(args.train_features)
    datasets = {
        "slake_validation": load_features(args.validation_features),
        "slake_test": load_features(args.test_features),
        "vqa_rad_600": load_features(args.vqarad_features),
    }
    fit_mask = np.asarray([not B.is_calibration_image(str(row["image_id"])) for row in train_rows])
    fit_index = np.flatnonzero(fit_mask)
    calibration_index = np.flatnonzero(~fit_mask)
    device = torch.device(args.device)
    x_fit = torch.as_tensor(train["h_real"][fit_index].astype(np.float32), device=device)
    xb_fit = torch.as_tensor(train["h_blank"][fit_index].astype(np.float32), device=device)
    z_fit = torch.as_tensor(train["z"][fit_index].astype(np.float32), device=device)
    x_cal = torch.as_tensor(train["h_real"][calibration_index].astype(np.float32), device=device)
    z_cal_np = train["z"][calibration_index].astype(np.float64)
    z_cal = torch.as_tensor(z_cal_np.astype(np.float32), device=device)
    pos_weight = torch.as_tensor(
        [float((z_fit == 0).sum().item() / max(1, (z_fit == 1).sum().item()))], device=device
    )
    h_dim = int(x_fit.shape[1])
    args.output.mkdir(parents=True, exist_ok=True)
    trial_dir = args.output / "trials"
    trial_dir.mkdir(exist_ok=True)

    def predict(model, tensor):
        model.eval()
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(tensor), 1024):
                outputs.append(model(tensor[start : start + 1024]).float().cpu().numpy())
        return np.concatenate(outputs)

    def objective(trial):
        layer_string = trial.suggest_categorical("classifier_layers", LAYERS)
        dropout = trial.suggest_categorical("dropout", DROPOUTS)
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
        beta = trial.suggest_float("beta_brier", 0.0, 0.5) if args.arm == "bicr" else 0.0
        rank_weight = trial.suggest_float("lambda_rank", 0.01, 0.3) if args.arm == "bicr" else 0.0
        margin = trial.suggest_float("margin", 0.05, 0.25) if args.arm == "bicr" else 0.1
        n_params = count_parameters(h_dim, layer_string)
        if not 1 <= n_params <= 5_000_000:
            return float("-inf")

        model = SharedMLP(h_dim, layer_string, dropout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        best_score = float("-inf")
        best_state = None
        best_epoch = -1
        patience = 0
        n_fit = len(fit_index)
        for epoch in range(args.max_epochs):
            model.train()
            permutation = torch.randperm(n_fit, device=device)
            for start in range(0, n_fit, args.batch_size):
                index = permutation[start : start + args.batch_size]
                real = x_fit[index]
                labels = z_fit[index]
                optimizer.zero_grad(set_to_none=True)
                real_logit = model(real)
                real_probability = torch.sigmoid(real_logit)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    real_logit, labels, pos_weight=pos_weight
                )
                if args.arm == "bicr":
                    loss = loss + beta * torch.mean((real_probability - labels) ** 2)
                    blank_probability = torch.sigmoid(model(xb_fit[index]))
                    rank = torch.relu(margin - (real_probability - blank_probability))
                    rank = (rank * labels).sum() / (labels.sum() + 1e-8)
                    loss = loss + rank_weight * rank
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            cal_logits = predict(model, x_cal)
            cal_prob = N.sigmoid(cal_logits)
            auroc = float(M.auroc(cal_prob, z_cal_np))
            ece = ece10(z_cal_np, cal_prob)
            score = 0.6 * auroc + 0.4 * (1.0 - ece)
            trial.report(score, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                patience = 0
            else:
                patience += 1
            if patience >= args.patience:
                break
        if best_state is None:
            raise RuntimeError("trial produced no checkpoint")
        torch.save(
            {
                "state_dict": best_state,
                "classifier_layers": layer_string,
                "dropout": dropout,
                "best_epoch": best_epoch,
                "best_score": best_score,
                "n_parameters": n_params,
                "arm": args.arm,
            },
            trial_dir / f"trial_{trial.number:03d}.pt",
        )
        return best_score

    fixed_params = None
    if args.fixed_params is not None:
        fixed_params = json.loads(args.fixed_params.read_text(encoding="utf-8"))
        required = {"classifier_layers", "dropout", "learning_rate", "weight_decay"}
        if args.arm == "bicr":
            required |= {"beta_brier", "lambda_rank", "margin"}
        if set(fixed_params) != required:
            raise ValueError(
                f"fixed parameter keys must be exactly {sorted(required)}, "
                f"got {sorted(fixed_params)}"
            )
        if fixed_params["classifier_layers"] not in LAYERS:
            raise ValueError("fixed classifier_layers is outside the frozen search space")
        if float(fixed_params["dropout"]) not in DROPOUTS:
            raise ValueError("fixed dropout is outside the frozen search space")

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5, n_warmup_steps=10, interval_steps=5
        ),
    )
    if fixed_params is not None:
        study.enqueue_trial(fixed_params, skip_if_exists=False)
    effective_n_trials = 1 if fixed_params is not None else args.n_trials
    study.optimize(objective, n_trials=effective_n_trials, n_jobs=1, show_progress_bar=True)
    best_number = int(study.best_trial.number)
    checkpoint = torch.load(trial_dir / f"trial_{best_number:03d}.pt", map_location=device)
    best_model = SharedMLP(h_dim, checkpoint["classifier_layers"], checkpoint["dropout"]).to(device)
    best_model.load_state_dict(checkpoint["state_dict"])
    best_model.eval()

    cal_logits = predict(best_model, x_cal)
    temperature, temperature_audit = B.fit_temperature(cal_logits, z_cal_np)
    result = {
        "schema": "frozen_official_style_bicr_comparator_v1",
        "analysis_class": "FROZEN_COMPARATOR",
        "arm": args.arm,
        "actor_frozen": True,
        "inference_view": "real_image_prompt_final_hidden_only",
        "config": {
            "seed": args.seed,
            "n_trials": effective_n_trials,
            "hyperparameter_protocol": (
                "frozen_external_configuration_no_search"
                if fixed_params is not None else "optuna_search"
            ),
            "fixed_params_path": (
                str(args.fixed_params.resolve()) if args.fixed_params is not None else None
            ),
            "batch_size": args.batch_size,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "selection": "0.6*AUROC+0.4*(1-ECE10) on frozen train calibration images",
            "best_trial": best_number,
            "best_value": float(study.best_value),
            "best_params": study.best_params,
            "best_epoch": int(checkpoint["best_epoch"]),
            "n_parameters": int(checkpoint["n_parameters"]),
        },
        "data": {
            "train_rows": len(train_rows),
            "fit_rows": int(len(fit_index)),
            "calibration_rows": int(len(calibration_index)),
            "fit_positive_rate": float(train["z"][fit_index].mean()),
            "calibration_positive_rate": float(z_cal_np.mean()),
        },
        "temperature": temperature_audit,
        "evaluations": {},
    }
    for split, (features, rows) in datasets.items():
        tensor = torch.as_tensor(features["h_real"].astype(np.float32), device=device)
        logits = predict(best_model, tensor)
        raw = N.sigmoid(logits)
        calibrated = N.sigmoid(logits / temperature)
        z = features["z"].astype(np.int64)
        result["evaluations"][split] = {
            "raw": scalar_metrics(z, raw),
            "temperature_scaled": scalar_metrics(z, calibrated),
        }
        N.save_predictions(
            args.output / f"{split}_predictions.jsonl",
            rows,
            {f"{args.arm}_raw": raw, f"{args.arm}_temperature_scaled": calibrated},
        )
    torch.save(
        {
            **checkpoint,
            "temperature": float(temperature),
            "best_params": study.best_params,
        },
        args.output / "best_model.pt",
    )
    (args.output / "study_trials.json").write_text(
        json.dumps([
            {
                "number": trial.number,
                "state": trial.state.name,
                "value": trial.value,
                "params": trial.params,
            }
            for trial in study.trials
        ], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary = (args.output / "result.json").with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.output / "result.json")
    print(json.dumps({
        "arm": args.arm,
        "best_trial": result["config"],
        "evaluations": result["evaluations"],
    }, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
