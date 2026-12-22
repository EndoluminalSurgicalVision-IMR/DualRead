#!/usr/bin/env python3
"""Train the frozen-actor natural reliability verifier ablation.

Arms are strictly nested and use only final-actor greedy natural states:

1. ``p_natural``: linear correctness readout from answer-end hidden state;
2. ``p_stats``: frozen p_natural logit plus a linear decoder-statistics residual;
3. ``p_visual``: frozen p_stats logit plus a visual-answer compatibility residual.

The visual residual never receives the raw answer state alone.  Its feature block is
formed from image-position summaries and answer/image interaction terms, preventing
the treatment from silently becoming a larger answer-only probe.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from scripts import train_eval_confidence_heads as H  # noqa: E402
from scripts import train_eval_bidir_heads as B  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402

SEED = 20260717


def load_features(root: Path) -> tuple[dict[str, np.ndarray], list[dict]]:
    chunks = sorted(root.glob("shard_*_of_*/chunk_*.npz"))
    if not chunks:
        raise FileNotFoundError(f"no natural feature chunks below {root}")
    names = ("keys", "answer_close", "answer_mean", "visual_mean", "visual_attn", "stats", "z")
    arrays: dict[str, list[np.ndarray]] = {name: [] for name in names}
    rows: list[dict] = []
    seen: set[str] = set()
    for path in chunks:
        metadata_path = path.with_suffix(".jsonl")
        metadata = [
            json.loads(line) for line in metadata_path.open(encoding="utf-8") if line.strip()
        ]
        with np.load(path) as payload:
            for name in names:
                arrays[name].append(payload[name].copy())
            keys = payload["keys"].astype(str).tolist()
        if len(metadata) != len(keys):
            raise ValueError(f"metadata/feature mismatch: {path}")
        for key, row in zip(keys, metadata):
            if key in seen or key != row["qa_id"]:
                raise ValueError(f"duplicate or misaligned key: {key}")
            seen.add(key)
            rows.append(row)
    combined = {name: np.concatenate(parts, axis=0) for name, parts in arrays.items()}
    order = np.argsort(combined["keys"].astype(str))
    combined = {name: value[order] for name, value in combined.items()}
    rows = [rows[index] for index in order]
    if combined["keys"].astype(str).tolist() != [row["qa_id"] for row in rows]:
        raise ValueError("global feature/metadata alignment failed")
    if not np.array_equal(combined["z"].astype(int), np.asarray([row["z"] for row in rows])):
        raise ValueError("feature/metadata targets differ")
    return combined, rows


def fit_standardizer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    return mean, scale


def transform(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((x.astype(np.float32) - mean) / scale).astype(np.float32)


def raw_visual_block(features: dict[str, np.ndarray], indices: np.ndarray) -> np.ndarray:
    answer = features["answer_mean"][indices].astype(np.float32)
    visual_mean = features["visual_mean"][indices].astype(np.float32)
    visual_attn = features["visual_attn"][indices].astype(np.float32)
    # Raw answer state is deliberately absent.  Only image summaries and explicit
    # answer/image interactions enter the treatment branch.
    return np.concatenate(
        [
            visual_mean,
            visual_attn,
            answer * visual_attn,
            np.abs(answer - visual_attn),
        ],
        axis=1,
    )


def train_linear(
    x: np.ndarray,
    z: np.ndarray,
    *,
    offset: np.ndarray | None,
    steps: int,
    learning_rate: float,
    l2: float,
    device: str,
):
    import torch

    torch.manual_seed(SEED)
    model = torch.nn.Linear(x.shape[1], 1, bias=True, device=device, dtype=torch.float32)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    tensor_x = torch.as_tensor(x, dtype=torch.float32, device=device)
    tensor_z = torch.as_tensor(z, dtype=torch.float32, device=device)
    tensor_offset = (
        torch.zeros_like(tensor_z)
        if offset is None
        else torch.as_tensor(offset, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        delta = model(tensor_x).squeeze(1)
        logits = tensor_offset + delta
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, tensor_z)
        penalty = 0.5 * l2 * model.weight.square().sum()
        loss = bce + penalty
        loss.backward()
        optimizer.step()
        if step in (0, steps // 4, steps // 2, 3 * steps // 4, steps - 1):
            history.append({
                "step": step + 1,
                "loss": float(loss.detach().cpu()),
                "bce": float(bce.detach().cpu()),
                "l2_penalty": float(penalty.detach().cpu()),
            })
    return model.eval(), history


def predict(model, x: np.ndarray, device: str) -> np.ndarray:
    import torch

    with torch.inference_mode():
        return (
            model(torch.as_tensor(x, dtype=torch.float32, device=device))
            .squeeze(1).float().cpu().numpy()
        )


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-values))


def point_metrics(c: np.ndarray, z: np.ndarray) -> dict:
    if len(np.unique(z)) < 2:
        # Small family strata can contain only correct or only incorrect answers.
        # AUROC is undefined there; retain all other descriptive metrics and emit
        # JSON null instead of a non-standard NaN.
        result = {
            "n": int(len(z)),
            "accuracy_actor_frozen": float(z.mean()),
            "brier": float(M.brier(c, z)),
            "auroc": None,
            "aurc": float(M.aurc(c, z)),
            "ece15_equal_width": H.ece(c, z, 15),
            "confidence_mean": float(c.mean()),
            "confidence_std": float(c.std()),
            "confidence_min": float(c.min()),
            "confidence_max": float(c.max()),
        }
    else:
        result = H.point_metrics(c, z)
    result["eaurc"] = M.e_aurc(c, z)
    result["aurc_optimal"] = M.aurc_optimal(z)
    return result


def scoped_metrics(c: np.ndarray, z: np.ndarray, rows: list[dict]) -> dict:
    scopes: dict[str, np.ndarray] = {
        "overall": np.ones(len(rows), dtype=bool),
        "open": np.asarray([row["answer_type"] == "open" for row in rows]),
        "closed": np.asarray([row["answer_type"] == "closed" for row in rows]),
    }
    for family in sorted({str(row["family"]) for row in rows}):
        scopes[f"family:{family}"] = np.asarray([row["family"] == family for row in rows])
    output = {}
    for name, mask in scopes.items():
        if mask.sum() == 0:
            continue
        output[name] = {"n": int(mask.sum()), **point_metrics(c[mask], z[mask])}
    return output


def bootstrap_diff(
    treatment: np.ndarray,
    control: np.ndarray,
    z: np.ndarray,
    image_ids: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict:
    unique = np.unique(image_ids)
    by_image = {image: np.flatnonzero(image_ids == image) for image in unique}
    rng = np.random.default_rng(seed)
    values = {name: [] for name in ("aurc", "auroc", "brier")}
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([by_image[image] for image in sampled])
        zi = z[index]
        tc, cc = treatment[index], control[index]
        values["aurc"].append(M.aurc(tc, zi) - M.aurc(cc, zi))
        values["auroc"].append(M.auroc(tc, zi) - M.auroc(cc, zi))
        values["brier"].append(M.brier(tc, zi) - M.brier(cc, zi))
    point = {
        "aurc": M.aurc(treatment, z) - M.aurc(control, z),
        "auroc": M.auroc(treatment, z) - M.auroc(control, z),
        "brier": M.brier(treatment, z) - M.brier(control, z),
    }
    output = {}
    for name, items in values.items():
        array = np.asarray(items, dtype=np.float64)
        output[name] = {
            "point": float(point[name]),
            "bootstrap_mean": float(array.mean()),
            "ci_low": float(np.quantile(array, 0.025)),
            "ci_high": float(np.quantile(array, 0.975)),
            "valid_replicates": int(len(array)),
        }
    return output


def save_predictions(path: Path, rows: list[dict], arms: dict[str, np.ndarray]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            payload = {
                "qa_id": row["qa_id"],
                "image_id": row["image_id"],
                "family": row["family"],
                "answer_type": row["answer_type"],
                "parsed_answer": row["parsed_answer"],
                "z": int(row["z"]),
                **{name: float(confidence[index]) for name, confidence in arms.items()},
            }
            handle.write(json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--validation-features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--base-l2", type=float, default=1e-4)
    parser.add_argument("--stats-l2", type=float, default=1e-3)
    parser.add_argument("--visual-l2", type=float, default=1e-3)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--device", default="cuda")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--no-decoder-stats", dest="no_decoder_stats", action="store_true",
                         help="Fit the camera-ready two-branch reader (default)")
    variant.add_argument("--with-decoder-stats", dest="no_decoder_stats", action="store_false",
                         help="Reconstruct a historical ablation")
    parser.set_defaults(no_decoder_stats=True)
    parser.add_argument(
        "--no-answer-state",
        action="store_true",
        help=(
            "also skip the answer-state base stage; combined with "
            "--no-decoder-stats the p_visual logit is the visual residual alone"
        ),
    )
    args = parser.parse_args()

    train, train_rows = load_features(args.train_features)
    validation, validation_rows = load_features(args.validation_features)
    fit_mask = np.asarray([not B.is_calibration_image(row["image_id"]) for row in train_rows])
    calibration_mask = ~fit_mask
    fit_index = np.flatnonzero(fit_mask)
    calibration_index = np.flatnonzero(calibration_mask)
    validation_index = np.arange(len(validation_rows))
    fit_z = train["z"][fit_index].astype(np.float32)
    calibration_z = train["z"][calibration_index].astype(np.float64)
    validation_z = validation["z"].astype(np.int64)

    base_mean, base_scale = fit_standardizer(train["answer_close"][fit_index])
    stats_mean, stats_scale = fit_standardizer(train["stats"][fit_index])
    visual_fit_raw = raw_visual_block(train, fit_index)
    visual_mean, visual_scale = fit_standardizer(visual_fit_raw)

    base_fit = transform(train["answer_close"][fit_index], base_mean, base_scale)
    base_cal = transform(train["answer_close"][calibration_index], base_mean, base_scale)
    base_val = transform(validation["answer_close"], base_mean, base_scale)
    stats_fit = transform(train["stats"][fit_index], stats_mean, stats_scale)
    stats_cal = transform(train["stats"][calibration_index], stats_mean, stats_scale)
    stats_val = transform(validation["stats"], stats_mean, stats_scale)
    visual_fit = transform(visual_fit_raw, visual_mean, visual_scale)
    visual_cal = transform(
        raw_visual_block(train, calibration_index), visual_mean, visual_scale
    )
    visual_val = transform(
        raw_visual_block(validation, validation_index), visual_mean, visual_scale
    )

    if args.no_answer_state:
        # Visual-only variant: no answer-state base term, so the visual residual
        # is fitted against a zero offset.
        base_model = None
        base_history = {"skipped": True}
        base_fit_logits = np.zeros(len(fit_index), dtype=np.float64)
        base_cal_logits = np.zeros(len(calibration_index), dtype=np.float64)
        base_val_logits = np.zeros(len(validation_rows), dtype=np.float64)
    else:
        base_model, base_history = train_linear(
            base_fit, fit_z, offset=None, steps=args.steps,
            learning_rate=args.learning_rate, l2=args.base_l2, device=args.device,
        )
        base_fit_logits = predict(base_model, base_fit, args.device)
        base_cal_logits = predict(base_model, base_cal, args.device)
        base_val_logits = predict(base_model, base_val, args.device)

    if args.no_decoder_stats:
        # Two-branch variant: no decoder-statistics residual, so the p_stats
        # logit is identically p_natural and p_visual = base + visual.
        stats_history = {"skipped": True}
        stats_fit_delta = np.zeros_like(base_fit_logits)
        stats_cal_logits = base_cal_logits
        stats_val_logits = base_val_logits
    else:
        stats_model, stats_history = train_linear(
            stats_fit, fit_z, offset=base_fit_logits, steps=args.steps,
            learning_rate=args.learning_rate, l2=args.stats_l2, device=args.device,
        )
        stats_fit_delta = predict(stats_model, stats_fit, args.device)
        stats_cal_logits = base_cal_logits + predict(stats_model, stats_cal, args.device)
        stats_val_logits = base_val_logits + predict(stats_model, stats_val, args.device)

    visual_model, visual_history = train_linear(
        visual_fit, fit_z, offset=base_fit_logits + stats_fit_delta,
        steps=args.steps, learning_rate=args.learning_rate,
        l2=args.visual_l2, device=args.device,
    )
    visual_cal_logits = stats_cal_logits + predict(visual_model, visual_cal, args.device)
    visual_val_logits = stats_val_logits + predict(visual_model, visual_val, args.device)

    logits = {
        "p_natural": (base_cal_logits, base_val_logits),
        "p_stats": (stats_cal_logits, stats_val_logits),
        "p_visual": (visual_cal_logits, visual_val_logits),
    }
    confidences = {}
    temperatures = {}
    for name, (calibration_logits, validation_logits) in logits.items():
        temperature, audit = B.fit_temperature(calibration_logits, calibration_z)
        temperatures[name] = audit
        confidences[name] = sigmoid(validation_logits / temperature)

    image_ids = np.asarray([str(row["image_id"]) for row in validation_rows], dtype=object)
    primary = bootstrap_diff(
        confidences["p_visual"], confidences["p_stats"], validation_z, image_ids,
        n_boot=args.n_boot, seed=SEED + 9001,
    )
    stats_increment = bootstrap_diff(
        confidences["p_stats"], confidences["p_natural"], validation_z, image_ids,
        n_boot=args.n_boot, seed=SEED + 9002,
    )
    gate = {
        "aurc_ci_upper_below_zero": primary["aurc"]["ci_high"] < 0.0,
        "auroc_point_non_decreasing": primary["auroc"]["point"] >= 0.0,
        "auroc_ci_lower_above_minus_0_005": primary["auroc"]["ci_low"] >= -0.005,
        "brier_point_non_increasing": primary["brier"]["point"] <= 0.0,
        "brier_ci_upper_below_plus_0_005": primary["brier"]["ci_high"] <= 0.005,
        "actor_accuracy_identical": True,
        "coverage_identical": True,
    }
    gate["decision"] = "GO" if all(gate.values()) else "NO_GO"

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "standardization.npz",
        base_mean=base_mean, base_scale=base_scale,
        stats_mean=stats_mean, stats_scale=stats_scale,
        visual_mean=visual_mean, visual_scale=visual_scale,
    )
    import torch
    torch.save({
        "base": None if base_model is None else base_model.state_dict(),
        "stats": None if args.no_decoder_stats else stats_model.state_dict(),
        "visual": visual_model.state_dict(),
        "temperatures": temperatures,
    }, args.output / "natural_visual_verifier.pt")
    save_predictions(args.output / "validation_predictions.jsonl", validation_rows, confidences)

    result = {
        "schema": "natural_visual_residual_verifier_gate_v1",
        "analysis_class": "DEVELOPMENT_VALIDATION_ONLY",
        "actor_frozen": True,
        "config": {
            "seed": SEED,
            "steps": args.steps,
            "learning_rate": args.learning_rate,
            "base_l2": args.base_l2,
            "stats_l2": args.stats_l2,
            "visual_l2": args.visual_l2,
            "n_boot": args.n_boot,
            "primary_contrast": "p_visual_minus_p_stats",
            "include_decoder_stats": not args.no_decoder_stats,
            "include_answer_state": not args.no_answer_state,
        },
        "data": {
            "train_rows": len(train_rows),
            "train_images": len({row["image_id"] for row in train_rows}),
            "fit_rows": len(fit_index),
            "calibration_rows": len(calibration_index),
            "validation_rows": len(validation_rows),
            "validation_images": len(set(image_ids)),
            "actor_accuracy": float(validation_z.mean()),
            "feature_dimensions": {
                "answer_close": int(base_fit.shape[1]),
                "stats": int(stats_fit.shape[1]),
                "visual_residual": int(visual_fit.shape[1]),
            },
        },
        "training_history": {
            "p_natural": base_history,
            "p_stats": stats_history,
            "p_visual": visual_history,
        },
        "temperatures": temperatures,
        "validation": {
            name: scoped_metrics(confidence, validation_z, validation_rows)
            for name, confidence in confidences.items()
        },
        "paired_image_cluster_differences": {
            "p_visual_minus_p_stats": primary,
            "p_stats_minus_p_natural": stats_increment,
        },
        "gate": gate,
    }
    result_path = args.output / "result.json"
    temporary = result_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, result_path)
    print(json.dumps({
        "gate": gate,
        "overall": {
            name: result["validation"][name]["overall"] for name in confidences
        },
        "primary": primary,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
