#!/usr/bin/env python3
"""Final frozen bidirectional confidence-head gate on a frozen RLVR actor.

All objectives see identical pointwise BCE rows. The only difference is no pair
loss, matched conditional-logistic loss, or a deterministic within-stratum random
conditional-logistic control. Validation uses the fixed dense natural-pair graph.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from scripts import train_eval_confidence_heads as H  # noqa: E402

SEED = 20260717
# Opaque frozen salt for the image-level fit/calibration split.  Its literal value is
# load-bearing: changing it repartitions the calibration images and moves every number.
SPLIT_SALT = "merit-cal-v1"


def is_calibration_image(image_id: str) -> bool:
    digest = hashlib.sha256(f"{SPLIT_SALT}|{image_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 5 == 0


def comparison_groups(x: np.ndarray, rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[str(row["comparison_id"])].append(index)
    output = []
    for identity in sorted(grouped):
        indices = grouped[identity]
        if len(indices) != 2 or sorted(int(rows[i]["z"]) for i in indices) != [0, 1]:
            raise ValueError(f"invalid comparison {identity}")
        positive = next(i for i in indices if int(rows[i]["z"]) == 1)
        negative = next(i for i in indices if int(rows[i]["z"]) == 0)
        output.append({
            "comparison_id": identity,
            "positive_index": positive,
            "negative_index": negative,
            "image_i": rows[indices[0]]["image_id"],
            "image_j": rows[indices[1]]["image_id"],
            "edge_id": rows[indices[0]].get("edge_id", rows[indices[0]].get("pair_id")),
            "family": rows[indices[0]]["family"],
            "answer_type": rows[indices[0]]["answer_type"],
            "candidate_side": rows[indices[0]]["candidate_side"],
            "positive_x": x[positive],
            "negative_x": x[negative],
        })
    return output


def split_comparisons(comparisons: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    fit, calibration, cross = [], [], []
    for comparison in comparisons:
        flags = [
            is_calibration_image(comparison["image_i"]),
            is_calibration_image(comparison["image_j"]),
        ]
        if all(flags):
            calibration.append(comparison)
        elif not any(flags):
            fit.append(comparison)
        else:
            cross.append(comparison)
    return fit, calibration, cross


def matched_arrays(comparisons: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.stack([comparison["positive_x"] for comparison in comparisons]),
        np.stack([comparison["negative_x"] for comparison in comparisons]),
    )


def random_arrays(comparisons: list[dict]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Use every endpoint once, permuting negatives within family/answer-type strata."""
    positive = np.stack([comparison["positive_x"] for comparison in comparisons])
    negative = np.stack([comparison["negative_x"] for comparison in comparisons])
    strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, comparison in enumerate(comparisons):
        strata[(comparison["family"], comparison["answer_type"])].append(index)
    permutation = np.arange(len(comparisons))
    singleton = []
    for stratum, indices in sorted(strata.items()):
        if len(indices) == 1:
            singleton.extend(indices)
            continue
        permutation[np.asarray(indices)] = np.roll(np.asarray(indices), 1)
    if singleton:
        # Deterministic global derangement only for singleton strata; report it explicitly.
        indices = np.asarray(singleton)
        if len(indices) == 1:
            raise ValueError("cannot derange the sole singleton random-control comparison")
        permutation[indices] = np.roll(indices, 1)
    fixed_points = int(np.sum(permutation == np.arange(len(permutation))))
    if fixed_points:
        raise ValueError(f"random control contains {fixed_points} fixed points")
    return positive, negative[permutation], {
        "strata": len(strata),
        "singleton_strata_comparisons": len(singleton),
        "fixed_points": fixed_points,
        "negative_endpoint_usage_min": int(np.bincount(permutation, minlength=len(permutation)).min()),
        "negative_endpoint_usage_max": int(np.bincount(permutation, minlength=len(permutation)).max()),
        "rule": "cyclic negative permutation within (family, answer_type); singleton strata pooled",
    }


def make_head(kind: str, dimension: int):
    return H.make_head(kind, dimension)


def train_head(
    kind: str,
    x_bce: np.ndarray,
    z_bce: np.ndarray,
    x_positive: np.ndarray,
    x_negative: np.ndarray,
    *,
    pair_lambda: float,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    device: str,
) -> tuple[object, list[dict]]:
    import torch

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = make_head(kind, x_bce.shape[1]).to(device)
    if kind == "linear":
        for parameter in model.parameters():
            torch.nn.init.zeros_(parameter)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    xb = torch.from_numpy(x_bce).to(device)
    zb = torch.from_numpy(z_bce.astype(np.float32)).to(device)
    xp = torch.from_numpy(x_positive).to(device)
    xn = torch.from_numpy(x_negative).to(device)
    bce_fn = torch.nn.BCEWithLogitsLoss()
    history = []
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb).squeeze(-1)
        bce = bce_fn(logits, zb)
        if pair_lambda:
            positive_logits = model(xp).squeeze(-1)
            negative_logits = model(xn).squeeze(-1)
            conditional = torch.nn.functional.softplus(
                -(positive_logits - negative_logits)
            ).mean()
        else:
            conditional = torch.zeros((), device=device)
        loss = bce + pair_lambda * conditional
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            history.append({
                "epoch": epoch,
                "loss": float(loss.detach().cpu()),
                "bce": float(bce.detach().cpu()),
                "conditional_logistic": float(conditional.detach().cpu()),
            })
    return model.eval(), history


def logits(model, x: np.ndarray, device: str) -> np.ndarray:
    import torch
    with torch.inference_mode():
        values = model(torch.from_numpy(x).to(device)).squeeze(-1).float().cpu().numpy()
    return values.astype(np.float64)


def fit_temperature(calibration_logits: np.ndarray, z: np.ndarray) -> tuple[float, dict]:
    from scipy.optimize import minimize_scalar

    def objective(log_temperature: float) -> float:
        temperature = float(np.exp(log_temperature))
        scaled = calibration_logits / temperature
        # Stable binary cross entropy from logits.
        return float(np.mean(np.maximum(scaled, 0) - scaled * z + np.log1p(np.exp(-np.abs(scaled)))))

    result = minimize_scalar(objective, bounds=(-4.0, 4.0), method="bounded")
    if not result.success:
        raise RuntimeError(f"temperature fitting failed: {result.message}")
    temperature = float(np.exp(result.x))
    return temperature, {
        "temperature": temperature,
        "calibration_bce_before": objective(0.0),
        "calibration_bce_after": float(result.fun),
        "n": int(len(z)),
        "optimizer": "bounded scalar minimization over log(T) in [-4,4]",
    }


def sigmoid(values: np.ndarray) -> np.ndarray:
    positive = values >= 0
    output = np.empty_like(values, dtype=np.float64)
    output[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    output[~positive] = exp_values / (1.0 + exp_values)
    return output


def dense_edges(c: np.ndarray, rows: list[dict]) -> list[dict]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row["comparison_id"])].append(index)
    output = []
    for identity in sorted(groups):
        indices = groups[identity]
        correct = next(index for index in indices if int(rows[index]["z"]) == 1)
        wrong = next(index for index in indices if int(rows[index]["z"]) == 0)
        gap = float(c[correct] - c[wrong])
        output.append({
            "comparison_id": identity,
            "edge_id": rows[indices[0]]["edge_id"],
            "image_i": rows[indices[0]]["image_id"],
            "image_j": rows[indices[1]]["image_id"],
            "family": rows[indices[0]]["family"],
            "answer_type": rows[indices[0]]["answer_type"],
            "candidate_side": rows[indices[0]]["candidate_side"],
            "pc": 1.0 if gap > 0 else (0.5 if gap == 0 else 0.0),
            "gap": gap,
        })
    return output


def dense_metrics(edges: list[dict]) -> dict:
    def summarize(selected: list[dict]) -> dict:
        return {
            "n": len(selected),
            "pc": float(np.mean([edge["pc"] for edge in selected])),
            "gap": float(np.mean([edge["gap"] for edge in selected])),
            "tie_rate": float(np.mean([edge["pc"] == 0.5 for edge in selected])),
        }
    return {
        "overall": summarize(edges),
        "open": summarize([edge for edge in edges if edge["answer_type"] == "open"]),
        "closed": summarize([edge for edge in edges if edge["answer_type"] == "closed"]),
        "candidate_i": summarize([edge for edge in edges if edge["candidate_side"] == "i"]),
        "candidate_j": summarize([edge for edge in edges if edge["candidate_side"] == "j"]),
        "unique_graph_edges": len({edge["edge_id"] for edge in edges}),
        "unique_images": len({image for edge in edges for image in (edge["image_i"], edge["image_j"])}),
    }


def bootstrap_dense(a: list[dict], b: list[dict], n_boot: int, seed: int) -> dict:
    if [edge["comparison_id"] for edge in a] != [edge["comparison_id"] for edge in b]:
        raise ValueError("dense comparison sets are not aligned")
    images = sorted({image for edge in a for image in (edge["image_i"], edge["image_j"])})
    position = {image: index for index, image in enumerate(images)}
    pc_delta = np.asarray([x["pc"] - y["pc"] for x, y in zip(a, b)])
    gap_delta = np.asarray([x["gap"] - y["gap"] for x, y in zip(a, b)])
    rng = np.random.default_rng(seed)
    pc_values, gap_values = [], []
    for _ in range(n_boot):
        multiplicity = np.bincount(
            rng.integers(0, len(images), len(images)), minlength=len(images)
        )
        weights = np.asarray([
            multiplicity[position[edge["image_i"]]] * multiplicity[position[edge["image_j"]]]
            for edge in a
        ], dtype=np.float64)
        if weights.sum() == 0:
            continue
        pc_values.append(float(np.sum(weights * pc_delta) / weights.sum()))
        gap_values.append(float(np.sum(weights * gap_delta) / weights.sum()))
    return {"pc_diff": H.summarize_boot(pc_values), "gap_diff": H.summarize_boot(gap_values)}


def distribution_health(c: np.ndarray) -> dict:
    rounded = np.round(c, 4)
    return {
        "unique_rounded_4dp": int(len(np.unique(rounded))),
        "endpoint_mass_0p01": float(np.mean((c <= 0.01) | (c >= 0.99))),
        "min": float(c.min()),
        "max": float(c.max()),
        "mean": float(c.mean()),
        "std": float(c.std()),
    }


def save_validation(path: Path, rows: list[dict], c: np.ndarray, objective: str) -> None:
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for row, value in zip(rows, c):
            out = {key: row[key] for key in (
                "qa_id", "image_id", "question", "family", "answer_type", "z"
            )}
            out.update({"c": float(value), "objective": objective})
            handle.write(json.dumps(out, ensure_ascii=True) + "\n")
    os.replace(temp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--point-features", type=Path, required=True)
    ap.add_argument("--pair-features", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--learning-rate", type=float, default=0.001)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--pair-lambda", type=float, default=1.0)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--probe-n-boot", type=int, default=2_000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--architectures", nargs="+", choices=("linear", "mlp128"), default=("linear", "mlp128"))
    args = ap.parse_args()

    train_point_x, train_point_rows = H.load_dataset(args.point_features, "train_pointwise")
    val_point_x, val_point_rows = H.load_dataset(args.point_features, "val_pointwise")
    train_pair_x, train_pair_rows = H.load_dataset(args.pair_features, "train_pair_bidir")
    val_pair_x, val_pair_rows = H.load_dataset(args.pair_features, "val_pair_bidir")
    train_comparisons = comparison_groups(train_pair_x, train_pair_rows)
    fit_comparisons, calibration_comparisons, cross_comparisons = split_comparisons(train_comparisons)

    point_fit = np.asarray([not is_calibration_image(row["image_id"]) for row in train_point_rows])
    point_cal = ~point_fit
    fit_pair_keys = {comparison["comparison_id"] for comparison in fit_comparisons}
    cal_pair_keys = {comparison["comparison_id"] for comparison in calibration_comparisons}
    pair_fit = np.asarray([row["comparison_id"] in fit_pair_keys for row in train_pair_rows])
    pair_cal = np.asarray([row["comparison_id"] in cal_pair_keys for row in train_pair_rows])
    x_fit = np.concatenate([train_point_x[point_fit], train_pair_x[pair_fit]])
    z_fit = np.asarray(
        [row["z"] for row, keep in zip(train_point_rows, point_fit) if keep]
        + [row["z"] for row, keep in zip(train_pair_rows, pair_fit) if keep],
        dtype=np.float32,
    )
    x_cal = np.concatenate([train_point_x[point_cal], train_pair_x[pair_cal]])
    z_cal = np.asarray(
        [row["z"] for row, keep in zip(train_point_rows, point_cal) if keep]
        + [row["z"] for row, keep in zip(train_pair_rows, pair_cal) if keep],
        dtype=np.float64,
    )
    mean, scale = H.standardize_fit(x_fit)
    x_fit = H.transform(x_fit, mean, scale)
    x_cal = H.transform(x_cal, mean, scale)
    val_point_x = H.transform(val_point_x, mean, scale)
    val_pair_x = H.transform(val_pair_x, mean, scale)
    matched_positive, matched_negative = matched_arrays(fit_comparisons)
    matched_positive = H.transform(matched_positive, mean, scale)
    matched_negative = H.transform(matched_negative, mean, scale)
    random_positive, random_negative, random_audit = random_arrays(fit_comparisons)
    random_positive = H.transform(random_positive, mean, scale)
    random_negative = H.transform(random_negative, mean, scale)

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "feature_standardization.npz", mean=mean, scale=scale)
    result = {
        "schema": "bidirectional_gate_v1",
        "analysis_class": "FROZEN_VALIDATION_GATE",
        "seed": SEED,
        "actor_frozen": True,
        "same_endpoint_bce_exposure": True,
        "config": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "pair_lambda": args.pair_lambda,
            "n_boot": args.n_boot,
            "probe_n_boot": args.probe_n_boot,
            "architectures": args.architectures,
            "temperature_split_salt": SPLIT_SALT,
        },
        "data": {
            "head_fit_rows": len(x_fit),
            "temperature_calibration_rows": len(x_cal),
            "ordinary_fit_rows": int(point_fit.sum()),
            "ordinary_calibration_rows": int(point_cal.sum()),
            "matched_fit_comparisons": len(fit_comparisons),
            "matched_calibration_comparisons": len(calibration_comparisons),
            "cross_split_comparisons_excluded": len(cross_comparisons),
            "validation_pointwise_rows": len(val_point_rows),
            "validation_dense_comparisons": len(val_pair_rows) // 2,
            "validation_graph_edges": len({row["edge_id"] for row in val_pair_rows}),
            "random_control": random_audit,
        },
        "architectures": {},
    }

    import torch
    objectives = {
        "pointwise": (0.0, matched_positive, matched_negative),
        "matched": (args.pair_lambda, matched_positive, matched_negative),
        "random": (args.pair_lambda, random_positive, random_negative),
    }
    z_val = np.asarray([row["z"] for row in val_point_rows], dtype=np.int64)
    images_val = np.asarray([row["image_id"] for row in val_point_rows], dtype=object)
    for architecture in args.architectures:
        architecture_result = {"heads": {}}
        val_predictions, dense_results = {}, {}
        for objective, (pair_lambda, positive, negative) in objectives.items():
            model, history = train_head(
                architecture, x_fit, z_fit, positive, negative,
                pair_lambda=pair_lambda, epochs=args.epochs,
                learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                device=args.device,
            )
            cal_logits = logits(model, x_cal, args.device)
            temperature, temperature_audit = fit_temperature(cal_logits, z_cal)
            point_c = sigmoid(logits(model, val_point_x, args.device) / temperature)
            pair_c = sigmoid(logits(model, val_pair_x, args.device) / temperature)
            val_predictions[objective] = point_c
            dense_results[objective] = dense_edges(pair_c, val_pair_rows)
            torch.save({
                "architecture": architecture,
                "objective": objective,
                "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "temperature": temperature,
            }, args.output / f"{architecture}__{objective}.pt")
            save_validation(
                args.output / f"{architecture}__{objective}__validation.jsonl",
                val_point_rows, point_c, objective,
            )
            architecture_result["heads"][objective] = {
                "training_history": history,
                "temperature": temperature_audit,
                "validation": H.point_metrics(point_c, z_val),
                "validation_distribution": distribution_health(point_c),
                "dense_matched_validation": dense_metrics(dense_results[objective]),
                "text_only_probe": H.text_probe(point_c, val_point_rows, args.probe_n_boot),
            }

        comparisons = {}
        for left, right in (
            ("matched", "pointwise"), ("random", "pointwise"), ("matched", "random")
        ):
            left_head = architecture_result["heads"][left]
            right_head = architecture_result["heads"][right]
            left_dense = left_head["dense_matched_validation"]["overall"]
            right_dense = right_head["dense_matched_validation"]["overall"]
            comparisons[f"{left}_minus_{right}"] = {
                "point_estimates": {
                    "pc_diff": left_dense["pc"] - right_dense["pc"],
                    "gap_diff": left_dense["gap"] - right_dense["gap"],
                    "brier_diff": left_head["validation"]["brier"] - right_head["validation"]["brier"],
                    "aurc_diff": left_head["validation"]["aurc"] - right_head["validation"]["aurc"],
                },
                "dense_image_node_bootstrap": bootstrap_dense(
                    dense_results[left], dense_results[right], args.n_boot,
                    SEED + 1009 + len(comparisons),
                ),
                "pointwise_image_cluster_bootstrap": H.bootstrap_pointwise(
                    val_predictions[left], val_predictions[right], z_val, images_val, args.n_boot
                ),
            }
        architecture_result["comparisons"] = comparisons
        if architecture == "linear":
            primary = comparisons["matched_minus_pointwise"]
            versus_random = comparisons["matched_minus_random"]
            open_diff = (
                architecture_result["heads"]["matched"]["dense_matched_validation"]["open"]["pc"]
                - architecture_result["heads"]["pointwise"]["dense_matched_validation"]["open"]["pc"]
            )
            gate = {
                "matched_pc_ci_lower_gt_zero": primary["dense_image_node_bootstrap"]["pc_diff"]["lo"] > 0,
                "matched_gap_ci_lower_gt_zero": primary["dense_image_node_bootstrap"]["gap_diff"]["lo"] > 0,
                "matched_pc_better_than_random_ci_lower_gt_zero": versus_random["dense_image_node_bootstrap"]["pc_diff"]["lo"] > 0,
                "matched_gap_better_than_random_ci_lower_gt_zero": versus_random["dense_image_node_bootstrap"]["gap_diff"]["lo"] > 0,
                "brier_not_worse_by_0p01": primary["point_estimates"]["brier_diff"] <= 0.01,
                "aurc_not_worse_by_0p01": primary["point_estimates"]["aurc_diff"] <= 0.01,
                "open_pc_direction_positive": open_diff > 0,
                "actor_accuracy_identical": True,
            }
            gate["pass"] = all(gate.values())
            architecture_result["frozen_gate"] = gate
        result["architectures"][architecture] = architecture_result

    path = args.output / "result.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
