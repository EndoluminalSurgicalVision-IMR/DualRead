#!/usr/bin/env python3
"""Train and evaluate frozen-actor confidence heads from extracted features."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from scripts import headroom_text_probe as TP  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402


SEED = 20260717


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def load_dataset(root: Path, name: str) -> tuple[np.ndarray, list[dict]]:
    directory = root / name
    if (directory / "source.jsonl").exists():
        sources = [directory]
    else:
        sources = sorted(path for path in directory.glob("shard_*_of_*") if (path / "source.jsonl").exists())
        if not sources:
            raise ValueError(f"no complete dataset or shards found: {directory}")
    rows = [row for source in sources for row in read_jsonl(source / "source.jsonl")]
    expected = [row["key"] for row in rows]
    feature_by_key: dict[str, np.ndarray] = {}
    chunk_paths = [path for source in sources for path in sorted(source.glob("chunk_*.npz"))]
    for path in chunk_paths:
        with np.load(path) as payload:
            x = payload["x"].astype(np.float32)
            keys = payload["keys"].astype(str).tolist()
        if len(x) != len(keys):
            raise ValueError(f"feature/key length mismatch: {path}")
        for key, feature in zip(keys, x):
            if key in feature_by_key:
                raise ValueError(f"duplicate feature key {key!r} in {name}")
            feature_by_key[key] = feature
    missing = [key for key in expected if key not in feature_by_key]
    extra = sorted(set(feature_by_key) - set(expected))
    if missing or extra:
        raise ValueError(f"incomplete {name}: missing={missing[:5]} extra={extra[:5]}")
    return np.stack([feature_by_key[key] for key in expected]), rows


def pair_arrays(x: np.ndarray, rows: list[dict], pair_key: str) -> tuple[np.ndarray, np.ndarray]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row[pair_key])].append(index)
    positive, negative = [], []
    for identity in sorted(groups):
        indices = groups[identity]
        if len(indices) != 2 or sorted(int(rows[i]["z"]) for i in indices) != [0, 1]:
            raise ValueError(f"invalid pair group {identity}")
        positive.append(next(i for i in indices if int(rows[i]["z"]) == 1))
        negative.append(next(i for i in indices if int(rows[i]["z"]) == 0))
    return x[np.asarray(positive)], x[np.asarray(negative)]


def standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-5] = 1.0
    return mean, scale


def transform(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((x - mean) / scale).astype(np.float32)


def make_head(kind: str, dimension: int):
    import torch.nn as nn
    if kind == "linear":
        return nn.Linear(dimension, 1)
    if kind == "mlp128":
        return nn.Sequential(nn.Linear(dimension, 128), nn.SiLU(), nn.Linear(128, 1))
    raise ValueError(kind)


def train_head(
    kind: str,
    x_point: np.ndarray,
    z_point: np.ndarray,
    x_positive: np.ndarray,
    x_negative: np.ndarray,
    *,
    pair_lambda: float,
    margin: float,
    epochs: int,
    learning_rate: float,
    l2: float,
    device: str,
) -> tuple[object, list[dict]]:
    import torch

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    model = make_head(kind, x_point.shape[1]).to(device)
    # Linear heads use the same zero start. MLPs use the same seeded non-zero
    # initialization; a fully zeroed two-layer network would block first-layer gradients.
    if kind == "linear":
        for parameter in model.parameters():
            torch.nn.init.zeros_(parameter)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    xp = torch.from_numpy(x_point).to(device)
    zp = torch.from_numpy(z_point.astype(np.float32)).to(device)
    x_pos = torch.from_numpy(x_positive).to(device)
    x_neg = torch.from_numpy(x_negative).to(device)
    history = []
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        c = torch.sigmoid(model(xp).squeeze(-1))
        brier = torch.mean((c - zp) ** 2)
        if pair_lambda:
            c_pos = torch.sigmoid(model(x_pos).squeeze(-1))
            c_neg = torch.sigmoid(model(x_neg).squeeze(-1))
            pair = torch.mean(torch.relu(margin - (c_pos - c_neg)) ** 2)
        else:
            pair = torch.zeros((), device=device)
        penalty = sum(torch.mean(parameter ** 2) for parameter in model.parameters())
        loss = brier + pair_lambda * pair + l2 * penalty
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            history.append({
                "epoch": epoch,
                "loss": float(loss.detach().cpu()),
                "brier": float(brier.detach().cpu()),
                "pair": float(pair.detach().cpu()),
                "l2": float(penalty.detach().cpu()),
            })
    return model.eval(), history


def predict(model, x: np.ndarray, device: str) -> np.ndarray:
    import torch
    with torch.inference_mode():
        values = torch.sigmoid(
            model(torch.from_numpy(x).to(device)).squeeze(-1)
        ).float().cpu().numpy()
    return values.astype(np.float64)


def auroc(c: np.ndarray, z: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(z, c))


def ece(c: np.ndarray, z: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.minimum(np.digitize(c, edges[1:-1], right=False), bins - 1)
    total = 0.0
    for index in range(bins):
        mask = assignments == index
        if np.any(mask):
            total += float(mask.mean()) * abs(float(c[mask].mean()) - float(z[mask].mean()))
    return total


def point_metrics(c: np.ndarray, z: np.ndarray) -> dict:
    return {
        "n": int(len(z)),
        "accuracy_actor_frozen": float(z.mean()),
        "brier": float(np.mean((c - z) ** 2)),
        "auroc": auroc(c, z),
        "aurc": float(M.aurc(c, z)),
        "ece15_equal_width": ece(c, z, 15),
        "confidence_mean": float(c.mean()),
        "confidence_std": float(c.std()),
        "confidence_min": float(c.min()),
        "confidence_max": float(c.max()),
    }


def fixed_edges(c: np.ndarray, rows: list[dict]) -> list[dict]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row["edge_id"])].append(index)
    edges = []
    for edge_id in sorted(groups):
        indices = groups[edge_id]
        correct = next(i for i in indices if int(rows[i]["z"]) == 1)
        wrong = next(i for i in indices if int(rows[i]["z"]) == 0)
        gap = float(c[correct] - c[wrong])
        score = 1.0 if gap > 0 else (0.5 if gap == 0 else 0.0)
        edges.append({
            "edge_id": edge_id,
            "image_i": rows[indices[0]]["image_id"],
            "image_j": rows[indices[1]]["image_id"],
            "family": rows[indices[0]]["family"],
            "answer_type": rows[indices[0]]["answer_type"],
            "pc": score,
            "gap": gap,
        })
    return edges


def fixed_metrics(edges: list[dict]) -> dict:
    def subset(answer_type: str) -> list[dict]:
        return [edge for edge in edges if edge["answer_type"] == answer_type]

    def values(selected: list[dict]) -> dict:
        if not selected:
            return {"n": 0, "pc": None, "gap": None}
        return {
            "n": len(selected),
            "pc": float(np.mean([edge["pc"] for edge in selected])),
            "gap": float(np.mean([edge["gap"] for edge in selected])),
        }

    return {
        "overall": values(edges),
        "open": values(subset("open")),
        "closed": values(subset("closed")),
        "unique_images": len({image for edge in edges for image in (edge["image_i"], edge["image_j"])}),
        "tie_rate": float(np.mean([edge["pc"] == 0.5 for edge in edges])),
    }


def summarize_boot(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "lo": float(np.quantile(array, 0.025)),
        "hi": float(np.quantile(array, 0.975)),
        "valid_replicates": int(len(array)),
    }


def bootstrap_fixed(pair: list[dict], point: list[dict], n_boot: int) -> dict:
    if [edge["edge_id"] for edge in pair] != [edge["edge_id"] for edge in point]:
        raise ValueError("fixed edge sets are not aligned")
    images = sorted({image for edge in pair for image in (edge["image_i"], edge["image_j"])})
    position = {image: index for index, image in enumerate(images)}
    rng = np.random.default_rng(SEED + 101)
    pc_values, gap_values = [], []
    pc_delta = np.asarray([a["pc"] - b["pc"] for a, b in zip(pair, point)])
    gap_delta = np.asarray([a["gap"] - b["gap"] for a, b in zip(pair, point)])
    for _ in range(n_boot):
        multiplicity = np.bincount(
            rng.integers(0, len(images), len(images)), minlength=len(images)
        )
        weights = np.asarray([
            multiplicity[position[edge["image_i"]]] * multiplicity[position[edge["image_j"]]]
            for edge in pair
        ], dtype=np.float64)
        if weights.sum() == 0:
            continue
        pc_values.append(float(np.sum(weights * pc_delta) / weights.sum()))
        gap_values.append(float(np.sum(weights * gap_delta) / weights.sum()))
    return {"pc_diff": summarize_boot(pc_values), "gap_diff": summarize_boot(gap_values)}


def bootstrap_pointwise(
    pair_c: np.ndarray,
    point_c: np.ndarray,
    z: np.ndarray,
    images: np.ndarray,
    n_boot: int,
) -> dict:
    unique = np.unique(images)
    by_image = {image: np.flatnonzero(images == image) for image in unique}
    rng = np.random.default_rng(SEED + 211)
    brier_values, aurc_values = [], []
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([by_image[image] for image in sampled])
        brier_values.append(float(
            np.mean((pair_c[indices] - z[indices]) ** 2)
            - np.mean((point_c[indices] - z[indices]) ** 2)
        ))
        aurc_values.append(float(M.aurc(pair_c[indices], z[indices]) - M.aurc(point_c[indices], z[indices])))
    return {"brier_diff": summarize_boot(brier_values), "aurc_diff": summarize_boot(aurc_values)}


def text_probe(c: np.ndarray, rows: list[dict], n_boot: int) -> dict:
    text = np.asarray([TP.normalize_question(row["question"]) for row in rows], dtype=object)
    images = np.asarray([str(row["image_id"]) for row in rows], dtype=object)
    protocols = {
        "image_grouped": images,
        "exact_question_grouped": text,
    }
    output = {}
    for offset, (name, groups) in enumerate(protocols.items()):
        splits = TP.group_splits(groups, 5, SEED)
        prediction, folds = TP.crossfit_model(text, c, splits)
        output[name] = {
            "r2": TP.image_cluster_r2(
                c, prediction, images, n_boot=n_boot, seed=SEED + 307 + offset
            ),
            "mae": float(np.mean(np.abs(c - prediction))),
            "folds": folds,
        }
    return output


def save_predictions(path: Path, c: np.ndarray, rows: list[dict], head: str) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for value, row in zip(c, rows):
            record = {
                "qa_id": row["qa_id"],
                "image_id": row["image_id"],
                "question": row["question"],
                "family": row["family"],
                "answer_type": row["answer_type"],
                "z": int(row["z"]),
                "c": float(value),
                "confidence_source": head,
            }
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--learning-rate", type=float, default=0.03)
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--pair-lambda", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=0.20)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--probe-n-boot", type=int, default=10_000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--architectures", nargs="+", choices=("linear", "mlp128"), default=("linear", "mlp128"))
    args = ap.parse_args()

    datasets = {
        name: load_dataset(args.features, name)
        for name in ("train_pointwise", "train_pair", "val_pointwise", "fixed_e0")
    }
    train_point_x, train_point_rows = datasets["train_pointwise"]
    train_pair_x, train_pair_rows = datasets["train_pair"]
    val_x, val_rows = datasets["val_pointwise"]
    fixed_x, fixed_rows = datasets["fixed_e0"]
    if len({x.shape[1] for x, _ in datasets.values()}) != 1:
        raise ValueError("hidden dimensions differ across datasets")

    # Same exposure: candidate endpoint Brier labels are present for both objectives.
    brier_x = np.concatenate([train_point_x, train_pair_x], axis=0)
    brier_z = np.asarray(
        [row["z"] for row in train_point_rows] + [row["z"] for row in train_pair_rows],
        dtype=np.float32,
    )
    pair_positive, pair_negative = pair_arrays(train_pair_x, train_pair_rows, "pair_id")
    mean, scale = standardize_fit(brier_x)
    brier_x = transform(brier_x, mean, scale)
    pair_positive = transform(pair_positive, mean, scale)
    pair_negative = transform(pair_negative, mean, scale)
    val_x = transform(val_x, mean, scale)
    fixed_x = transform(fixed_x, mean, scale)

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "feature_standardization.npz", mean=mean, scale=scale)
    result = {
        "schema": "frozen_actor_confidence_head_pilot_v1",
        "analysis_class": "EXPLORATORY_VALIDATION_ONLY",
        "seed": SEED,
        "actor_frozen": True,
        "accuracy_invariant": True,
        "same_pointwise_exposure": True,
        "config": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "l2": args.l2,
            "pair_lambda": args.pair_lambda,
            "margin": args.margin,
            "n_boot": args.n_boot,
            "probe_n_boot": args.probe_n_boot,
            "architectures": args.architectures,
        },
        "data": {
            "ordinary_pointwise_rows": len(train_point_rows),
            "candidate_endpoint_brier_rows": len(train_pair_rows),
            "natural_training_pairs": len(pair_positive),
            "validation_rows": len(val_rows),
            "fixed_e0_edges": len(fixed_rows) // 2,
            "hidden_dimension": int(brier_x.shape[1]),
        },
        "architectures": {},
    }

    import torch
    for architecture in args.architectures:
        architecture_result = {"heads": {}}
        predictions, edge_results = {}, {}
        for objective, pair_lambda in (("pointwise", 0.0), ("pointwise_pair", args.pair_lambda)):
            model, history = train_head(
                architecture, brier_x, brier_z, pair_positive, pair_negative,
                pair_lambda=pair_lambda, margin=args.margin, epochs=args.epochs,
                learning_rate=args.learning_rate, l2=args.l2, device=args.device,
            )
            val_c = predict(model, val_x, args.device)
            fixed_c = predict(model, fixed_x, args.device)
            predictions[objective] = val_c
            edge_results[objective] = fixed_edges(fixed_c, fixed_rows)
            checkpoint = {
                "architecture": architecture,
                "objective": objective,
                "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "hidden_dimension": int(brier_x.shape[1]),
            }
            torch.save(checkpoint, args.output / f"{architecture}__{objective}.pt")
            save_predictions(
                args.output / f"{architecture}__{objective}__validation.jsonl",
                val_c, val_rows, f"{architecture}:{objective}",
            )
            architecture_result["heads"][objective] = {
                "training_history": history,
                "validation": point_metrics(val_c, np.asarray([row["z"] for row in val_rows])),
                "fixed_e0": fixed_metrics(edge_results[objective]),
                "text_only_probe": text_probe(val_c, val_rows, args.probe_n_boot),
            }

        z_val = np.asarray([row["z"] for row in val_rows], dtype=np.int64)
        images = np.asarray([row["image_id"] for row in val_rows], dtype=object)
        pair_metrics = architecture_result["heads"]["pointwise_pair"]
        point_metrics_result = architecture_result["heads"]["pointwise"]
        comparison = {
            "point_estimates": {
                "pc_diff": (
                    pair_metrics["fixed_e0"]["overall"]["pc"]
                    - point_metrics_result["fixed_e0"]["overall"]["pc"]
                ),
                "gap_diff": (
                    pair_metrics["fixed_e0"]["overall"]["gap"]
                    - point_metrics_result["fixed_e0"]["overall"]["gap"]
                ),
                "brier_diff": (
                    pair_metrics["validation"]["brier"]
                    - point_metrics_result["validation"]["brier"]
                ),
                "aurc_diff": (
                    pair_metrics["validation"]["aurc"]
                    - point_metrics_result["validation"]["aurc"]
                ),
                "image_grouped_text_r2_diff": (
                    pair_metrics["text_only_probe"]["image_grouped"]["r2"]["point"]
                    - point_metrics_result["text_only_probe"]["image_grouped"]["r2"]["point"]
                ),
            },
            "fixed_e0_image_node_bootstrap": bootstrap_fixed(
                edge_results["pointwise_pair"], edge_results["pointwise"], args.n_boot
            ),
            "validation_image_cluster_bootstrap": bootstrap_pointwise(
                predictions["pointwise_pair"], predictions["pointwise"], z_val, images, args.n_boot
            ),
        }
        if architecture == "linear":
            estimates = comparison["point_estimates"]
            fixed_boot = comparison["fixed_e0_image_node_bootstrap"]
            comparison["frozen_gate"] = {
                "pc_positive_and_ci_excludes_zero": bool(
                    estimates["pc_diff"] > 0 and fixed_boot["pc_diff"]["lo"] > 0
                ),
                "gap_positive_and_ci_excludes_zero": bool(
                    estimates["gap_diff"] > 0 and fixed_boot["gap_diff"]["lo"] > 0
                ),
                "brier_not_worse_by_0p01": bool(estimates["brier_diff"] <= 0.01),
                "aurc_not_worse_by_0p01": bool(estimates["aurc_diff"] <= 0.01),
                "accuracy_identical": True,
            }
            comparison["frozen_gate"]["pass"] = all(comparison["frozen_gate"].values())
        architecture_result["comparison_pair_minus_pointwise"] = comparison
        result["architectures"][architecture] = architecture_result

    output_path = args.output / "result.json"
    tmp = output_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, output_path)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
