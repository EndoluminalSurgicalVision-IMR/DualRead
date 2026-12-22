#!/usr/bin/env python3
"""Cross-fitted text-only probes for verbalized-confidence headroom.

The primary protocol groups folds by image so that no image cluster crosses train/test while
allowing recurring question templates to express the question-prior signal under study.  A
stricter sensitivity protocol groups by exact normalized question, preventing template reuse.
TF-IDF is fit inside each fold.  No image pixels, image IDs, answers, gold labels, correctness,
or model hidden states are probe features.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline


SEED = 20260716
N_BOOT = 10_000


def normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    required = {"qa_id", "image_id", "question", "family", "c"}
    for i, row in enumerate(rows):
        missing = required - row.keys()
        if missing:
            raise ValueError(f"row {i} missing {sorted(missing)}")
        if not 0.0 <= float(row["c"]) <= 1.0:
            raise ValueError(f"row {i} confidence outside [0,1]")
    if len({row["qa_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate qa_id in prediction input")
    return rows


def make_tfidf_ridge() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), min_df=2, max_features=10_000,
            sublinear_tf=True, lowercase=True,
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=20_000,
            sublinear_tf=True, lowercase=True,
        )),
    ])
    # Fixed before observing probe results; lsqr is deterministic for the sparse design.
    return Pipeline([("features", features), ("ridge", Ridge(alpha=1.0, solver="lsqr"))])


def group_splits(groups: np.ndarray, n_splits: int, seed: int):
    unique = np.unique(groups)
    if len(unique) < n_splits:
        raise ValueError(f"need >= {n_splits} groups, got {len(unique)}")
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dummy = np.zeros(len(groups), dtype=np.float64)
    return list(splitter.split(dummy, groups=groups))


def crossfit_mean(y: np.ndarray, keys: np.ndarray, splits) -> tuple[np.ndarray, list[dict]]:
    pred = np.empty_like(y, dtype=np.float64)
    fold_stats = []
    for fold, (train, test) in enumerate(splits):
        sums, counts = defaultdict(float), defaultdict(int)
        for idx in train:
            sums[keys[idx]] += float(y[idx])
            counts[keys[idx]] += 1
        fallback = float(np.mean(y[train]))
        seen = 0
        for idx in test:
            key = keys[idx]
            if counts[key]:
                pred[idx] = sums[key] / counts[key]
                seen += 1
            else:
                pred[idx] = fallback
        fold_stats.append({
            "fold": fold,
            "n_train": len(train),
            "n_test": len(test),
            "test_key_seen_fraction": seen / len(test),
        })
    return pred, fold_stats


def crossfit_model(text: np.ndarray, y: np.ndarray, splits) -> tuple[np.ndarray, list[dict]]:
    pred = np.empty_like(y, dtype=np.float64)
    fold_stats = []
    base = make_tfidf_ridge()
    for fold, (train, test) in enumerate(splits):
        model = clone(base)
        model.fit(text[train].tolist(), y[train])
        raw = model.predict(text[test].tolist())
        pred[test] = np.clip(raw, 0.0, 1.0)
        fold_stats.append({"fold": fold, "n_train": len(train), "n_test": len(test)})
    return pred, fold_stats


def image_cluster_r2(y: np.ndarray, pred: np.ndarray, images: np.ndarray,
                     *, n_boot: int, seed: int) -> dict:
    point = float(r2_score(y, pred))
    unique = np.unique(images)
    by_image = {im: np.flatnonzero(images == im) for im in unique}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([by_image[im] for im in sampled])
        if float(np.var(y[idx])) == 0.0:
            continue
        vals.append(float(r2_score(y[idx], pred[idx])))
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "point": point,
        "ci": {
            "lo": float(np.percentile(arr, 2.5)) if len(arr) else None,
            "hi": float(np.percentile(arr, 97.5)) if len(arr) else None,
            "mean": float(np.mean(arr)) if len(arr) else None,
            "n": int(len(arr)),
        },
        "n_image_clusters": int(len(unique)),
    }


def summarize(y: np.ndarray, pred: np.ndarray, images: np.ndarray,
              *, n_boot: int, seed: int, folds: list[dict]) -> dict:
    return {
        "r2": image_cluster_r2(y, pred, images, n_boot=n_boot, seed=seed),
        "mae": float(mean_absolute_error(y, pred)),
        "auroc_for_high_confidence": float(roc_auc_score(y.astype(int), pred)),
        "prediction_min": float(np.min(pred)),
        "prediction_max": float(np.max(pred)),
        "folds": folds,
    }


def run(rows: list[dict], *, n_splits: int, n_boot: int, seed: int) -> dict:
    text = np.asarray([normalize_question(row["question"]) for row in rows], dtype=object)
    family = np.asarray([str(row["family"]) for row in rows], dtype=object)
    images = np.asarray([str(row["image_id"]) for row in rows], dtype=object)
    y = np.asarray([float(row["c"]) for row in rows], dtype=np.float64)

    protocols = {
        "image_grouped": images,
        "exact_question_grouped": text,
    }
    out = {}
    for protocol, groups in protocols.items():
        splits = group_splits(groups, n_splits, seed)
        qpred, qfolds = crossfit_mean(y, text, splits)
        fpred, ffolds = crossfit_mean(y, family, splits)
        tpred, tfolds = crossfit_model(text, y, splits)
        out[protocol] = {
            "group_identity": "image_id" if protocol == "image_grouped" else "normalized_question",
            "n_groups": int(len(np.unique(groups))),
            "exact_question_mean": summarize(
                y, qpred, images, n_boot=n_boot, seed=seed + 11, folds=qfolds),
            "family_mean": summarize(
                y, fpred, images, n_boot=n_boot, seed=seed + 23, folds=ffolds),
            "tfidf_ridge": summarize(
                y, tpred, images, n_boot=n_boot, seed=seed + 37, folds=tfolds),
        }

    return {
        "schema": "headroom_text_only_probe_v1",
        "analysis_class": "EXPLORATORY_VALIDATION_ONLY",
        "feature_contract": (
            "question text only; no pixels/image_id feature/answer/gold/correctness/hidden state"
        ),
        "primary": "image_grouped.tfidf_ridge.r2",
        "strict_sensitivity": "exact_question_grouped.tfidf_ridge.r2",
        "seed": seed,
        "n_splits": n_splits,
        "n_boot": n_boot,
        "n_rows": len(rows),
        "n_images": int(len(np.unique(images))),
        "n_exact_questions": int(len(np.unique(text))),
        "target": {
            "name": "RLCR verbalized confidence c",
            "mean": float(np.mean(y)),
            "std": float(np.std(y)),
            "support": sorted(float(v) for v in np.unique(y)),
        },
        "protocols": out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    report = run(load_rows(args.pred), n_splits=args.n_splits, n_boot=args.n_boot, seed=args.seed)
    report["prediction_source"] = str(args.pred.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
