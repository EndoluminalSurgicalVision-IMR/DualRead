#!/usr/bin/env python3
"""Audit and finalize the cached three-seed Qwen hard-negative CCG experiment.

The script performs no actor inference and no fitting.  It:
1. verifies that each counterfactual is a same-question, different-image,
   different-gold natural SLAKE case;
2. repairs the stale ``image_sha256`` metadata field while proving that no
   inference-relevant field changed;
3. scores the already-cached prompt states with each frozen PIK head;
4. applies the frozen equal-logit DualRead fusion; and
5. reports image-cluster bootstrap CIs and cross-seed mean/sample standard
   deviation for VRS, VBR, CCG, and paired DualRead-minus-token CCG.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(EXP))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sigmoid(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, np.float64)
    return np.where(value >= 0, 1.0 / (1.0 + np.exp(-value)), np.exp(value) / (1.0 + np.exp(value)))


def logit(value: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    value = np.clip(np.asarray(value, np.float64), epsilon, 1.0 - epsilon)
    return np.log(value) - np.log1p(-value)


def comparison(real: np.ndarray, counterfactual: np.ndarray) -> np.ndarray:
    return (real > counterfactual).astype(float) + 0.5 * (real == counterfactual).astype(float)


def percentile(values: np.ndarray) -> dict:
    values = np.asarray(values, float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {"lo": None, "hi": None, "mean": None, "n": 0}
    return {
        "lo": float(np.quantile(finite, 0.025)),
        "hi": float(np.quantile(finite, 0.975)),
        "mean": float(finite.mean()),
        "n": int(len(finite)),
    }


def cluster_mean(values: np.ndarray, clusters: np.ndarray, *, n_boot: int, seed: int) -> dict:
    values = np.asarray(values, float)
    clusters = np.asarray(clusters, object)
    if len(values) != len(clusters):
        raise ValueError("cluster/value length mismatch")
    if not len(values):
        return {"point": None, "ci": percentile(np.asarray([])), "rows": 0, "clusters": 0}
    unique = list(dict.fromkeys(clusters.tolist()))
    grouped = {cluster: np.flatnonzero(clusters == cluster) for cluster in unique}
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_boot, np.float64)
    for replicate in range(n_boot):
        selected = rng.integers(0, len(unique), size=len(unique))
        indices = np.concatenate([grouped[unique[index]] for index in selected])
        estimates[replicate] = float(values[indices].mean())
    return {
        "point": float(values.mean()),
        "ci": percentile(estimates),
        "rows": int(len(values)),
        "clusters": int(len(unique)),
        "bootstrap_unit": "source_image_id",
        "seed": seed,
    }


def audit_and_correct_manifest(original: Path, hardneg: Path, corrected: Path) -> dict:
    original_rows = read_jsonl(original)
    hardneg_rows = read_jsonl(hardneg)
    by_qa = {str(row["qa_id"]): row for row in original_rows}
    donors: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in original_rows:
        donors[(str(row["question_norm"]), str(row["image_id"]))].append(row)
    corrected_rows: list[dict] = []
    errors: list[str] = []
    stale_original_hash = 0
    semantic_fields = (
        "qa_id", "image_id", "image_path", "question_raw", "question_norm",
        "gold_raw", "gold_norm", "answer_type", "family", "modality",
        "body_region", "split", "orig_qa_id", "condition",
    )
    for row in hardneg_rows:
        qa_id = str(row["qa_id"])
        source = by_qa.get(qa_id)
        if source is None:
            errors.append(f"{qa_id}: target absent from original manifest")
            continue
        candidates = donors.get((str(row["question_norm"]), str(row["image_id"])), [])
        checks = {
            "question_unchanged": row.get("question_norm") == source.get("question_norm"),
            "different_image": row.get("image_id") != source.get("image_id"),
            "different_gold": row.get("gold_norm") != source.get("gold_norm"),
            "same_answer_type": row.get("answer_type") == source.get("answer_type"),
            "same_family": row.get("family") == source.get("family"),
            "donor_gold_valid": any(c.get("gold_norm") == row.get("gold_norm") for c in candidates),
            "condition_hardneg": row.get("condition") == "hardneg",
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            errors.append(f"{qa_id}: {','.join(failed)}")
            continue
        donor_path = (ROOT / str(row["image_path"])).resolve()
        source_path = (ROOT / str(source["image_path"])).resolve()
        if not donor_path.is_file() or not source_path.is_file():
            errors.append(f"{qa_id}: missing source or donor image")
            continue
        donor_hash = sha256_file(donor_path)
        if row.get("image_sha256") == sha256_file(source_path):
            stale_original_hash += 1
        fixed = dict(row)
        fixed["image_sha256"] = donor_hash
        if any(fixed.get(field) != row.get(field) for field in semantic_fields):
            raise RuntimeError("metadata repair altered an inference-relevant field")
        corrected_rows.append(fixed)
    if errors:
        raise RuntimeError("hard-negative manifest audit failed: " + "; ".join(errors[:10]))
    if len(corrected_rows) != len(hardneg_rows):
        raise RuntimeError("hard-negative manifest correction lost rows")
    write_jsonl(corrected, corrected_rows)
    reread = read_jsonl(corrected)
    if any(
        any(before.get(field) != after.get(field) for field in semantic_fields)
        for before, after in zip(hardneg_rows, reread)
    ):
        raise RuntimeError("corrected manifest changed inference-relevant content")
    return {
        "status": "PASS_METADATA_ONLY_SHA_REPAIR",
        "rows": len(hardneg_rows),
        "target_qa_ids": len({row["qa_id"] for row in hardneg_rows}),
        "source_images": len({by_qa[str(row["qa_id"])]["image_id"] for row in hardneg_rows}),
        "donor_images": len({row["image_id"] for row in hardneg_rows}),
        "same_question_rate": 1.0,
        "different_image_rate": 1.0,
        "different_gold_rate": 1.0,
        "stale_hash_rows": stale_original_hash,
        "semantic_fields_unchanged": True,
        "original_manifest": str(hardneg.resolve()),
        "original_sha256": sha256_file(hardneg),
        "corrected_manifest": str(corrected.resolve()),
        "corrected_sha256": sha256_file(corrected),
        "original_dataset_manifest_sha256": sha256_file(original),
    }


def load_prompt_features(root: Path) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    arrays: list[np.ndarray] = []
    keys: list[str] = []
    rows: list[dict] = []
    for path in sorted(root.glob("shard_*_of_*/chunk_*.npz")):
        metadata = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines() if line]
        with np.load(path) as payload:
            chunk_keys = payload["keys"].astype(str).tolist()
            hidden = payload["h_real"].astype(np.float32)
        if len(chunk_keys) != len(metadata) or len(hidden) != len(metadata):
            raise ValueError(f"feature metadata mismatch: {path}")
        arrays.append(hidden)
        keys.extend(chunk_keys)
        rows.extend(metadata)
    if not arrays:
        raise FileNotFoundError(f"no prompt features below {root}")
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate prompt feature keys below {root}")
    order = np.argsort(np.asarray(keys, object))
    return np.asarray(keys, object)[order], np.concatenate(arrays, axis=0)[order], [rows[i] for i in order]


def score_pik(feature_root: Path, checkpoint: Path) -> dict[str, dict]:
    import torch

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    layers = [] if payload["classifier_layers"] == "0" else [int(x) for x in payload["classifier_layers"].split(",")]
    keys, hidden, rows = load_prompt_features(feature_root)
    dims = [int(hidden.shape[1]), *layers]
    modules: list[torch.nn.Module] = []
    for left, right in zip(dims[:-1], dims[1:]):
        modules.extend([torch.nn.Linear(left, right), torch.nn.ReLU()])
        if float(payload["dropout"]) > 0:
            modules.append(torch.nn.Dropout(float(payload["dropout"])))
    modules.append(torch.nn.Linear(dims[-1], 1))
    model = torch.nn.Sequential(*modules)
    # P(IK) checkpoints were saved from SharedMLP, whose classifier lives
    # under ``self.net``.  This evaluator materializes that network directly
    # as Sequential, so remove only the serialization wrapper prefix.
    state = payload["state_dict"]
    if state and all(name.startswith("net.") for name in state):
        state = {name.removeprefix("net."): value for name, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    outputs = []
    with torch.inference_mode():
        tensor = torch.from_numpy(hidden)
        for start in range(0, len(tensor), 1024):
            outputs.append(model(tensor[start : start + 1024]).squeeze(-1).numpy())
    logits = np.concatenate(outputs).astype(np.float64)
    temperature = float(payload["temperature"])
    result = {}
    for key, row, raw_logit in zip(keys.tolist(), rows, logits.tolist()):
        if str(row["qa_id"]) != str(key):
            raise ValueError("PIK feature key/metadata misalignment")
        result[str(key)] = {
            "pik_raw": float(sigmoid(np.asarray([raw_logit]))[0]),
            "pik_temperature_scaled": float(sigmoid(np.asarray([raw_logit / temperature]))[0]),
            "temperature": temperature,
            "z": int(row["z"]),
            "parsed_answer": row.get("parsed_answer"),
        }
    return result


def by_key(path: Path) -> dict[str, dict]:
    rows = read_jsonl(path)
    result = {str(row["qa_id"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate QA IDs: {path}")
    return result


def build_condition_rows(
    *, manifest: list[dict], pvisual: dict[str, dict], pik: dict[str, dict], condition: str
) -> list[dict]:
    output = []
    for item in manifest:
        key = str(item["qa_id"])
        if key not in pvisual or key not in pik:
            raise ValueError(f"{condition}: missing cached prediction for {key}")
        visual = pvisual[key]
        prompt = pik[key]
        if int(visual["z"]) != int(prompt["z"]):
            raise ValueError(f"{condition}: PIK/P-visual correctness disagreement for {key}")
        p_visual = float(visual["p_visual"])
        pik_value = float(prompt["pik_temperature_scaled"])
        dualread = float(sigmoid(0.5 * (logit(np.asarray([p_visual])) + logit(np.asarray([pik_value]))))[0])
        token = float(visual.get("rlvr_verbalized", 0.5))
        output.append({
            "qa_id": key,
            "source_image_id": item.get("source_image_id", item["image_id"]),
            "image_id": str(item["image_id"]),
            "question": item.get("question_raw"),
            "gold": item.get("gold_raw"),
            "answer_type": item.get("answer_type"),
            "family": item.get("family"),
            "condition": condition,
            "parsed_answer": visual.get("parsed_answer"),
            "z": int(visual["z"]),
            "verbalized_confidence": token,
            "p_natural": float(visual["p_natural"]),
            "p_visual": p_visual,
            "pik": pik_value,
            "dualread": dualread,
        })
    return output


def evaluate_seed(real: list[dict], hardneg: list[dict], *, n_boot: int, seed: int) -> dict:
    rb = {row["qa_id"]: row for row in real}
    hb = {row["qa_id"]: row for row in hardneg}
    if set(hb) - set(rb):
        raise ValueError("hard-negative QA IDs absent from real predictions")
    keys = sorted(hb)
    rr = [rb[key] for key in keys]
    hh = [hb[key] for key in keys]
    for r, h in zip(rr, hh):
        if r["question"] != h["question"] or r["answer_type"] != h["answer_type"] or r["family"] != h["family"]:
            raise ValueError(f"{r['qa_id']}: hard-negative frozen fields differ")
        if r["image_id"] == h["image_id"] or r["gold"] == h["gold"]:
            raise ValueError(f"{r['qa_id']}: hard negative lacks image/gold contrast")
    real_z = np.asarray([row["z"] for row in rr], int)
    hard_z = np.asarray([row["z"] for row in hh], int)
    source = np.asarray([row["image_id"] for row in rr], object)
    donor = np.asarray([row["image_id"] for row in hh], object)
    decisive = (real_z == 1) & (hard_z == 0)
    actor = {
        "rows": len(keys),
        "source_images": len(set(source.tolist())),
        "donor_images": len(set(donor.tolist())),
        "accuracy_real": float(real_z.mean()),
        "accuracy_hardneg": float(hard_z.mean()),
        "vrs": cluster_mean(real_z - hard_z, source, n_boot=n_boot, seed=seed),
        "vbr": cluster_mean(decisive.astype(float), source, n_boot=n_boot, seed=seed + 1),
        "decisive_rows": int(decisive.sum()),
        "decisive_source_images": len(set(source[decisive].tolist())),
        "decisive_donor_images": len(set(donor[decisive].tolist())),
    }
    systems = {}
    ccg_items = {}
    for offset, system in enumerate(("verbalized_confidence", "p_natural", "p_visual", "pik", "dualread")):
        rc = np.asarray([row[system] for row in rr], float)
        hc = np.asarray([row[system] for row in hh], float)
        ccg = comparison(rc[decisive], hc[decisive])
        ccg_items[system] = ccg
        systems[system] = {
            "ccg": cluster_mean(ccg, source[decisive], n_boot=n_boot, seed=seed + 10 + offset),
            "mean_confidence_drop": cluster_mean(
                rc[decisive] - hc[decisive], source[decisive], n_boot=n_boot, seed=seed + 20 + offset
            ),
            "tie_rate": float(np.mean(rc[decisive] == hc[decisive])) if decisive.any() else None,
        }
    paired_delta = ccg_items["dualread"] - ccg_items["verbalized_confidence"]
    delta = cluster_mean(paired_delta, source[decisive], n_boot=n_boot, seed=seed + 100)
    n_decisive = int(decisive.sum())
    sanity = {
        # These deterministic controls validate the direction and tie handling
        # of the metric on exactly the evaluated denominator.
        "constant_confidence_null": float(
            comparison(np.full(n_decisive, 0.5), np.full(n_decisive, 0.5)).mean()
        ),
        "correct_orientation_oracle": float(
            comparison(np.ones(n_decisive), np.zeros(n_decisive)).mean()
        ),
        "reversed_orientation_control": float(
            comparison(np.zeros(n_decisive), np.ones(n_decisive)).mean()
        ),
    }
    if sanity != {
        "constant_confidence_null": 0.5,
        "correct_orientation_oracle": 1.0,
        "reversed_orientation_control": 0.0,
    }:
        raise RuntimeError(f"CCG metric sanity controls failed: {sanity}")
    powered = actor["decisive_source_images"] >= 30 and actor["decisive_donor_images"] >= 30
    dual_lo = systems["dualread"]["ccg"]["ci"]["lo"]
    delta_lo = delta["ci"]["lo"]
    return {
        "actor": actor,
        "systems": systems,
        "metric_sanity_controls": sanity,
        "paired_delta_dualread_minus_token": delta,
        "gate": {
            "powered_at_30_source_and_donor_images": powered,
            "dualread_ccg_lower_ci_gt_0p5": dual_lo is not None and dual_lo > 0.5,
            "paired_delta_lower_ci_gt_0": delta_lo is not None and delta_lo > 0.0,
            "verdict": (
                "PASS" if powered and dual_lo is not None and dual_lo > 0.5
                and delta_lo is not None and delta_lo > 0.0 else "NO_GO"
            ),
        },
    }


def mean_std(values: list[float]) -> dict:
    array = np.asarray(values, float)
    return {
        "mean": float(array.mean()),
        "std_sample": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "values": [float(value) for value in array],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260719)
    args = parser.parse_args()

    pilot = EXP / "medgemma_probe/grounding_pilot/qwen_seed43"
    original_manifest = EXP / "manifests/slake_test.jsonl"
    stale_manifest = pilot / "slake_test_hardneg.jsonl"
    corrected_manifest = pilot / "slake_test_hardneg_hashcorrected.jsonl"
    provenance = audit_and_correct_manifest(original_manifest, stale_manifest, corrected_manifest)
    hard_manifest = read_jsonl(corrected_manifest)
    original_by_qa = {str(row["qa_id"]): row for row in read_jsonl(original_manifest)}
    hard_keys = {str(row["qa_id"]) for row in hard_manifest}
    real_manifest = []
    for key in sorted(hard_keys):
        row = dict(original_by_qa[key])
        row["source_image_id"] = row["image_id"]
        real_manifest.append(row)

    configurations = {
        43: {
            # Seed 43 headline DualRead uses the v1.1 frozen verifier.  The
            # earlier hard-negative score file used a predecessor fit with the
            # same actor, so rescore the cached states with the headline head
            # before forming the counterfactual contrast.
            "pvisual_real": EXP / "artifacts/natural_visual_verifier/final_v1_1/slake_test/predictions.jsonl",
            "pik_real": EXP / "artifacts/natural_visual_verifier/bicr_baseline_v1/pik/slake_test_predictions.jsonl",
            "pvisual_hard": pilot / "hardneg_scored_seed43_main_v1_1/predictions.jsonl",
            "prompt_hard": pilot / "hardneg_prompt_features_seed43/slake_test",
            "pik_checkpoint": EXP / "artifacts/natural_visual_verifier/bicr_baseline_v1/pik/best_model.pt",
            "dual_real": EXP / "artifacts/natural_visual_verifier/dual_state_v1/slake_test_predictions.jsonl",
        },
        17: {
            "pvisual_real": EXP / "artifacts/natural_visual_verifier/final_seed17_fourgpu_v1/slake_test/predictions.jsonl",
            "pik_real": EXP / "artifacts/natural_visual_verifier/pik_seed17_fourgpu_v1/slake_test_predictions.jsonl",
            "pvisual_hard": pilot / "hardneg_scored_seed17/predictions.jsonl",
            "prompt_hard": pilot / "hardneg_prompt_features_seed17/slake_test",
            "pik_checkpoint": EXP / "artifacts/natural_visual_verifier/pik_seed17_fourgpu_v1/best_model.pt",
            "dual_real": EXP / "artifacts/natural_visual_verifier/dual_state_seed17_fourgpu_v1/slake_test_predictions.jsonl",
        },
        29: {
            "pvisual_real": EXP / "artifacts/natural_visual_verifier/final_seed29_fourgpu_v1/slake_test/predictions.jsonl",
            "pik_real": EXP / "artifacts/natural_visual_verifier/pik_seed29_fourgpu_v1/slake_test_predictions.jsonl",
            "pvisual_hard": pilot / "hardneg_scored_seed29/predictions.jsonl",
            "prompt_hard": pilot / "hardneg_prompt_features_seed29/slake_test",
            "pik_checkpoint": EXP / "artifacts/natural_visual_verifier/pik_seed29_fourgpu_v1/best_model.pt",
            "dual_real": EXP / "artifacts/natural_visual_verifier/dual_state_seed29_fourgpu_v1/slake_test_predictions.jsonl",
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    per_seed = {}
    fusion_audit = {}
    input_hashes = {"corrected_hardneg_manifest": sha256_file(corrected_manifest)}
    for index, seed in enumerate((43, 17, 29)):
        config = configurations[seed]
        for name, path in config.items():
            if not path.exists():
                raise FileNotFoundError(path)
            if path.is_file():
                input_hashes[f"seed{seed}_{name}"] = sha256_file(path)
        hard_pik = score_pik(config["prompt_hard"], config["pik_checkpoint"])
        real_rows = build_condition_rows(
            manifest=real_manifest,
            pvisual=by_key(config["pvisual_real"]),
            pik=by_key(config["pik_real"]),
            condition="real",
        )
        hard_rows = build_condition_rows(
            manifest=hard_manifest,
            pvisual=by_key(config["pvisual_hard"]),
            pik=hard_pik,
            condition="hardneg",
        )
        real_dual = by_key(config["dual_real"])
        deltas = [abs(row["dualread"] - float(real_dual[row["qa_id"]]["dual_state"])) for row in real_rows]
        fusion_audit[str(seed)] = {"max_abs_delta_real": float(max(deltas)), "rows": len(deltas)}
        if max(deltas) > 1e-7:
            raise RuntimeError(f"seed{seed}: frozen fusion reproduction failed: {max(deltas)}")
        write_jsonl(args.output / f"seed{seed}_real.jsonl", real_rows)
        write_jsonl(args.output / f"seed{seed}_hardneg.jsonl", hard_rows)
        per_seed[str(seed)] = evaluate_seed(
            real_rows, hard_rows, n_boot=args.n_bootstrap, seed=args.seed + index * 10_000
        )

    aggregate = {
        "vrs": mean_std([per_seed[str(seed)]["actor"]["vrs"]["point"] for seed in (43, 17, 29)]),
        "vbr": mean_std([per_seed[str(seed)]["actor"]["vbr"]["point"] for seed in (43, 17, 29)]),
        "dualread_ccg": mean_std([per_seed[str(seed)]["systems"]["dualread"]["ccg"]["point"] for seed in (43, 17, 29)]),
        "token_ccg": mean_std([per_seed[str(seed)]["systems"]["verbalized_confidence"]["ccg"]["point"] for seed in (43, 17, 29)]),
        "p_visual_ccg": mean_std([per_seed[str(seed)]["systems"]["p_visual"]["ccg"]["point"] for seed in (43, 17, 29)]),
        "pik_ccg": mean_std([per_seed[str(seed)]["systems"]["pik"]["ccg"]["point"] for seed in (43, 17, 29)]),
        "paired_delta": mean_std([per_seed[str(seed)]["paired_delta_dualread_minus_token"]["point"] for seed in (43, 17, 29)]),
    }
    result = {
        "schema": "qwen_hardnegative_ccg_fourgpu_three_seed_v1",
        "analysis_class": "CACHED_CONFIRMATORY_EVALUATION_NO_NEW_INFERENCE_OR_FITTING",
        "seeds": [43, 17, 29],
        "counterfactual": "same_question_real_image_different_gold_hard_negative",
        "statistics": {
            "bootstrap_unit": "source_image_id",
            "power_requires_source_and_donor_images_at_least": 30,
            "n_bootstrap": args.n_bootstrap,
            "seed": args.seed,
        },
        "manifest_provenance": provenance,
        "fusion_reproduction": fusion_audit,
        "per_seed": per_seed,
        "aggregate": aggregate,
        "cross_seed_gate": {
            "all_three_pass": all(per_seed[str(seed)]["gate"]["verdict"] == "PASS" for seed in (43, 17, 29)),
            "verdict": "PASS" if all(per_seed[str(seed)]["gate"]["verdict"] == "PASS" for seed in (43, 17, 29)) else "NO_GO",
        },
        "input_hashes": input_hashes,
    }
    result_path = args.output / "result.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Qwen hard-negative CCG: exact-4GPU three-seed result", "",
        f"**Verdict: {result['cross_seed_gate']['verdict']}.**", "",
        "| metric | mean | sample std | seed 43 / 17 / 29 |", "|---|---:|---:|---|",
    ]
    for name in ("vrs", "vbr", "dualread_ccg", "token_ccg", "p_visual_ccg", "pik_ccg", "paired_delta"):
        value = aggregate[name]
        lines.append(f"| {name} | {value['mean']:.4f} | {value['std_sample']:.4f} | " + " / ".join(f"{x:.4f}" for x in value["values"]) + " |")
    lines.extend(["", "## Per-seed gate", "", "| seed | decisive rows | source images | donor images | DualRead CCG [95% CI] | token CCG | paired delta [95% CI] | verdict |", "|---:|---:|---:|---:|---:|---:|---:|---|"])
    for seed in (43, 17, 29):
        value = per_seed[str(seed)]
        actor = value["actor"]
        dual = value["systems"]["dualread"]["ccg"]
        token = value["systems"]["verbalized_confidence"]["ccg"]
        delta = value["paired_delta_dualread_minus_token"]
        lines.append(
            f"| {seed} | {actor['decisive_rows']} | {actor['decisive_source_images']} | {actor['decisive_donor_images']} | "
            f"{dual['point']:.4f} [{dual['ci']['lo']:.4f},{dual['ci']['hi']:.4f}] | {token['point']:.4f} | "
            f"{delta['point']:+.4f} [{delta['ci']['lo']:+.4f},{delta['ci']['hi']:+.4f}] | {value['gate']['verdict']} |"
        )
    lines.extend([
        "", "## Provenance amendment", "",
        f"The semantic hard-negative construction passed for all {provenance['rows']} rows. "
        f"The original manifest carried the source-image SHA in {provenance['stale_hash_rows']} rows; "
        "the corrected manifest changes only `image_sha256`. Actor inference had used the correct donor `image_path`.", "",
    ])
    (args.output / "RESULT.md").write_text("\n".join(lines) + "\n")
    completion = {
        "status": "COMPLETE_PASS" if result["cross_seed_gate"]["verdict"] == "PASS" else "COMPLETE_NO_GO",
        "schema": "qwen_hardnegative_ccg_completion_v1",
        "result": str(result_path.resolve()),
        "result_sha256": sha256_file(result_path),
        "manifest_provenance_status": provenance["status"],
        "cross_seed_verdict": result["cross_seed_gate"]["verdict"],
    }
    (args.output / "pipeline_completion.json").write_text(json.dumps(completion, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"aggregate": aggregate, "gate": result["cross_seed_gate"], "provenance": provenance["status"]}, indent=2))


if __name__ == "__main__":
    main()
