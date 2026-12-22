#!/usr/bin/env python3
"""Comprehensive frozen DualRead-vs-RLCR evaluation for one additional split."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


EXP = Path(__file__).resolve().parents[1]
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

from scripts import eval_frozen_dual_state_fusion as F  # noqa: E402
from scripts.compare_locked_reliability_systems import metrics  # noqa: E402
from src.evaluation import fm_audit as FM  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402
from src.statistics.paired_bootstrap import paired_cluster_bootstrap  # noqa: E402


def extended_point(c: np.ndarray, z: np.ndarray, family: np.ndarray) -> dict:
    decomposition = FM.fm_decomposition(c, z, family)
    return {
        "ece15_equal_width": M.reliability_equal_width(c, z, 15)["ece"],
        "ece15_equal_mass_tie_preserving": M.reliability_equal_mass(c, z, 15)["ece"],
        "auroc_tie_rate": M.auroc_tie_rate(c, z),
        "auc_w": None if decomposition is None else decomposition.auc_w,
        "macro_conditional_auroc": FM.macro_conditional_auroc(c, z, family),
        "hce_0.9": M.hce_at(c, z, 0.9),
        "confidence_health": M.confidence_distribution_health(c),
    }


def scoped(c: np.ndarray, z: np.ndarray, answer_type: np.ndarray) -> dict:
    output = {}
    for name, mask in {
        "overall": np.ones(len(z), dtype=bool),
        "open": answer_type == "open",
        "closed": answer_type == "closed",
    }.items():
        if mask.any():
            output[name] = metrics(c[mask], z[mask])
    return output


def write_markdown(path: Path, result: dict) -> None:
    systems = result["systems"]
    lines = [
        "# VQA-RAD official-test DualRead comparability audit",
        "",
        f"**Decision: {result['gate']['decision']}.**",
        "",
        "> Frozen standard-split audit; no fitting or selection on VQA-RAD. This is not",
        "> untouched confirmation because 127/451 QAs overlap the development-observed",
        "> VQA-RAD-600 subset.",
        "",
        "| system | Acc | AUROC | Brier | tie-AURC | ECE-M15 | AUC-W | tie rate | HCE@.9 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("rlcr", "p_visual", "pik", "dualread"):
        d = systems[name]
        e = d["extended"]
        lines.append(
            f"| {name} | {d['headline']['accuracy']:.4f} | {d['headline']['auroc']:.4f} | "
            f"{d['headline']['brier']:.4f} | {d['headline']['aurc_tie_aware']:.4f} | "
            f"{e['ece15_equal_mass_tie_preserving']:.4f} | {e['auc_w']:.4f} | "
            f"{e['auroc_tie_rate']:.4f} | {e['hce_0.9']:.4f} |"
        )
    lines += [
        "",
        "## DualRead minus RLCR: headline image-cluster intervals",
        "",
        "| metric | point | 95% CI |",
        "|---|---:|---:|",
    ]
    for name, value in result["paired_image_cluster_bootstrap"]["headline"].items():
        lines.append(
            f"| {name} | {value['point']:+.4f} | "
            f"[{value['ci_low']:+.4f}, {value['ci_high']:+.4f}] |"
        )
    lines += [
        "",
        "## Claim boundary",
        "",
        "This endpoint restores the original dataset split but is development-seen and",
        "cannot establish untouched-domain transport, universal open-question gains,",
        "pixel grounding, or domain-invariant risk control.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pvisual", type=Path, required=True)
    parser.add_argument("--pik", type=Path, required=True)
    parser.add_argument("--rlcr", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--split-name", required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260718)
    args = parser.parse_args()

    rows = {
        "p_visual": F.load(args.pvisual),
        "pik": F.load(args.pik),
        "rlcr": F.load(args.rlcr),
    }
    keys = sorted(rows["p_visual"])
    if any(set(payload) != set(keys) for payload in rows.values()):
        raise RuntimeError("qa_id sets disagree")
    image = np.asarray([str(rows["p_visual"][k]["image_id"]) for k in keys], object)
    family = np.asarray([str(rows["p_visual"][k]["family"]) for k in keys], object)
    answer_type = np.asarray([str(rows["p_visual"][k]["answer_type"]) for k in keys], object)
    z_actor = np.asarray([int(rows["p_visual"][k]["z"]) for k in keys], np.int64)
    z_pik = np.asarray([int(rows["pik"][k]["z"]) for k in keys], np.int64)
    if not np.array_equal(z_actor, z_pik):
        raise RuntimeError("PIK and P-visual frozen targets disagree")
    z_rlcr = np.asarray([int(rows["rlcr"][k]["z"]) for k in keys], np.int64)
    p_visual = np.asarray([float(rows["p_visual"][k]["p_visual"]) for k in keys])
    pik = np.asarray([float(rows["pik"][k]["pik_temperature_scaled"]) for k in keys])
    rlcr = np.asarray([float(rows["rlcr"][k]["c"]) for k in keys])
    dual = F.sigmoid(0.5 * (F.logit(p_visual) + F.logit(pik)))
    arrays = {
        "dualread": (dual, z_actor),
        "p_visual": (p_visual, z_actor),
        "pik": (pik, z_actor),
        "rlcr": (rlcr, z_rlcr),
    }

    system_result = {
        name: {
            "headline": metrics(c, z),
            "extended": extended_point(c, z, family),
            "answer_type": scoped(c, z, answer_type),
        }
        for name, (c, z) in arrays.items()
    }
    headline_boot = F.bootstrap(
        dual, z_actor, rlcr, z_rlcr, image, args.n_boot, args.seed
    )
    paired_rows = {
        name: [
            {
                "qa_id": key,
                "image_id": str(image[i]),
                "family": str(family[i]),
                "c": float(c[i]),
                "z": int(z[i]),
            }
            for i, key in enumerate(keys)
        ]
        for name, (c, z) in {"dualread": arrays["dualread"], "rlcr": arrays["rlcr"]}.items()
    }
    extended_boot = {
        metric: paired_cluster_bootstrap(
            paired_rows, metric, n_boot=args.n_boot, seed=args.seed + offset + 1
        )
        for offset, metric in enumerate(
            ("ece_width15", "ece_mass15", "auroc_tie_rate", "auc_w", "hce_0.9")
        )
    }
    diff = {
        "accuracy": system_result["dualread"]["headline"]["accuracy"]
        - system_result["rlcr"]["headline"]["accuracy"],
        "auroc": system_result["dualread"]["headline"]["auroc"]
        - system_result["rlcr"]["headline"]["auroc"],
        "brier": system_result["dualread"]["headline"]["brier"]
        - system_result["rlcr"]["headline"]["brier"],
        "aurc": system_result["dualread"]["headline"]["aurc_tie_aware"]
        - system_result["rlcr"]["headline"]["aurc_tie_aware"],
    }
    checks = {
        "accuracy_higher": diff["accuracy"] > 0,
        "auroc_higher": diff["auroc"] > 0,
        "brier_lower": diff["brier"] < 0,
        "aurc_lower": diff["aurc"] < 0,
    }
    result = {
        "schema": "dualread_single_split_locked_audit_v1",
        "analysis_class": "STANDARD_SPLIT_COMPARABILITY_NOT_UNTOUCHED_CONFIRMATION",
        "split": args.split_name,
        "n": len(keys),
        "images": len(set(image.tolist())),
        "systems": system_result,
        "paired_image_cluster_bootstrap": {
            "headline": headline_boot,
            "extended": extended_boot,
        },
        "rlcr_format_valid_rate": float(
            np.mean([bool(rows["rlcr"][k].get("format_valid", False)) for k in keys])
        ),
        "gate": {
            "checks": checks,
            "decision": "ALL_FOUR_POINT_METRICS_BEAT_RLCR" if all(checks.values()) else "NOT_ALL_FOUR",
        },
    }

    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    temp_predictions = args.predictions.with_suffix(".tmp")
    with temp_predictions.open("w", encoding="utf-8") as handle:
        for i, key in enumerate(keys):
            handle.write(json.dumps({
                "qa_id": key,
                "image_id": str(image[i]),
                "family": str(family[i]),
                "answer_type": str(answer_type[i]),
                "z": int(z_actor[i]),
                "dual_state": float(dual[i]),
                "p_visual": float(p_visual[i]),
                "pik": float(pik[i]),
            }, sort_keys=True) + "\n")
    os.replace(temp_predictions, args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp_result = args.output.with_suffix(".tmp")
    temp_result.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temp_result, args.output)
    write_markdown(args.markdown, result)
    print(json.dumps({"gate": result["gate"], "n": len(keys)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
