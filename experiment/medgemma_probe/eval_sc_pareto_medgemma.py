#!/usr/bin/env python3
"""MedGemma SC@K compute--reliability sweep, K in {2,4,8}, three actor seeds.

SC@K is the prefix of the frozen eight-completion cache, so no new actor
inference happens here.  Platt scaling is fitted on SLAKE-validation only and
applied unchanged to SLAKE-test and VQA-RAD.  This mirrors the Qwen contract in
``artifacts/natural_visual_verifier/sc_compute_pareto_v1``.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dualread_portable import load_dualread  # noqa: E402
from medgemma_probe.fit_eval_dualread_medgemma import load_features  # noqa: E402
from scripts.eval_locked_self_consistency import (  # noqa: E402
    apply_platt,
    fit_platt,
    load_samples,
    metric_set,
)
from src.data.correct_v2 import canonicalize  # noqa: E402
from src.data.parser import parse_output  # noqa: E402

SEEDS = (43, 17, 29)
KS = (2, 4, 8)
SPLITS = ("slake_validation", "slake_test", "vqa_rad_600")


def agreement_at_k(rows: list[dict], sampled: dict[str, dict], k: int) -> np.ndarray:
    """Fraction of the first ``k`` sampled answers that match the greedy answer."""
    expected = {str(row["qa_id"]) for row in rows}
    if expected != set(sampled):
        raise ValueError("sample/feature key mismatch")
    scores = []
    for row in rows:
        greedy = canonicalize(row["parsed_answer"], row["answer_type"])
        completions = sampled[str(row["qa_id"])]["completions"][:k]
        if len(completions) != k:
            raise ValueError(f"{row['qa_id']} has fewer than {k} completions")
        matches = 0
        for completion in completions:
            parsed = parse_output(completion)
            if not parsed.answer_valid:
                continue
            matches += int(bool(greedy) and canonicalize(parsed.answer, row["answer_type"]) == greedy)
        scores.append(matches / k)
    return np.asarray(scores, dtype=np.float64)


def run_seed(seed: int, device: str) -> dict:
    tag = (
        "medgemma_dualread_existing_rlvr_seed43_gpu23_v2" if seed == 43
        else f"medgemma_dualread_seed{seed}_2gpu_prospective1"
    )
    features = EXP / "medgemma_probe/dualread_runs" / tag / "features"
    bundle = EXP / "medgemma_probe/dualread_runs" / tag / "dualread/dualread_actor_specific.pt"
    samples = EXP / f"medgemma_probe/self_consistency/medgemma_rlvr_seed{seed}_sc8_v1/samples"

    readout, _ = load_dualread(bundle, map_location=device)
    loaded = {}
    for split in SPLITS:
        root = features / ("validation" if split == "slake_validation" else split)
        batch, rows = load_features(root)
        loaded[split] = (batch, rows, load_samples(samples, split))

    out: dict = {"by_k": {}, "dualread": {}}
    for split in ("slake_test", "vqa_rad_600"):
        batch, rows, _ = loaded[split]
        dual = readout.predict(batch, device=device)["dualread"]
        out["dualread"][split] = metric_set(dual, np.asarray(batch.targets, dtype=np.int64))

    for k in KS:
        vb, vr, vs = loaded["slake_validation"]
        slope, intercept, _ = fit_platt(
            agreement_at_k(vr, vs, k), np.asarray(vb.targets, dtype=np.float64)
        )
        block = {}
        for split in ("slake_test", "vqa_rad_600"):
            batch, rows, sampled = loaded[split]
            confidence = apply_platt(agreement_at_k(rows, sampled, k), slope, intercept)
            block[split] = metric_set(confidence, np.asarray(batch.targets, dtype=np.int64))
        out["by_k"][str(k)] = block
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path,
        default=EXP / "medgemma_probe/self_consistency/sc_pareto_3seed/result.json",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    per_seed = {str(seed): run_seed(seed, args.device) for seed in SEEDS}

    def agg(getter) -> dict:
        values = [getter(per_seed[str(s)]) for s in SEEDS]
        return {
            "mean": st.mean(values),
            "std_sample": st.stdev(values),
            "values": values,
        }

    metrics = ("auroc", "brier", "aurc_tie_aware")
    aggregate: dict = {"by_k": {}, "dualread": {}}
    for split in ("slake_test", "vqa_rad_600"):
        aggregate["dualread"][split] = {
            m: agg(lambda b, s=split, m=m: b["dualread"][s][m]) for m in metrics
        }
    for k in KS:
        aggregate["by_k"][str(k)] = {
            split: {m: agg(lambda b, kk=str(k), s=split, m=m: b["by_k"][kk][s][m]) for m in metrics}
            for split in ("slake_test", "vqa_rad_600")
        }

    payload = {
        "schema": "medgemma_sc_pareto_3seed_v1",
        "analysis_class": "POSTHOC_FROM_FROZEN_SC8_COMPLETIONS",
        "contract": {
            "no_new_actor_inference": True,
            "sc_k_is_prefix_of_frozen_sc8": True,
            "platt_only_on_slake_validation": True,
            "test_and_ood_not_used_for_selection": True,
        },
        "seeds": list(SEEDS),
        "aggregate": aggregate,
        "per_seed": per_seed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = ["# MedGemma SC@K vs DualRead (three actor seeds)", ""]
    for split in ("slake_test", "vqa_rad_600"):
        lines += [f"## {split}", "", "| System | AUROC | Brier | AURC |", "|---|---:|---:|---:|"]
        for k in KS:
            b = aggregate["by_k"][str(k)][split]
            lines.append(
                f"| SC@{k} | {b['auroc']['mean']:.3f}±{b['auroc']['std_sample']:.3f} "
                f"| {b['brier']['mean']:.3f}±{b['brier']['std_sample']:.3f} "
                f"| {b['aurc_tie_aware']['mean']:.3f}±{b['aurc_tie_aware']['std_sample']:.3f} |"
            )
        b = aggregate["dualread"][split]
        lines.append(
            f"| DualRead | {b['auroc']['mean']:.3f}±{b['auroc']['std_sample']:.3f} "
            f"| {b['brier']['mean']:.3f}±{b['brier']['std_sample']:.3f} "
            f"| {b['aurc_tie_aware']['mean']:.3f}±{b['aurc_tie_aware']['std_sample']:.3f} |"
        )
        lines.append("")
    (args.output.parent / "RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
