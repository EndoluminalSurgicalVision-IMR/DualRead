"""Natural and Strict CCG-AUC on frozen prediction pairs (equations 9–11)."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiment.src.data.correct_v2 import canonicalize


# Equation (10) gives half credit to ties.
def score(real, negative):
    if not (0 <= real <= 1 and 0 <= negative <= 1):
        raise ValueError("Confidence must lie in [0, 1]")
    return float(real > negative) + 0.5 * (real == negative)


def evaluate(rows, baseline, rng, repeats):
    sources, index = np.unique([r["source_id"] for r in rows], return_inverse=True)
    donors = {r["donor_id"] for r in rows}
    descriptive = min(len(sources), len(donors)) < 30
    result = {
        "pairs": len(rows), "sources": len(sources), "donors": len(donors),
        "descriptive_only": descriptive, "ccg_auc": None, "ci95": None,
    }
    if baseline:
        result.update(baseline_auc=None, delta=None, delta_ci95=None)
    if not rows:
        return result
    values = np.array([score(r["c_real"], r["c_hn"]) for r in rows])
    result["ccg_auc"] = float(values.mean())
    columns = [values]
    if baseline:
        reference = np.array([score(r["baseline_real"], r["baseline_hn"]) for r in rows])
        result["baseline_auc"] = float(reference.mean())
        columns.append(values - reference)
        result["delta"] = float(columns[-1].mean())
    if descriptive:
        return result

    counts = np.bincount(index)
    totals = np.column_stack([np.bincount(index, weights=v) for v in columns])
    draws = np.empty((repeats, len(columns)))
    for start in range(0, repeats, 128):
        batch = draws[start:start+128]
        picks = rng.integers(len(sources), size=(len(batch), len(sources)))
        batch[:] = totals[picks].sum(axis=1) / counts[picks].sum(axis=1)[:, None]
    intervals = np.percentile(draws, [2.5, 97.5], axis=0).T.tolist()
    result["ci95"] = intervals[0]
    if baseline:
        result["delta_ci95"] = intervals[1]
    return result


def summarize(rows, seed=0, repeats=10_000):
    if repeats < 1:
        raise ValueError("Use a positive number of replicates")
    keys = {"baseline_real", "baseline_hn"}
    baseline = any(keys.intersection(r) for r in rows)
    if baseline and not all(keys.issubset(r) for r in rows):
        raise ValueError("Both baseline scores are required on every pair")
    # Equations (9) and (11) define the natural and strict subsets.
    natural, strict = [], []
    for r in rows:
        if r["source_id"] == r["donor_id"]:
            raise ValueError("Source and donor must differ")
        if any(r[k] not in (0, 1) for k in ("z_real", "z_hn")):
            raise ValueError("Use binary correctness labels from each image's own gold")
        if r["z_real"] != 1 or r["z_hn"] != 0:
            continue
        natural.append(r)
        kind = r.get("answer_type")
        answer = canonicalize(r["answer_real"] or "", kind)
        if answer and answer == canonicalize(r["answer_hn"] or "", kind):
            strict.append(r)
    rng = np.random.default_rng(seed)
    return {"seed": seed, "repeats": repeats,
            "natural": evaluate(natural, baseline, rng, repeats),
            "strict": evaluate(strict, baseline, rng, repeats)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=10_000)
    args = parser.parse_args()
    with args.predictions.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    print(json.dumps(summarize(records, args.seed, args.repeats), indent=2, allow_nan=False))
