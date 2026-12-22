"""Check the aggregate comparisons in reproducibility.md using only the two CSVs."""

import csv
from itertools import product
from pathlib import Path
from statistics import mean, stdev

DEFAULT = "two_branch"
LEGACY = "legacy_with_decoder_stats"
BACKBONES = ("qwen", "medgemma")
SPLITS = ("slake_test", "vqa_rad_600")
METRICS = ("auroc", "brier", "aurc_tie_aware")


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_rows(filename, fields, expected):
    rows = {}
    with Path(__file__).with_name(filename).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[field] for field in fields)
            check(key not in rows, f"Duplicate row {key}")
            rows[key] = row
    check(rows.keys() == expected, f"Missing or unexpected rows in {filename}: {rows.keys() ^ expected}")
    return rows


def methods(baselines):
    return [(m, "baseline") for m in baselines] + [("DualRead", v) for v in (DEFAULT, LEGACY)]


def compare(x, y):
    return (x > y) - (x < y)


def table3():
    cells = list(product(BACKBONES, SPLITS, METRICS))
    baselines = ("SC@2", "SC@8", "Semantic", "BICR")
    rows = read_rows(
        "table3.csv", ("backbone", "split", "metric", "method", "variant"),
        {cell + method for cell in cells for method in methods(baselines)},
    )
    differences = {DEFAULT: set(), LEGACY: set(), "baseline": set()}
    means = {}
    paper = {}
    for key, row in rows.items():
        values = [float(row[f"seed{s}"]) for s in (17, 29, 43)]
        check(all(0 <= x <= 1 for x in values), key)
        means[key] = mean(values)
        display = (f"{means[key]:.3f}", f"{stdev(values):.3f}")
        check(display == (row["mean"], row["sd"]), f"Aggregate mismatch {key}")
        target = (row["camera_ready_mean"], row["camera_ready_sd"])
        check(paper.setdefault(key[:-1], target) == target, f"Conflicting paper values {key}")
        if display != target:
            differences[key[-1]].add(key[:-2])

    check(not differences["baseline"], differences)
    check(differences[DEFAULT] == {
        ("qwen", "slake_test", "auroc"), ("qwen", "slake_test", "brier"),
        ("qwen", "vqa_rad_600", "aurc_tie_aware"), ("medgemma", "vqa_rad_600", "aurc_tie_aware"),
    }, differences)
    check(differences[LEGACY] == set(product(BACKBONES, ["vqa_rad_600"], ["auroc", "brier"])), differences)
    print("Table 3 matches (mean and sample SD): baselines 48/48, two_branch 8/12, legacy 8/12")

    reversals = []
    for cell, baseline in product(cells, baselines):
        dual = cell + ("DualRead",)
        base = cell + (baseline,)
        paper_order = compare(float(paper[dual][0]), float(paper[base][0]))
        current = means[dual + (DEFAULT,)]
        old = means[dual + (LEGACY,)]
        ref = means[base + ("baseline",)]
        check(paper_order == compare(round(current, 3), round(ref, 3)), base)
        if compare(current, ref) != compare(old, ref):
            reversals.append(base)
    check(reversals == [("medgemma", "vqa_rad_600", "brier", "SC@8")], reversals)
    print("DualRead vs baselines: paper and two_branch agree on 48/48 displayed comparisons")
    print("Legacy vs two_branch at full precision: 47/48 agree. Change:", *reversals[0])


def figure4():
    cases = [("qwen", f"slake-test-{n}") for n in (12199, 12244, 12236)]
    cases.append(("medgemma", "slake-test-12540"))
    sides = ("original", "replacement")
    entries = methods(("verbalized", "self_probing", "BICR"))
    rows = read_rows(
        "figure4.csv", ("backbone", "qa_id", "image", "method", "variant"),
        {case + (side,) + entry for case, side, entry in product(cases, sides, entries)},
    )
    differences = {DEFAULT: set(), LEGACY: set(), "baseline": set()}
    paper = {}
    for key, row in rows.items():
        value = float(row["score_pct"])
        check(0 <= value <= 100 and row["seed"] == "43", key)
        target = row["camera_ready_pct"]
        check(paper.setdefault(key[:-1], target) == target, f"Conflicting paper values {key}")
        places = len(target.partition(".")[2])
        display = f"{value:.{places}f}"
        check(display == row["display_pct"], f"Rounding mismatch {key}")
        if display != target:
            differences[key[-1]].add(key[:-1])

    exception = cases[0] + ("original", "self_probing")
    check(differences["baseline"] == {exception}, differences)
    check(paper[exception] == "100" and rows[exception + ("baseline",)]["display_pct"] == "80", exception)
    check(not differences[LEGACY], differences)
    check(len(differences[DEFAULT]) == 7 and cases[0] + ("original", "DualRead") not in differences[DEFAULT], differences)
    for case, variant in product(cases, (DEFAULT, LEGACY)):
        original, replacement = [float(rows[case + (side, "DualRead", variant)]["score_pct"]) for side in sides]
        check(original > replacement, (case, variant))
    print("Figure 4 matches: baselines 23/24, two_branch 1/8, legacy 8/8. Both readers decrease on 4/4 pairs.")
    print("Qwen 12199 original Self-probing: 100% in the paper, 80% in the seed-43 records.")


if __name__ == "__main__":
    table3()
    figure4()
