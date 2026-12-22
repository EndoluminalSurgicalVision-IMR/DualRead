#!/usr/bin/env python3
"""Score every multiple-choice OOD system and emit the transfer-table rows.

Serves OmniMedVQA and ReXVQA through one code path -- same metrics, same frozen
heads, same compliance accounting -- so the two datasets can never drift apart.

Verbalized systems come from the generation pipeline.  DualRead and BICR apply
the heads that were fitted once on SLAKE-train -- they are never refitted here,
so OmniMedVQA stays a transport test.  All metrics use the repository's frozen
implementations, and a subset-size convergence check is reported so a reviewer
can see whether 1000 rows is enough to separate the systems.
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP.parent))

from src.evaluation import metrics as M  # noqa: E402

ROOT = EXP / "artifacts/natural_visual_verifier/omnimedvqa_v1"   # set from --dataset-dir
TAGS: tuple[str, ...] = ("balanced", "natural")                  # set from --tags
MANIFESTS: dict[str, str] = {"natural": "manifests/omnimedvqa_natural_1000.jsonl"}
SEMANTIC_LABELS = False
SEEDS = (43, 17, 29)
VERBALIZED = ("base", "rlvr", "rlcr", "dcpo", "vl_calibration")

# OmniMedVQA is multiple choice, so a system can fail an item two different
# ways: pick the wrong option, or emit something that is not an option at all.
# The second is a property of the output contract, not of medical knowledge --
# a method whose native prompt was never adapted to multiple choice answers in
# free text and scores zero however good the answer is.  Conflating the two
# would let format compliance masquerade as calibration, so compliance is
# measured explicitly and metrics are also reported on the compliant subset.
_OPTIONS: dict[str, dict[str, list[str]]] = {}


def option_index(tag: str):
    if tag not in _OPTIONS:
        from scripts.regrade_multiple_choice import load_options
        _OPTIONS[tag] = load_options(EXP / MANIFESTS[tag])
    return _OPTIONS[tag]


def compliant_mask(records: list[dict], tag: str) -> np.ndarray:
    """True where the answer resolves to one of that item's options.

    Uses the regrader's own letter resolver, so an item counts as compliant
    exactly when the grading path was able to treat it as a choice -- a bare
    letter, a letter with its own text, or the option text itself.
    """
    from src.data.correct_v2 import canonicalize
    from scripts.regrade_multiple_choice import resolve

    index = option_index(tag)
    flags = []
    for record in records:
        entry = index.get(str(record["qa_id"]))
        if entry is None:
            flags.append(False)
            continue
        raw = record.get("graded_answer") or record.get("pred") or record.get("parsed_answer") or ""
        resolved, _ = resolve(str(raw), entry["options"])
        choices = {canonicalize(t, entry["answer_type"]) for t in entry["options"].values()}
        flags.append(canonicalize(resolved, entry["answer_type"]) in choices)
    return np.asarray(flags, bool)


def cache_rows(backbone: str, tag: str, seed: int) -> list[dict]:
    """Frozen answers behind BICR / DualRead, in model-score order.

    Both backbone feature loaders globally sort by ``qa_id`` before applying
    the frozen heads.  Metadata used for semantic labels must follow that same
    order; shard/chunk traversal order is not equivalent once multiple shards
    are present.
    """
    feat = ROOT / backbone / tag / f"seed{seed}/dualread"
    out: list[dict] = []
    for path in sorted(feat.glob("shard_*_of_*/chunk_*.jsonl")):
        out += [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return sorted(out, key=lambda row: str(row["qa_id"]))


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def semantic_targets(path: Path, records: list[dict]) -> tuple[np.ndarray, dict]:
    """Load an immutable sidecar and align targets by QA id.

    Sidecars preserve extraction order while model scores are globally sorted
    by QA id.  Positional joins silently corrupt AUROC, so the join is always
    keyed and the complete key set is audited here.
    """
    if not path.is_file():
        raise FileNotFoundError(f"semantic label sidecar is missing: {path}")
    labels = rows(path)
    expected = [str(record["qa_id"]) for record in records]
    observed = [str(record["qa_id"]) for record in labels]
    if len(expected) != len(set(expected)) or len(observed) != len(set(observed)):
        raise ValueError(f"semantic sidecar contains duplicate QA ids: {path}")
    if set(expected) != set(observed):
        missing = sorted(set(expected) - set(observed))
        extra = sorted(set(observed) - set(expected))
        raise ValueError(
            f"semantic sidecar QA set mismatch: {path}; "
            f"missing={missing[:3]} extra={extra[:3]}"
        )
    by_qa = {str(record["qa_id"]): record for record in labels}
    aligned = [by_qa[qa_id] for qa_id in expected]
    z = np.asarray([record["semantic_z"] for record in aligned], dtype=np.int64)
    details = {
        "tokenized_f1": float(np.mean([record["tokenized_f1"] for record in aligned])),
        "strict_accuracy": float(np.mean([record["strict_z"] for record in aligned])),
        "semantic_projection_coverage": float(np.mean([record["accepted"] for record in aligned])),
        "semantic_label_change_rate": float(np.mean([
            int(record["strict_z"]) != int(record["semantic_z"]) for record in aligned
        ])),
    }
    return z, details


def block(c: np.ndarray, z: np.ndarray) -> dict:
    """Metrics for one system on one split.

    A confidence channel that has collapsed to a single value leaves AUROC
    undefined -- there is nothing to rank.  That is a finding about the system,
    not a failure of the evaluation, so it is recorded as null while the
    supporting statistics (support size, mean confidence) are kept.
    """
    auroc = M.auroc(c, z)
    return {
        "accuracy": float(z.mean()),
        "auroc": None if auroc is None else float(auroc),
        "ece15": float(M.ece_10(c, z, n_bins=15)),
        "brier": float(M.brier(c, z)),
        "unique_confidence_values": int(len(np.unique(c))),
        "confidence_mean": float(c.mean()),
    }


def dualread_scores(backbone: str, tag: str, seed: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Apply the frozen SLAKE-fitted heads to this dataset's features."""
    feat = ROOT / backbone / tag / f"seed{seed}/dualread"
    if not any(feat.glob("shard_*/chunk_*.npz")):
        return None
    no_stats_root = (
        EXP / "artifacts/natural_visual_verifier/two_branch_no_decoder_stats_v1"
    )
    if backbone == "medgemma":
        from dualread_portable import load_dualread
        from medgemma_probe.fit_eval_dualread_medgemma import load_features
        bundle = (
            no_stats_root / f"medgemma/seed{seed}/dualread_actor_specific.pt"
        )
        model, _ = load_dualread(bundle, map_location="cpu")
        if model.config.include_decoder_stats:
            raise RuntimeError(
                f"paper DualRead requires the no-decoder-stats bundle: {bundle}"
            )
        batch, meta = load_features(feat)
        scores = model.predict(batch, device="cpu")
        return scores["dualread"], np.asarray([r["z"] for r in meta], dtype=np.int64)
    # Qwen: frozen two-branch state + visual heads and PIK, with the fixed
    # equal-log-odds fusion.  The removed decoder-statistics residual must not
    # silently re-enter OOD evaluation.
    import torch
    from scripts import train_eval_natural_visual_verifier as N
    from scripts.eval_locked_natural_visual_verifier import model_from_state
    fdir = no_stats_root / f"qwen/seed{seed}/formal"
    standard = np.load(fdir / "standardization.npz")
    ckpt = torch.load(fdir / "natural_visual_verifier.pt", map_location="cpu", weights_only=False)
    if ckpt.get("stats") is not None:
        raise RuntimeError(
            f"paper DualRead requires a no-decoder-stats checkpoint: {fdir}"
        )
    features, meta = N.load_features(feat)
    base_x = N.transform(features["answer_close"], standard["base_mean"], standard["base_scale"])
    visual_x = N.transform(N.raw_visual_block(features, np.arange(len(meta))),
                           standard["visual_mean"], standard["visual_scale"])
    logits = N.predict(model_from_state(ckpt["base"], "cpu"), base_x, "cpu")
    logits = logits + N.predict(model_from_state(ckpt["visual"], "cpu"), visual_x, "cpu")
    p_visual = N.sigmoid(logits / float(ckpt["temperatures"]["p_visual"]["temperature"]))
    pik = pik_scores(backbone, tag, seed, arm="pik")
    z = features["z"].astype(np.int64)
    if pik is None:
        return p_visual, z
    e = 1e-6
    lo = lambda p: np.log(np.clip(p, e, 1 - e) / (1 - np.clip(p, e, 1 - e)))
    return 1.0 / (1.0 + np.exp(-(0.5 * lo(pik) + 0.5 * lo(p_visual)))), z


def pik_scores(backbone: str, tag: str, seed: int, arm: str = "bicr"):
    """Frozen PIK / BICR head applied to this dataset's prompt states."""
    feat = ROOT / backbone / tag / f"seed{seed}/bicr"
    if not any(feat.glob("shard_*/chunk_*.npz")):
        return None
    from scripts.finalize_qwen_hardneg_ccg import score_pik
    if backbone == "qwen":
        if arm == "pik":
            checkpoint = {
                43: EXP / "artifacts/natural_visual_verifier/"
                "bicr_baseline_v1/pik/best_model.pt",
                17: EXP / "artifacts/natural_visual_verifier/"
                "pik_seed17_fourgpu_v1/best_model.pt",
                29: EXP / "artifacts/natural_visual_verifier/"
                "pik_seed29_fourgpu_v1/best_model.pt",
            }[seed]
        else:
            ck = {
                43: "bicr_baseline_v1",
                17: "bicr_baseline_seed17_v1",
                29: "bicr_baseline_seed29_v1",
            }[seed]
            checkpoint = (
                EXP
                / "artifacts/natural_visual_verifier"
                / ck
                / arm
                / "best_model.pt"
            )
    else:
        checkpoint = EXP / f"medgemma_probe/bicr_3seed_v1/seed{seed}/{arm}/best_model.pt"
    if not checkpoint.is_file():
        return None
    scored = score_pik(feat, checkpoint)
    keys = sorted(scored)
    return np.asarray([scored[k]["pik_temperature_scaled"] for k in keys], dtype=np.float64)


def convergence(c: np.ndarray, z: np.ndarray, seed: int = 20260726) -> dict:
    """Metric stability as the subset grows, to justify n=1000."""
    rng = np.random.default_rng(seed)
    out = {}
    # Small OOD sets (e.g. the 496-row deduplicated VQA-Med 2019 view)
    # cannot support every nominal checkpoint.  Keep the available checkpoints
    # and always include the full set without sampling beyond the population.
    sizes = sorted({n for n in (250, 500, 750, len(z)) if n <= len(z)})
    for n in sizes:
        vals = []
        for _ in range(200):
            idx = rng.choice(len(z), size=n, replace=False)
            if len(np.unique(z[idx])) < 2:
                continue
            vals.append(M.auroc(c[idx], z[idx]))
        out[str(n)] = {"auroc_mean": float(np.mean(vals)), "auroc_std": float(np.std(vals))}
    return out


def main() -> None:
    import argparse

    global ROOT, TAGS, MANIFESTS, SEMANTIC_LABELS
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="omnimedvqa_v1")
    parser.add_argument("--tags", nargs="+", default=list(TAGS))
    parser.add_argument("--manifest", action="append", default=[], metavar="TAG=PATH",
                        help="manifest supplying the option list for a tag; enables "
                             "compliance accounting for that tag")
    parser.add_argument(
        "--semantic-labels",
        action="store_true",
        help="replace inline exact-match z with audited semantic_labels.jsonl sidecars",
    )
    parser.add_argument(
        "--free-form",
        action="store_true",
        help="label the output as a free-form short-answer OOD evaluation",
    )
    parser.add_argument("--out", default="scores.json")
    args = parser.parse_args()
    ROOT = EXP / "artifacts/natural_visual_verifier" / args.dataset_dir
    TAGS = tuple(args.tags)
    SEMANTIC_LABELS = args.semantic_labels
    if args.manifest:
        MANIFESTS = dict(pair.split("=", 1) for pair in args.manifest)

    result: dict = {
        "schema": (
            "semantic_ood_scores_v1"
            if SEMANTIC_LABELS
            else "free_form_ood_scores_v1"
            if args.free_form
            else "mc_ood_scores_v1"
        ),
        "dataset_dir": args.dataset_dir,
        "correctness_target": (
            "frozen semantic projection sidecar" if SEMANTIC_LABELS
            else "inline normalized exact match"
        ),
        "systems": {},
    }
    semantic_audit = ROOT / "semantic_regrade.audit.json"
    if SEMANTIC_LABELS:
        if not semantic_audit.is_file():
            raise FileNotFoundError(f"semantic protocol audit is missing: {semantic_audit}")
        result["semantic_protocol_audit"] = str(semantic_audit)
    for backbone in ("qwen", "medgemma"):
        for tag in TAGS:
            for method in VERBALIZED:
                seeds = (43,) if method == "base" else SEEDS
                per = []
                for s in seeds:
                    p = ROOT / backbone / (method if tag == "balanced" else f"{tag}/{method}") / f"seed{s}/predictions.jsonl"
                    if not p.is_file():
                        continue
                    r = rows(p)
                    c = np.asarray([x["c"] for x in r], float)
                    z = np.asarray([x["z"] for x in r], int)
                    semantic_detail = {}
                    if SEMANTIC_LABELS:
                        z, semantic_detail = semantic_targets(
                            p.parent / "semantic_labels.jsonl", r
                        )
                    entry = block(c, z)
                    entry.update(semantic_detail)
                    if tag in MANIFESTS:
                        ok = compliant_mask(r, tag)
                        entry["option_compliance"] = float(ok.mean())
                        # same metrics with format failures removed; if they move,
                        # the headline number was partly measuring compliance
                        if ok.sum() >= 2 and len(np.unique(z[ok])) > 1:
                            restricted = block(c[ok], z[ok])
                            entry.update({f"compliant_{k}": v for k, v in restricted.items()})
                    per.append(entry)
                if per:
                    result["systems"][f"{backbone}|{tag}|{method}"] = agg(per)
            for label, fn in (("dualread", dualread_scores), ("bicr", pik_scores)):
                per = []
                for s in SEEDS:
                    got = fn(backbone, tag, s) if label == "dualread" else None
                    if label == "bicr":
                        c = pik_scores(backbone, tag, s)
                        d = dualread_scores(backbone, tag, s)
                        if c is None or d is None:
                            continue
                        got = (c, d[1])
                    if got is None:
                        continue
                    c, z = got
                    c, z = np.asarray(c, float), np.asarray(z, int)
                    meta = cache_rows(backbone, tag, s)
                    semantic_detail = {}
                    if SEMANTIC_LABELS:
                        if len(meta) != len(z):
                            raise ValueError(
                                f"{backbone}/{tag}/seed{s}: feature metadata length mismatch"
                            )
                        semantic_path = (
                            ROOT / backbone / tag / f"seed{s}/dualread/semantic_labels.jsonl"
                        )
                        z, semantic_detail = semantic_targets(semantic_path, meta)
                    entry = block(c, z)
                    entry.update(semantic_detail)
                    if tag in MANIFESTS:
                        # these rows read the actor's cached answer, so their
                        # compliance is that cache's, not the verbalized pass's
                        if len(meta) == len(z):
                            ok = compliant_mask(meta, tag)
                            entry["option_compliance"] = float(ok.mean())
                            if ok.sum() >= 2 and len(np.unique(z[ok])) > 1:
                                entry.update({f"compliant_{k}": v
                                              for k, v in block(c[ok], z[ok]).items()})
                    per.append(entry)
                if per:
                    result["systems"][f"{backbone}|{tag}|{label}"] = agg(per)
    # convergence on the strongest and weakest system we have
    _t = TAGS[0]
    for key in (f"qwen|{_t}|dualread", f"qwen|{_t}|rlvr"):
        parts = key.split("|")
        got = dualread_scores(parts[0], parts[1], 43) if parts[2] == "dualread" else None
        if parts[2] == "rlvr":
            p = ROOT / parts[0] / (f"{parts[1]}/rlvr" if parts[1] != "balanced" else "rlvr") / "seed43/predictions.jsonl"
            if p.is_file():
                r = rows(p)
                got = (np.asarray([x["c"] for x in r], float), np.asarray([x["z"] for x in r], int))
                if SEMANTIC_LABELS:
                    semantic_z, _ = semantic_targets(
                        p.parent / "semantic_labels.jsonl", r
                    )
                    got = (got[0], semantic_z)
        elif got is not None and SEMANTIC_LABELS:
            meta = cache_rows(parts[0], parts[1], 43)
            semantic_z, _ = semantic_targets(
                ROOT / parts[0] / parts[1] / "seed43/dualread/semantic_labels.jsonl",
                meta,
            )
            got = (got[0], semantic_z)
        if got is not None:
            result.setdefault("convergence", {})[key] = convergence(*got)
    (ROOT / args.out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for k, v in sorted(result["systems"].items()):
        a, u, e, b = v["accuracy"], v["auroc"], v["ece15"], v["brier"]
        au = "collapsed" if u["mean"] is None else f'{u["mean"]:.3f}±{u["std"]:.3f}'
        note = f'  [AUROC undefined on {u["n_undefined"]} seed(s)]' if u["n_undefined"] else ""
        tf1 = v.get("tokenized_f1", {}).get("mean")
        tf1_note = "" if tf1 is None else f" token_f1={tf1:.3f}"
        print(f'{k:36s} acc={a["mean"]:.3f} auroc={au:>14s} ece={e["mean"]:.3f} '
              f'brier={b["mean"]:.3f}{tf1_note} '
              f'uniq_c={v["unique_confidence_values"]["mean"]:.1f}{note}')


def agg(per: list[dict]) -> dict:
    out = {}
    metrics = ["accuracy", "auroc", "ece15", "brier",
               "unique_confidence_values", "confidence_mean", "option_compliance",
               "tokenized_f1", "strict_accuracy", "semantic_projection_coverage",
               "semantic_label_change_rate"]
    metrics += [f"compliant_{m}" for m in ("accuracy", "auroc", "ece15", "brier")]
    for m in metrics:
        vals = [p[m] for p in per if p.get(m) is not None]
        if not vals and all(m not in p for p in per):
            continue          # metric not applicable to this system (e.g. balanced tag)
        out[m] = {
            "mean": st.mean(vals) if vals else None,
            "std": st.stdev(vals) if len(vals) > 1 else 0.0,
            "n": len(vals),
            "n_undefined": len(per) - len(vals),
        }
    return out


if __name__ == "__main__":
    main()
