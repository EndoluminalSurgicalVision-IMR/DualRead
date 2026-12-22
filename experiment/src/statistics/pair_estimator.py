"""Complete test-time dyadic pair estimator: PC / AIC-PC / II-AIC-PC + paired-edge ConfSpan (P0.4).

From a method's evaluation predictions on a *matched* eval manifest,
build the nested discordant edge sets and estimate confidence-discrimination on each, with the
dyadic image-node bootstrap (frozen ``src/statistics/dyadic.py`` machinery), so hub images do not
inflate the effective sample size.

Nested edge sets over matched eval pairs (progressively stricter eligibility):

    P_d   discordant                  z_i != z_j                                        -> PC
    P_AI  answer-identified           P_d  AND canon(gen_a_i) == canon(gen_a_j)          -> AIC-PC
    P_II  image-identified (Tier-1)   P_AI AND token(render q_i)==token(render q_j),     -> II-AIC-PC  (confirmatory)
                                            I_i != I_j
(II-AIC-PC is the only confirmatory paired-edge mechanism metric; PC and AIC-PC are supporting. When the
observable difference between the two sides is only the image, II-AIC-PC>0.5 identifies
IMAGE-CONDITIONED confidence discrimination -- never "causally grounded clinical evidence".)

Two kernels on each edge set (both dyadic-bootstrapped, shared node resamples):
  * **PC / concordance** h = 1[c_correct>c_wrong] + 0.5*1[==]      (spec kernel, reused from dyadic)
  * **paired-edge ConfSpan**   s = c_correct - c_wrong  in [-1, 1]        (signed magnitude of the gap)

Relationship (documented, not assumed): under BINARY confidence collapse (c in {0,1}, the observed
greedy regime) the two are affine-equivalent, ConfSpan = 2*(PC - 0.5); ConfSpan is centred at 0 and
additionally carries graded magnitude when confidence is not binary (sampled decoding / larger
models). Both are reported so the collapse is transparent.

Matched candidate universe: the SAME frozen construction rule used for the train pair manifest
(same family + answer_type, different image, different gold, modality&body_region nuisance match),
applied to the eval records. The broad (AIC) set drops the token-identity requirement; the Tier-1
(II) set adds it. No test/OOD is read by this module; callers pass whichever split's records+preds
(validation for the dry run; the frozen test only at the single zero-touch evaluation).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, Sequence

import numpy as np

from .bootstrap import percentile_ci
from .dyadic import _weighted_pc            # frozen PC kernel (reused for exact parity)


# --------------------------------------------------------------------------- #
# Edge-set construction from matched eval records + one method's predictions
# --------------------------------------------------------------------------- #

def _nuisance_match(a: dict, b: dict) -> bool:
    return (a.get("modality") == b.get("modality")
            and a.get("body_region") == b.get("body_region"))


def build_eval_edge_sets(
    records: Sequence[dict],
    preds: dict,
    *,
    token_key_fn: Callable[[dict], object] | None = None,
) -> dict:
    """Return nested edge sets (index pairs into ``order``) + endpoint images + per-QA (c,z).

    ``records``: eval manifest dicts (need qa_id, family, answer_type, image_id, gold_raw/gold,
    modality, body_region, and question_norm or question for the Tier-1 key).
    ``preds``: {qa_id: {c, z, canon}} where canon is the canonical GENERATED answer.
    ``token_key_fn``: record -> Tier-1 identity key (rendered token ids). Defaults to
    ``question_norm`` string (marked tier1_basis='question_norm'); pass a tokenizing fn for the
    spec-exact token-id basis.
    """
    # keep only records with a prediction, in a stable order
    order = [r for r in records if r["qa_id"] in preds]
    n = len(order)
    c = np.array([float(preds[r["qa_id"]]["c"]) for r in order], dtype=np.float64)
    z = np.array([int(preds[r["qa_id"]]["z"]) for r in order], dtype=np.int64)
    gen = [preds[r["qa_id"]].get("canon", "") for r in order]
    img = [r.get("image_id") for r in order]

    if token_key_fn is not None:
        tkey = [token_key_fn(r) for r in order]
        tier1_basis = "rendered_token_ids"
    else:
        tkey_src = "question_norm" if order and "question_norm" in order[0] else "question"
        tkey = [r.get(tkey_src, "") for r in order]
        tier1_basis = tkey_src

    def gold(r):
        from src.data.correct_v2 import canonicalize
        return canonicalize(r.get("gold_raw", r.get("gold")), r.get("answer_type"))
    golds = [gold(r) for r in order]

    # bucket by (family, answer_type) to keep the O(n^2) matching cheap
    buckets = defaultdict(list)
    for k, r in enumerate(order):
        buckets[(r.get("family"), r.get("answer_type"))].append(k)

    broad, tier1 = [], []
    for _, idxs in buckets.items():
        for a_ in range(len(idxs)):
            for b_ in range(a_ + 1, len(idxs)):
                i, j = idxs[a_], idxs[b_]
                if img[i] == img[j]:
                    continue
                if golds[i] == golds[j]:                 # matched pairs contrast different golds
                    continue
                if not _nuisance_match(order[i], order[j]):
                    continue
                broad.append((i, j))
                if tkey[i] == tkey[j]:
                    tier1.append((i, j))

    def _filter(edges, need_answer_match, need_tier1_set=None):
        out = []
        s1 = set(need_tier1_set) if need_tier1_set is not None else None
        for (i, j) in edges:
            if z[i] == z[j]:                             # discordant only
                continue
            if need_answer_match and (not gen[i] or gen[i] != gen[j]):
                continue
            out.append((i, j))
        return out

    P_d = _filter(broad, need_answer_match=False)
    P_AI = _filter(broad, need_answer_match=True)
    P_II = _filter(tier1, need_answer_match=True)

    def endpoints(edges):
        return [(img[i], img[j]) for (i, j) in edges]

    return {
        "order_qa": [r["qa_id"] for r in order],
        "c": c, "z": z,
        "tier1_basis": tier1_basis,
        "sets": {
            "PC": {"edges": P_d, "endpoint_images": endpoints(P_d)},
            "AIC_PC": {"edges": P_AI, "endpoint_images": endpoints(P_AI)},
            "II_AIC_PC": {"edges": P_II, "endpoint_images": endpoints(P_II)},
        },
        "candidate_counts": {"broad_matched": len(broad), "tier1_matched": len(tier1)},
    }


# --------------------------------------------------------------------------- #
# ConfSpan kernel + dyadic node bootstrap (mirrors frozen pair_dyadic_bootstrap)
# --------------------------------------------------------------------------- #

def _weighted_confspan(edges, weights, c, z):
    """Edge-weighted mean signed confidence gap (c_correct - c_wrong) over discordant edges."""
    num = den = 0.0
    for (i, j), w in zip(edges, weights):
        if w <= 0 or z[i] == z[j]:
            continue
        c_correct = c[i] if z[i] == 1 else c[j]
        c_wrong = c[j] if z[i] == 1 else c[i]
        num += w * (c_correct - c_wrong)
        den += w
    return (num / den) if den > 0 else None


def _dyadic_bootstrap(edges, endpoint_images, c, z, kernel, *, n_boot, seed):
    """Node(image) bootstrap of ``kernel`` over ``edges``; shared machinery for PC and ConfSpan."""
    c = np.asarray(c, dtype=np.float64)
    z = np.asarray(z, dtype=np.int64)
    images = list({im for pair in endpoint_images for im in pair})
    idx = {im: k for k, im in enumerate(images)}
    n_img = len(images)
    rng = np.random.default_rng(seed)
    vals, valid = [], 0
    for _ in range(n_boot):
        if n_img == 0:
            break
        mult = np.bincount(rng.integers(0, n_img, size=n_img), minlength=n_img)
        weights = np.array([mult[idx[a]] * mult[idx[b]] for (a, b) in endpoint_images],
                           dtype=np.float64)
        v = kernel(edges, weights, c, z)
        if v is None:
            continue
        valid += 1
        vals.append(v)
    point = kernel(edges, np.ones(len(edges)), c, z)
    ci = percentile_ci(np.asarray(vals))
    # dyadic degree = edges incident per endpoint image (hub visibility)
    deg = defaultdict(int)
    for a, b in endpoint_images:
        deg[a] += 1
        deg[b] += 1
    degvals = np.array(list(deg.values())) if deg else np.array([0])
    return {
        "point": point,
        "unique_endpoint_images": n_img,
        "n_edges": len(edges),
        "valid_replicates": valid,
        "valid_fraction": (valid / n_boot) if n_boot else 0.0,
        "ci": ci,
        "ci_halfwidth": (None if ci["lo"] is None else 0.5 * (ci["hi"] - ci["lo"])),
        "dyadic_degree_max": int(degvals.max()),
        "dyadic_degree_mean": float(degvals.mean()),
        "n_boot": n_boot,
    }


# --------------------------------------------------------------------------- #
# Full estimator
# --------------------------------------------------------------------------- #

POWER_CI_HALFWIDTH_GATE = 0.05        # II-AIC dyadic power: expected 95% CI half-width <= 0.05


def estimate_all(records, preds, *, n_boot: int = 10_000, seed: int = 0,
                 token_key_fn=None, answer_type: str | None = None) -> dict:
    """PC / AIC-PC / II-AIC-PC + paired-edge ConfSpan on each set, with dyadic CIs and the power gate.

    ``answer_type`` (None/'open'/'closed'): restrict to that stratum. Per spec, only OPEN
    II-AIC-PC supports the mechanism-novelty claim; closed II-AIC-PC is a trivial image-conditioning
    sanity check (discordant closed correctness implies same generated answer)."""
    if answer_type is not None:
        records = [r for r in records if r.get("answer_type") == answer_type]
    built = build_eval_edge_sets(records, preds, token_key_fn=token_key_fn)
    c, z = built["c"], built["z"]
    out = {"tier1_basis": built["tier1_basis"], "candidate_counts": built["candidate_counts"],
           "metrics": {}}
    for name, s in built["sets"].items():
        e, ei = s["edges"], s["endpoint_images"]
        pc = _dyadic_bootstrap(e, ei, c, z, _weighted_pc, n_boot=n_boot, seed=seed)
        cs = _dyadic_bootstrap(e, ei, c, z, _weighted_confspan, n_boot=n_boot, seed=seed)
        powered = (pc["ci_halfwidth"] is not None and pc["ci_halfwidth"] <= POWER_CI_HALFWIDTH_GATE
                   and pc["n_edges"] > 0)
        out["metrics"][name] = {
            "concordance": pc,             # PC / AIC-PC / II-AIC-PC value in [0,1]
            "confspan": cs,                # paired-edge ConfSpan value in [-1,1]
            "n_edges": pc["n_edges"],
            "unique_endpoint_images": pc["unique_endpoint_images"],
            "ci_halfwidth_gate": POWER_CI_HALFWIDTH_GATE,
            "powered_by_ci_halfwidth": bool(powered),
            "verdict": ("powered" if powered else
                        ("no_edges" if pc["n_edges"] == 0 else "UNDERPOWERED_mechanism_unverified")),
        }
    out["confirmatory_metric"] = "II_AIC_PC"
    out["note"] = ("II-AIC-PC is the confirmatory paired-edge mechanism metric. If II-AIC-PC is "
                   "underpowered, the mechanism is 'unverified' -- a looser PC MUST NOT be "
                   "substituted. ConfSpan=2*(PC-0.5) under binary confidence; it adds graded "
                   "magnitude only when confidence is non-binary. Image-conditioned, NOT causal.")
    return out


def estimate_ii_aic_pc_only(records, preds, *, n_boot: int = 10_000, seed: int = 0,
                            token_key_fn=None, answer_type: str | None = None) -> dict:
    """Efficient strict residual-set estimate for the confidence battery.

    This is mathematically the ``II_AIC_PC`` entry of :func:`estimate_all`, but it does not
    spend bootstrap work on the broader PC/AIC-PC supporting sets.  The frozen edge builder,
    concordance kernel, confidence-span kernel, and dyadic image-node resampling are unchanged.
    """
    if answer_type is not None:
        records = [r for r in records if r.get("answer_type") == answer_type]
    built = build_eval_edge_sets(records, preds, token_key_fn=token_key_fn)
    c, z = built["c"], built["z"]
    strict = built["sets"]["II_AIC_PC"]
    edges, endpoints = strict["edges"], strict["endpoint_images"]
    pc = _dyadic_bootstrap(edges, endpoints, c, z, _weighted_pc,
                           n_boot=n_boot, seed=seed)
    span = _dyadic_bootstrap(edges, endpoints, c, z, _weighted_confspan,
                             n_boot=n_boot, seed=seed)
    candidate_n = int(built["candidate_counts"]["tier1_matched"])
    powered = (pc["ci_halfwidth"] is not None
               and pc["ci_halfwidth"] <= POWER_CI_HALFWIDTH_GATE
               and pc["n_edges"] > 0)
    return {
        "metric": "II_AIC_PC",
        "tier1_basis": built["tier1_basis"],
        "answer_type": answer_type or "overall",
        "tier1_candidate_edges": candidate_n,
        "eligible_edges": int(pc["n_edges"]),
        "trigger_rate": (float(pc["n_edges"] / candidate_n) if candidate_n else None),
        "unique_endpoint_images": int(pc["unique_endpoint_images"]),
        "concordance": pc,
        "confspan": span,
        "powered_by_ci_halfwidth": bool(powered),
        "verdict": ("powered" if powered else
                    ("no_edges" if pc["n_edges"] == 0
                     else "UNDERPOWERED_mechanism_unverified")),
    }
