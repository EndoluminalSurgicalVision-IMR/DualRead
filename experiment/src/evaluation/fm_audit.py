"""Family-Marginal audit + pair concordance.

Implements the neutral family-marginal decomposition and the mechanism metrics
exactly as the spec defines them. Naming discipline: a large FM-Share
alone is only a *family-marginal contribution*; the word ``shortcut`` requires
D1-D4 and is NOT decided here.

Concordance kernel:  h(c_p, c_n) = 1[c_p>c_n] + 0.5*1[c_p==c_n].

Exact identities implemented and unit-tested:
    AUC_pool   = w_W*AUC_W + w_B*AUC_B                              (line 860)
    FM-AUROC   = w_W*0.5   + w_B*AUC_B^marg                         (line 908)
    ResidualLift = AUC_pool - FM-AUROC = w_W(AUC_W-0.5) + w_B(AUC_B-AUC_B^marg)
    FM-Excess  = FM-AUROC - 0.5 = w_B(AUC_B^marg - 0.5)             (line 923/931)
    FM-Share   = FM-Excess / TotalExcess  (report only if TotalExcess >= 0.05)

The closed form is the main implementation; a 10,000-permutation Monte Carlo of
FM-AUROC is provided only as a numerical unit test (must agree < 1e-3, line 943).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


def concordance(pos: np.ndarray, neg: np.ndarray) -> float:
    """(#pos>neg + 0.5*#pos==neg) / (|pos||neg|); 0.5 if either side empty."""
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    sn = np.sort(neg)
    less = np.searchsorted(sn, pos, side="left").sum()          # neg strictly < pos
    lesseq = np.searchsorted(sn, pos, side="right").sum()       # neg <= pos
    ties = lesseq - less
    return float((less + 0.5 * ties) / (len(pos) * len(neg)))


@dataclass
class FMDecomposition:
    n: int
    n_pos: int
    n_neg: int
    auc_pool: float
    auc_w: float
    auc_b: float
    auc_b_marg: float
    w_w: float
    w_b: float
    fm_auroc: float
    residual_lift: float
    fm_excess: float
    total_excess: float
    fm_share: float | None            # None when TotalExcess < 0.05
    within_contrib: float             # w_W*(AUC_W-0.5)
    between_contrib: float            # w_B*(AUC_B-0.5)
    n_families: int

    def to_dict(self) -> dict:
        return asdict(self)


def fm_decomposition(c, z, family) -> FMDecomposition | None:
    """Exact within/between decomposition + FM-AUROC closed form."""
    c = np.asarray(c, dtype=np.float64)
    z = np.asarray(z, dtype=np.int64)
    family = np.asarray(family, dtype=object)

    fams = list(dict.fromkeys(family.tolist()))
    N_pos = int((z == 1).sum())
    N_neg = int((z == 0).sum())
    if N_pos == 0 or N_neg == 0:
        return None

    pos_c = {f: c[(family == f) & (z == 1)] for f in fams}
    neg_c = {f: c[(family == f) & (z == 0)] for f in fams}
    all_c = {f: c[family == f] for f in fams}
    n_pos = {f: len(pos_c[f]) for f in fams}
    n_neg = {f: len(neg_c[f]) for f in fams}

    dW = sum(n_pos[f] * n_neg[f] for f in fams)          # |D_W|
    dB = N_pos * N_neg - dW                               # |D_B|

    # AUC_W, AUC_B (observed cell concordance)
    w_numer = sum(n_pos[f] * n_neg[f] * concordance(pos_c[f], neg_c[f]) for f in fams)
    b_numer = 0.0
    bmarg_numer = 0.0
    for f in fams:
        for g in fams:
            if f == g:
                continue
            wfg = n_pos[f] * n_neg[g]
            if wfg == 0:
                continue
            b_numer += wfg * concordance(pos_c[f], neg_c[g])
            bmarg_numer += wfg * concordance(all_c[f], all_c[g])   # M_fg

    auc_w = (w_numer / dW) if dW else 0.5
    auc_b = (b_numer / dB) if dB else 0.5
    auc_b_marg = (bmarg_numer / dB) if dB else 0.5
    w_w = dW / (dW + dB) if (dW + dB) else 0.0
    w_b = 1.0 - w_w
    auc_pool = w_w * auc_w + w_b * auc_b

    fm_auroc = w_w * 0.5 + w_b * auc_b_marg
    residual_lift = auc_pool - fm_auroc
    fm_excess = fm_auroc - 0.5
    total_excess = auc_pool - 0.5
    fm_share = (fm_excess / total_excess) if total_excess >= 0.05 else None

    return FMDecomposition(
        n=len(c), n_pos=N_pos, n_neg=N_neg,
        auc_pool=auc_pool, auc_w=auc_w, auc_b=auc_b, auc_b_marg=auc_b_marg,
        w_w=w_w, w_b=w_b, fm_auroc=fm_auroc, residual_lift=residual_lift,
        fm_excess=fm_excess, total_excess=total_excess, fm_share=fm_share,
        within_contrib=w_w * (auc_w - 0.5), between_contrib=w_b * (auc_b - 0.5),
        n_families=len(fams),
    )


def fm_auroc_permutation(c, z, family, n_perm: int = 10_000, seed: int = 0) -> float:
    """Monte-Carlo FM-AUROC: permute confidence WITHIN each family.

    Used only as a numerical check against the closed form (agreement < 1e-3)."""
    from .metrics import auroc

    c = np.asarray(c, dtype=np.float64)
    z = np.asarray(z, dtype=np.int64)
    family = np.asarray(family, dtype=object)
    rng = np.random.default_rng(seed)
    fams = list(dict.fromkeys(family.tolist()))
    idx_by_fam = {f: np.where(family == f)[0] for f in fams}

    acc = 0.0
    for _ in range(n_perm):
        cc = c.copy()
        for f in fams:
            idx = idx_by_fam[f]
            cc[idx] = c[idx][rng.permutation(len(idx))]
        a = auroc(cc, z)
        acc += 0.5 if a is None else a
    return acc / n_perm


def macro_conditional_auroc(c, z, family) -> dict:
    """Macro-average AUROC over families with both labels (Conditional AUROC).

    NOT the AUC_W of the exact decomposition; reports excluded-family count and QA
    coverage."""
    from .metrics import auroc

    c = np.asarray(c, dtype=np.float64)
    z = np.asarray(z, dtype=np.int64)
    family = np.asarray(family, dtype=object)
    fams = list(dict.fromkeys(family.tolist()))
    vals, covered, excluded = [], 0, 0
    for f in fams:
        m = family == f
        a = auroc(c[m], z[m])
        if a is None:
            excluded += 1
        else:
            vals.append(a)
            covered += int(m.sum())
    return {
        "macro_conditional_auroc": float(np.mean(vals)) if vals else None,
        "families_used": len(vals),
        "families_excluded": excluded,
        "qa_coverage": covered / len(c) if len(c) else 0.0,
    }


# --------------------------------------------------------------------------- #
# Pair concordance: PC / AIC-PC / II-AIC-PC
# --------------------------------------------------------------------------- #

def pair_concordance(edges, c, z) -> dict:
    """PC over discordant matched pairs: h(c_correct, c_wrong).

    ``edges`` is a list of (i, j) index pairs into the eval arrays. Only pairs with
    exactly one correct side are counted."""
    c = np.asarray(c, dtype=np.float64)
    z = np.asarray(z, dtype=np.int64)
    hs = []
    for i, j in edges:
        if z[i] == z[j]:
            continue                      # not discordant
        ci_correct = c[i] if z[i] == 1 else c[j]
        cj_wrong = c[j] if z[i] == 1 else c[i]
        hs.append(1.0 if ci_correct > cj_wrong else (0.5 if ci_correct == cj_wrong else 0.0))
    return {"pc": float(np.mean(hs)) if hs else None, "n_pairs": len(hs)}


def aic_edges(edges, z, answer_canon):
    """Restrict to answer-identity-controlled pairs: z differ AND canon(a) equal."""
    z = np.asarray(z, dtype=np.int64)
    out = []
    for i, j in edges:
        if z[i] != z[j] and answer_canon[i] == answer_canon[j] and answer_canon[i] != "":
            out.append((i, j))
    return out


def ii_aic_edges(edges, z, answer_canon, token_key, image_id, tier=None):
    """II-AIC-PC edges: AIC + identical rendered tokens + different image + Tier-1."""
    z = np.asarray(z, dtype=np.int64)
    out = []
    for k, (i, j) in enumerate(edges):
        if z[i] == z[j]:
            continue
        if answer_canon[i] != answer_canon[j] or answer_canon[i] == "":
            continue
        if token_key[i] != token_key[j]:
            continue
        if image_id[i] == image_id[j]:
            continue
        if tier is not None and tier[k] != 1:
            continue
        out.append((i, j))
    return out


# --------------------------------------------------------------------------- #
# ID -> OOD family-pair shift decomposition (Kitagawa/Oaxaca)
# --------------------------------------------------------------------------- #

def id_ood_shift_decomposition(id_data: dict, ood_data: dict, min_unique_images: int = 5) -> dict:
    """Common-support AUC shift split into composition + conditional.

    Each ``*_data`` dict holds arrays: c, z, family, image_id. A cell (f,g) enters
    confirmatory common support only if BOTH datasets have >= ``min_unique_images``
    unique positive-endpoint images from f and negative-endpoint images from g.
    """
    cells_I, wI = _cell_stats(id_data, min_unique_images)
    cells_O, wO = _cell_stats(ood_data, min_unique_images)
    common = sorted(set(k for k in cells_I if cells_I[k]["support"])
                    & set(k for k in cells_O if cells_O[k]["support"]))

    sI = sum(wI[k] for k in common)
    sO = sum(wO[k] for k in common)
    if sI == 0 or sO == 0:
        return {"error": "no common-support mass", "common_cells": 0}

    C_comp = C_cond = 0.0
    auc_I_cs = auc_O_cs = 0.0
    for k in common:
        twI, twO = wI[k] / sI, wO[k] / sO
        AI, AO = cells_I[k]["A"], cells_O[k]["A"]
        auc_I_cs += twI * AI
        auc_O_cs += twO * AO
        C_comp += 0.5 * (twO - twI) * (AO + AI)
        C_cond += 0.5 * (twO + twI) * (AO - AI)

    return {
        "common_cells": len(common),
        "auc_I_cs": auc_I_cs,
        "auc_O_cs": auc_O_cs,
        "delta_cs": auc_O_cs - auc_I_cs,
        "C_comp": C_comp,
        "C_cond": C_cond,
        "composition_drop": -C_comp,
        "id_common_support_mass": sI,
        "ood_common_support_mass": sO,
        "exploratory": (sI < 0.80 or sO < 0.80),   # exploratory unless both domains carry >= 0.80 common-support mass
    }


def _cell_stats(data: dict, min_unique_images: int):
    c = np.asarray(data["c"], dtype=np.float64)
    z = np.asarray(data["z"], dtype=np.int64)
    family = np.asarray(data["family"], dtype=object)
    image_id = np.asarray(data["image_id"], dtype=object)
    fams = list(dict.fromkeys(family.tolist()))
    N_pos = int((z == 1).sum())
    N_neg = int((z == 0).sum())
    cells, weights = {}, {}
    for f in fams:
        for g in fams:
            pmask = (family == f) & (z == 1)
            nmask = (family == g) & (z == 0)
            npos, nneg = int(pmask.sum()), int(nmask.sum())
            if npos == 0 or nneg == 0:
                continue
            uniq_pos_img = len(set(image_id[pmask].tolist()))
            uniq_neg_img = len(set(image_id[nmask].tolist()))
            cells[(f, g)] = {
                "A": concordance(c[pmask], c[nmask]),
                "support": uniq_pos_img >= min_unique_images and uniq_neg_img >= min_unique_images,
            }
            weights[(f, g)] = (npos * nneg) / (N_pos * N_neg) if (N_pos and N_neg) else 0.0
    return cells, weights
