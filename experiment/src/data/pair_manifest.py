"""Frozen real-case pair manifest + fair pair-aware batch plan (pseudocode Alg. 1).

Two frozen objects, both built from the SLAKE *train* manifest ONLY, using
existing gold answers, questions, image ids and metadata -- no new correctness
labels (pseudocode preamble; plan §6.1-§6.2):

  * :func:`build_pair_manifest` -> the legal edge set ``P`` and per-QA ordered
    partner lists ``N(i)`` (Tier-1 exact-question first, Tier-2 audited template
    optional), plus counts and a SHA256 that is frozen before any RL.
  * :func:`build_epoch_plan` -> a deterministic epoch batch plan in which every
    QA appears exactly once, legal pairs are adjacent, and unpaired QAs still
    appear. EVERY method consumes this same ordering (plan §4.5); non-PAIR methods
    ignore the active edges.

Tier-1 exact-question requires the *rendered prompt token ids* to be identical
(spec II-AIC-PC, line 1059). Pass ``render_tokens_fn`` (question_norm -> token id
tuple) to use real token ids; if omitted the builder falls back to ``question_norm``
string equality as a buildable proxy and marks ``tier1_basis="question_norm"`` so
the final frozen manifest is not mistaken for token-verified.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .correct_v2 import canonicalize
from .hashing import sha256_obj


def _h(*args) -> int:
    """Deterministic non-negative integer hash of the arguments."""
    payload = "|".join(str(a) for a in args).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


# --------------------------------------------------------------------------- #
# Nuisance matching (family-specific predicate Match_f and distance d_f)
# --------------------------------------------------------------------------- #

def default_nuisance_match(a: dict, b: dict) -> bool:
    """Frozen default: same modality AND same body_region.

    ``a`` / ``b`` are manifest-record dicts. This is the buildable v1 predicate;
    the family-specific target-nuisance predicate is locked in Phase 0 before the
    Route-B gate (plan §6.1 item 5)."""
    return (a.get("modality") == b.get("modality")
            and a.get("body_region") == b.get("body_region"))


def default_nuisance_distance(a: dict, b: dict) -> float:
    """d_f: 0.0 when nuisance matches exactly, else 1.0 (ordering tie-breaker)."""
    return 0.0 if default_nuisance_match(a, b) else 1.0


@dataclass(frozen=True)
class PairEdge:
    i: int          # index into the ordered train manifest
    j: int          # index into the ordered train manifest (i < j)
    tier: int       # 1 = exact rendered question, 2 = audited template
    dist: float     # d_f nuisance distance


@dataclass
class PairManifest:
    edges: list[PairEdge]
    partners: dict[int, list[int]]      # i -> ordered incident partner indices
    n_records: int
    seed: int
    tier1_basis: str
    counts: dict
    manifest_hash: str


def build_pair_manifest(
    records: Sequence[dict],
    *,
    seed: int,
    nuisance_match: Callable[[dict, dict], bool] = default_nuisance_match,
    nuisance_distance: Callable[[dict, dict], float] = default_nuisance_distance,
    render_tokens_fn: Callable[[dict], tuple] | None = None,
    eligible_families: set[str] | None = None,
    enable_tier2: bool = False,
    template_licenses: Callable[[dict, dict], bool] | None = None,
) -> PairManifest:
    """Build the frozen edge set + ordered partner lists (Alg. 1 lines 23-49).

    ``records`` are manifest-record dicts of the SLAKE train split, in manifest
    order. An edge is legal iff (Alg. 1 lines 31-40):
        different image, same family (& pair-eligible), same answer_type,
        different canonical gold, and family nuisance match; Tier-1 if the
        rendered question tokens match, else Tier-2 if an audited template
        licenses the pair (only when ``enable_tier2``).
    """
    n = len(records)
    # Precompute rendered token keys / canonical golds once.
    if render_tokens_fn is not None:
        tokens = [render_tokens_fn(r) for r in records]
        tier1_basis = "rendered_token_ids"
    else:
        tokens = [r.get("question_norm", "") for r in records]
        tier1_basis = "question_norm"
    golds = [canonicalize(r.get("gold_raw"), r.get("answer_type")) for r in records]

    edges: list[PairEdge] = []
    for i in range(n):
        ri = records[i]
        fi = ri.get("family")
        if eligible_families is not None and fi not in eligible_families:
            continue
        for j in range(i + 1, n):
            rj = records[j]
            if ri.get("image_id") == rj.get("image_id"):
                continue
            if fi != rj.get("family"):
                continue
            if ri.get("answer_type") != rj.get("answer_type"):
                continue
            if golds[i] == golds[j]:                       # golds must differ
                continue
            if not nuisance_match(ri, rj):
                continue
            if tokens[i] == tokens[j]:
                tier = 1
            elif enable_tier2 and template_licenses is not None and template_licenses(ri, rj):
                tier = 2
            else:
                continue
            edges.append(PairEdge(i, j, tier, nuisance_distance(ri, rj)))

    # Ordered partner lists N(i): incident edges sorted by (tier, d_f, hash(s,i,j)).
    partners: dict[int, list[int]] = {i: [] for i in range(n)}
    incident: dict[int, list[PairEdge]] = {i: [] for i in range(n)}
    for e in edges:
        incident[e.i].append(e)
        incident[e.j].append(e)
    for i in range(n):
        inc = incident[i]
        inc.sort(key=lambda e, i=i: (e.tier, e.dist, _h(seed, min(i, _other(e, i)), max(i, _other(e, i)))))
        partners[i] = [_other(e, i) for e in inc]

    counts = _pair_counts(records, edges)
    manifest_hash = sha256_obj({
        "seed": seed,
        "tier1_basis": tier1_basis,
        "edges": [(e.i, e.j, e.tier, e.dist) for e in edges],
    })
    return PairManifest(edges, partners, n, seed, tier1_basis, counts, manifest_hash)


def _other(e: PairEdge, i: int) -> int:
    return e.j if e.i == i else e.i


def _pair_counts(records: Sequence[dict], edges: Sequence[PairEdge]) -> dict:
    pairable_qa, pairable_open, images, open_images = set(), set(), set(), set()
    fams, open_fams, closed_fams = set(), set(), set()
    tier1 = tier1_open = open_total = 0
    for e in edges:
        for idx in (e.i, e.j):
            r = records[idx]
            pairable_qa.add(idx)
            images.add(r.get("image_id"))
            fams.add(r.get("family"))
            is_open = r.get("answer_type") == "open"
            if is_open:
                pairable_open.add(idx)
                open_images.add(r.get("image_id"))
                open_fams.add(r.get("family"))
            else:
                closed_fams.add(r.get("family"))
        if records[e.i].get("answer_type") == "open":
            open_total += 1
            if e.tier == 1:
                tier1_open += 1
        if e.tier == 1:
            tier1 += 1
    return {
        "n_edges": len(edges),
        "pairable_unique_qa": len(pairable_qa),
        "pairable_unique_qa_open": len(pairable_open),
        "unique_images": len(images),
        "unique_images_open": len(open_images),
        "n_families": len(fams),
        "n_families_open": len(open_fams),
        "n_families_closed": len(closed_fams),
        "tier1_edge_share": (tier1 / len(edges)) if edges else 0.0,
        "open_tier1_edge_share": (tier1_open / open_total) if open_total else 0.0,
    }


# --------------------------------------------------------------------------- #
# Pair-aware epoch batch plan (Alg. 1 lines 50-72)
# --------------------------------------------------------------------------- #

@dataclass
class EpochBatch:
    order: list[int]                    # manifest indices, in batch order
    active_edges: list[tuple[int, int]] # (pos_i, pos_j) positions WITHIN this batch


@dataclass
class EpochPlan:
    epoch: int
    seed: int
    batches: list[EpochBatch]
    order_hash: str
    active_edge_hash: str


def build_epoch_plan(manifest: PairManifest, *, epoch: int, batch_size: int) -> EpochPlan:
    """Deterministic epoch plan: each QA once, legal pairs adjacent (Alg. 1 50-72).

    We pack *units* (a matched pair ``[i, j]`` or a singleton ``[i]``) into batches
    without ever splitting a unit, so an active edge always lands wholly inside one
    batch. This realizes "legal pairs adjacent, each QA exactly once, no
    oversampling" (plan §4.5) while keeping edges intact across batch boundaries.
    """
    n = manifest.n_records
    seed = manifest.seed
    # L <- permute(0..n-1; hash(s, epoch))
    order = list(range(n))
    order.sort(key=lambda i: _h(seed, epoch, i))

    used: set[int] = set()
    units: list[list[int]] = []
    for i in order:
        if i in used:
            continue
        j = None
        nbrs = manifest.partners.get(i, [])
        if nbrs:
            off = _h(seed, epoch, i) % len(nbrs)
            for k in range(len(nbrs)):
                cand = nbrs[(off + k) % len(nbrs)]
                if cand not in used:
                    j = cand
                    break
        if j is not None:
            units.append([i, j])
            used.update((i, j))
        else:
            units.append([i])
            used.add(i)

    # Pack units into batches of at most batch_size without splitting a unit.
    batches: list[EpochBatch] = []
    cur_order: list[int] = []
    cur_edges: list[tuple[int, int]] = []
    for unit in units:
        if cur_order and len(cur_order) + len(unit) > batch_size:
            batches.append(EpochBatch(cur_order, cur_edges))
            cur_order, cur_edges = [], []
        base = len(cur_order)
        cur_order.extend(unit)
        if len(unit) == 2:
            cur_edges.append((base, base + 1))
    if cur_order:
        batches.append(EpochBatch(cur_order, cur_edges))

    order_flat = [i for b in batches for i in b.order]
    order_hash = sha256_obj(order_flat)
    active_hash = sha256_obj([
        [(b.order[pi], b.order[pj]) for (pi, pj) in b.active_edges] for b in batches
    ])
    return EpochPlan(epoch, seed, batches, order_hash, active_hash)
