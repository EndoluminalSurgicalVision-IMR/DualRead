"""verl_adapter: the COMMON-protocol reward for the VL-Calibration fork (PROTOCOL E1/E2).

Makes the fork's ``reward_type=batch`` interface use OUR shared parser + correct_v2 + reward.
Method + all paired-edge-dependent modes are selected by ``REWARD_METHOD``; each has a distinct reward
identity (written to protocol_compliance). Reward math is byte-for-byte our offline stack.

Modes (frozen):
    rlvr               R = z + R_fmt                               (lambda_cal=0)
    rlcr               R = z - (c-z)^2 + R_fmt                      (lambda_cal=1)
    lambda_pair_zero   == rlcr (numerical parity control)
    pair               R = z - (c-z)^2 + lambda_pair*kappa + R_fmt  centered, same-answer Omega
    correctness_offset pair term = 1[|Omega|>=m]*(2z-1)/2          (spec L1213; confidence deleted)
    remove_same_answer centered kappa, Omega = discordant correctness only (spec L1218)
    random_pair        centered kappa + same-answer (spec L1215)   } differ from `pair` ONLY by
    no_nuisance        centered kappa + same-answer (spec L1216)    } the pairing MANIFEST, not
    same_gold          centered kappa + same-answer (spec L1217)    } the reward math
    paired_fixed         fixed candidate at both natural-case endpoints; finite confidence margin
    paired_hinge            natural QA + on-policy same-answer saturated raw-confidence hinge

E0 metadata (uid/pair_id/partner_id/qa_id/answer_type/loss_weight/is_padding) rides on the
DataProto non_tensor_batch and is forwarded by the reward manager into each reward_input. A
paired-edge family run FAILS CLOSED if that metadata is absent (never silently degrades to RLCR).
Padding rows (loss_weight 0) are never graded, never enter Omega, never counted in stats.
Partner z/c are plain Python floats -> stop-gradient. Each row's pair term is computed once.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_EXP_ROOT = Path(__file__).resolve().parents[2]
if str(_EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT))

from src.rewards.common import grade_rollout, kappa, CONF_CLIP_EPS  # noqa: E402
from src.protocol.paired_hinge import (                                     # noqa: E402
    HINGE_DELTA, batch_global_step, lambda_pair_at_step, saturated_hinge_score,
)

# mode -> (lambda_cal, lambda_pair_default, pair_score, require_same_answer, pairing_manifest)
# pair_score in {"none","centered","offset"}; pairing_manifest documents which schedule a
# control needs (identity only; the schedule is built C/D-side, not here).
_MODES = {
    "rlvr":              (0.0, 0.0, "none",     False, "standard"),
    "rlcr":              (1.0, 0.0, "none",     False, "standard"),
    "lambda_pair_zero":  (1.0, 0.0, "centered", True,  "standard"),
    "pair":              (1.0, 0.5, "centered", True,  "standard"),
    "correctness_offset":(1.0, 0.5, "offset",   True,  "standard"),
    "remove_same_answer":(1.0, 0.5, "centered", False, "standard"),
    "random_pair":       (1.0, 0.5, "centered", True,  "random"),
    "no_nuisance":       (1.0, 0.5, "centered", True,  "no_nuisance"),
    "same_gold":         (1.0, 0.5, "centered", True,  "same_gold"),
    "paired_fixed":        (1.0, 1.0, "fixed_margin", False, "standard"),
    "paired_hinge":           (1.0, 0.5, "saturated_hinge", True, "standard"),
    # Track B, faithful-adapted. NOT a paired-edge family reward: it uses the native
    # VL-Calibration dual-confidence output + frozen harmonic aggregation and is scored by a
    # dedicated early-return branch in compute_score. The tuple params below are inert for VL
    # (it is not in _PAIRED_FAMILY, so no pair term, no PAIR metadata requirement). Its
    # constitutive mechanism (token-shaping + vision-KL + KL 1e-4) is trainer-side, wired by
    # the Track-B launcher, not here.
    "vl_calibration":    (1.0, 0.0, "none",     False, "standard"),
    # Track B, calibration-DCPO. Shared output contract + shared grader; its
    # constitutive mechanism is the SEGMENTED credit, which lives in the trainer
    # (adv_estimator=confidence) -- this module only emits the two reward streams.
    "dcpo":              (1.0, 0.0, "none",     False, "standard"),
}
_PAIRED_FAMILY = {"pair", "correctness_offset", "remove_same_answer", "random_pair",
                "no_nuisance", "same_gold", "lambda_pair_zero", "paired_fixed", "paired_hinge"}

_METHOD = os.environ.get("REWARD_METHOD", "rlcr").lower()
if _METHOD not in _MODES:
    raise ValueError(
        f"unknown REWARD_METHOD={_METHOD!r}; refusing silent fallback to pointwise RLCR")
_LAMBDA_CAL, _LP_DEFAULT, _PAIRED_SCORE, _REQUIRE_SAME_ANS, _PAIRED_PAIRING = _MODES[_METHOD]
_LAMBDA_PAIR = float(os.environ.get("PAIRED_LAMBDA_PAIR", str(_LP_DEFAULT)))
_PAIRED_T = float(os.environ.get("PAIRED_TEMPERATURE", "1.0"))
_MIN_PARTNERS = int(os.environ.get("PAIRED_MIN_PARTNERS", "2"))
_FIXED_MARGIN = float(os.environ.get("PAIRED_FIXED_MARGIN", "0.5"))
_HINGE_DELTA = float(os.environ.get("PAIRED_HINGE_DELTA", str(HINGE_DELTA)))
# A v2 paired-edge family run must have the explicit phase + metadata contract wired.  The historical
# CPU-fixture bypass is deliberately rejected: a disabled contract is indistinguishable from a
# formal launcher mistake.
_REQUIRE_META = os.environ.get("PAIRED_REQUIRE_META", "1") == "1"
if _METHOD in _PAIRED_FAMILY and not _REQUIRE_META:
    raise ValueError(
        "PAIRED_REQUIRE_META=0 is forbidden for paired-edge family methods; use explicit "
        "protocol_phase and complete fixture metadata")

# populated each call for the 9-check / smoke logging
LAST_PAIRED_LOG: dict = {}


def _omega(a, partners):
    """Eligible partner rollouts for row ``a``: discordant correctness, and (unless the mode
    drops it) the same canonical generated answer. Padding partners already excluded."""
    out = []
    for b in partners:
        if a.z == b.z:
            continue
        if _REQUIRE_SAME_ANS and not (a.answer_canon == b.answer_canon and a.answer_canon != ""):
            continue
        out.append(b)
    return out


def _pair_terms(graded, meta):
    """r_pair per row. ``graded[i]`` is None for padding (excluded). Groups by uid, matches the
    two uids sharing a pair_id, computes the symmetric term over each row's Omega."""
    n = len(graded)
    r_pair = [0.0] * n
    rows_by_uid: dict = {}
    pid_by_uid: dict = {}
    for i in range(n):
        if graded[i] is None:                       # padding: never grouped
            continue
        uid = meta["uid"][i]
        rows_by_uid.setdefault(uid, []).append(i)
        pid_by_uid.setdefault(uid, meta["pair_id"][i])

    uids_by_pid: dict = {}
    for uid, pid in pid_by_uid.items():
        if pid is not None and str(pid) != "" and str(pid) != "-1":
            uids_by_pid.setdefault(str(pid), []).append(uid)

    active_edges = 0
    omega_sizes: list = []
    cross_total = cross_same_answer = cross_discordant = cross_eligible = 0
    pair_rollout_indices = set()
    for pid, uid_list in uids_by_pid.items():
        if len(uid_list) != 2:
            continue                                # only clean 2-endpoint edges
        ua, ub = uid_list
        A, B = rows_by_uid[ua], rows_by_uid[ub]
        pair_rollout_indices.update(A)
        pair_rollout_indices.update(B)
        for ai in A:
            for bi in B:
                cross_total += 1
                ga, gb = graded[ai], graded[bi]
                same = bool(ga.answer_canon and ga.answer_canon == gb.answer_canon)
                discordant = ga.z != gb.z
                cross_same_answer += int(same)
                cross_discordant += int(discordant)
                cross_eligible += int(same and discordant)
        edge_active = False
        for this, other in ((A, B), (B, A)):
            partners = [graded[h] for h in other]
            for gi in this:
                a = graded[gi]
                omega = _omega(a, partners)
                omega_sizes.append(len(omega))
                if len(omega) >= _MIN_PARTNERS:
                    edge_active = True
                    if _PAIRED_SCORE == "offset":
                        # spec L1213: kappa^const = 1[|Omega|>=m]*(2z-1)/2 (confidence deleted)
                        r_pair[gi] = (2.0 * a.z - 1.0) / 2.0
                    elif _PAIRED_SCORE == "saturated_hinge":
                        r_pair[gi] = sum(
                            saturated_hinge_score(a.z, b.z, a.c, b.c, _HINGE_DELTA)
                            for b in omega
                        ) / len(omega)
                    else:                            # centered kappa = sigmoid(margin)-0.5
                        r_pair[gi] = sum(kappa(a.z, b.z, a.c, b.c, _PAIRED_T, CONF_CLIP_EPS)
                                         for b in omega) / len(omega)
        if edge_active:
            active_edges += 1

    nz = [v for v in r_pair if v != 0.0]
    LAST_PAIRED_LOG.clear()
    LAST_PAIRED_LOG.update({
        "method": _METHOD, "pair_score": _PAIRED_SCORE, "require_same_answer": _REQUIRE_SAME_ANS,
        "pairing_manifest": _PAIRED_PAIRING, "lambda_pair": _LAMBDA_PAIR,
        "n_rows": n, "n_uids": len(rows_by_uid), "n_pair_ids": len(uids_by_pid),
        "active_edges": active_edges,
        "omega_mean": (sum(omega_sizes) / len(omega_sizes)) if omega_sizes else 0.0,
        "omega_min": min(omega_sizes) if omega_sizes else 0,
        "omega_max": max(omega_sizes) if omega_sizes else 0,
        "pair_term_nonzero": len(nz),
        "pair_term_mean": (sum(nz) / len(nz)) if nz else 0.0,
        "pair_term_min": min(nz) if nz else 0.0,
        "pair_term_max": max(nz) if nz else 0.0,
        "hinge_delta": _HINGE_DELTA if _PAIRED_SCORE == "saturated_hinge" else None,
        "cross_endpoint_rollout_pairs": cross_total,
        "cross_endpoint_same_answer_rate": (
            cross_same_answer / cross_total if cross_total else 0.0),
        "cross_endpoint_discordant_rate": (
            cross_discordant / cross_total if cross_total else 0.0),
        "cross_endpoint_eligible_rate": (
            cross_eligible / cross_total if cross_total else 0.0),
        "pair_answer_empty_rate": (
            sum(not graded[i].answer_canon for i in pair_rollout_indices)
            / len(pair_rollout_indices) if pair_rollout_indices else 0.0),
        "pair_hedge_rate": (
            sum(any(term in graded[i].answer_canon for term in
                    ("cannot be determined", "unknown", "uncertain", "not sure"))
                for i in pair_rollout_indices) / len(pair_rollout_indices)
            if pair_rollout_indices else 0.0),
        "zero_activation_reason": None if active_edges else
            ("no eligible Omega (discordant correctness"
             + (" + same-answer" if _REQUIRE_SAME_ANS else "") + f") with >= {_MIN_PARTNERS} partners"),
    })
    return r_pair


def _fixed_margin_pair_terms(graded, meta):
    """Dense, outcome-independent paired-edge centered objective.

    For a frozen candidate that is correct at exactly one endpoint, target a finite
    confidence difference rather than an unbounded logit margin.  Every valid partner
    rollout participates; generated answer surface form never controls eligibility.
    """
    n = len(graded)
    r_pair = [0.0] * n
    rows_by_uid: dict = {}
    pid_by_uid: dict = {}
    for i, g in enumerate(graded):
        if g is None:
            continue
        uid = meta["uid"][i]
        rows_by_uid.setdefault(uid, []).append(i)
        pid_by_uid.setdefault(uid, meta["pair_id"][i])

    uids_by_pid: dict = {}
    for uid, pid in pid_by_uid.items():
        if pid is not None and str(pid) not in ("", "-1"):
            uids_by_pid.setdefault(str(pid), []).append(uid)

    active_edges = 0
    active_rows = 0
    for pid, uid_list in uids_by_pid.items():
        if len(uid_list) != 2:
            continue
        ua, ub = uid_list
        A, B = rows_by_uid[ua], rows_by_uid[ub]
        raw_candidates = [meta["candidate_answer"][i] for i in A + B]
        candidates = {str(value) for value in raw_candidates}
        objectives = {str(meta["pair_objective"][i]) for i in A + B}
        # SLAKE legitimately uses the text ``"None"`` as an answer.  Check the raw
        # metadata so that this natural answer is not conflated with Python ``None``.
        if (len(candidates) != 1 or any(value is None for value in raw_candidates)
                or any(str(value) == "" for value in raw_candidates)):
            raise ValueError(f"paired_fixed {pid}: endpoints do not share one frozen candidate")
        if objectives != {"paired_fixed_candidate_v1"}:
            raise ValueError(f"paired_fixed {pid}: wrong objective identity {objectives}")
        za = {int(meta["candidate_correct"][i]) for i in A}
        zb = {int(meta["candidate_correct"][i]) for i in B}
        if len(za) != 1 or len(zb) != 1 or next(iter(za)) == next(iter(zb)):
            raise ValueError(f"paired_fixed {pid}: candidate correctness is not endpoint-discordant")

        for this, other in ((A, B), (B, A)):
            partner_c = [graded[h].c for h in other if graded[h] is not None]
            if not partner_c:
                continue
            mean_partner = sum(partner_c) / len(partner_c)
            for gi in this:
                sign = 1.0 if int(meta["candidate_correct"][gi]) == 1 else -1.0
                observed_margin = graded[gi].c - mean_partner
                r_pair[gi] = -((observed_margin - sign * _FIXED_MARGIN) ** 2)
                active_rows += 1
        active_edges += 1

    LAST_PAIRED_LOG.clear()
    LAST_PAIRED_LOG.update({
        "method": _METHOD,
        "pair_score": "fixed_margin",
        "pairing_manifest": _PAIRED_PAIRING,
        "lambda_pair": _LAMBDA_PAIR,
        "fixed_margin": _FIXED_MARGIN,
        "n_rows": n,
        "n_uids": len(rows_by_uid),
        "n_pair_ids": len(uids_by_pid),
        "active_edges": active_edges,
        "active_rows": active_rows,
        "pair_term_nonzero": sum(v != 0.0 for v in r_pair),
        "pair_term_mean": (sum(r_pair) / active_rows) if active_rows else 0.0,
        "zero_activation_reason": None if active_edges else "no valid fixed-candidate edge",
    })
    return r_pair


def _answer_type(meta, i):
    at = meta.get("answer_type", [None] * len(next(iter(meta.values()))))[i] if meta else None
    return at if at in ("open", "closed") else "open"


# Pair diagnostics are logged for every row so the reward-manager schema is identical across
# methods; for VL (no pairing) they are constant zeros.
_ZERO_PAIRED_DIAG = {
    "pair_active_edges_batch": 0.0, "pair_zero_activation_batch": 1.0,
    "pair_omega_mean_batch": 0.0, "pair_cross_same_answer_rate_batch": 0.0,
    "pair_cross_discordant_rate_batch": 0.0, "pair_cross_eligible_rate_batch": 0.0,
    "pair_answer_empty_rate_batch": 0.0, "pair_hedge_rate_batch": 0.0,
}


def _dcpo_scores(reward_inputs, meta, is_pad):
    """calibration-DCPO reward streams (Track B).

    Emits the two components UN-normalized, mirroring upstream's split of responsibility:
    the reward manager/estimator owns group normalization and the token-level splice, this
    owns the reward definition.

        accuracy stream    : z + R_fmt
        hybrid group target: target_g = gamma*z_g + (1-gamma)*mean_g(z)     (gamma = 0.5)
        calibration stream : -coef * (c_g - target_g)^2                     (coef  = 0.5)

    PAPER semantics (approved 2026-07-21): the accuracy stream drives the reasoning/answer
    tokens and the calibration stream drives the confidence tokens. The released upstream
    implementation assigns these two streams to the opposite token spans; that discrepancy is
    disclosed in the paper rather than reproduced. Placement is done by the reward manager
    (calibration at the confidence boundary, accuracy elsewhere), which is what makes the
    frozen `confidence` advantage estimator produce the paper's assignment.
    """
    from src.rewards.dcpo import CALIBRATION_COEF, GROUP_TARGET_GAMMA

    n = len(reward_inputs)
    graded = [None if is_pad(i)
              else grade_rollout(ri["response"], ri["ground_truth"], _answer_type(meta, i))
              for i, ri in enumerate(reward_inputs)]

    # group by uid: the hybrid target needs the prompt-group mean accuracy
    rows_by_uid: dict = {}
    for i, g in enumerate(graded):
        if g is not None:
            rows_by_uid.setdefault(meta["uid"][i], []).append(i)
    z_bar = {uid: sum(graded[i].z for i in rows) / len(rows)
             for uid, rows in rows_by_uid.items()}

    scores = []
    accs, cals, zs = [], [], []
    for i, g in enumerate(graded):
        if g is None:
            scores.append({"overall": 0.0, "accuracy": 0.0, "confidence": 0.0, "brier": 0.0,
                           "format": 0.0, "pair_term": 0.0, "answer_valid": 0.0,
                           "confidence_valid": 0.0, "fixed_candidate_row": 0.0,
                           "answer_stream": 0.0, "confidence_stream": 0.0,
                           "dcpo_accuracy": 0.0, "dcpo_calibration": 0.0,
                           "effective_lambda_pair": 0.0, "is_padding": 1.0, **_ZERO_PAIRED_DIAG})
            continue
        target = (GROUP_TARGET_GAMMA * g.z
                  + (1.0 - GROUP_TARGET_GAMMA) * z_bar[meta["uid"][i]])
        acc_r = float(g.z + g.fmt)
        cal_r = float(-CALIBRATION_COEF * (g.c - target) ** 2)
        scores.append({
            "overall": acc_r + cal_r, "accuracy": float(g.z), "confidence": float(g.c),
            "brier": float(-((g.c - g.z) ** 2)), "format": float(g.fmt), "pair_term": 0.0,
            "fixed_candidate_row": 0.0,
            "answer_stream": acc_r, "confidence_stream": cal_r,
            "dcpo_accuracy": acc_r, "dcpo_calibration": cal_r,
            "effective_lambda_pair": 0.0,
            "answer_valid": float(g.answer_valid),
            "confidence_valid": float(g.confidence_valid),
            "is_padding": 0.0, **_ZERO_PAIRED_DIAG,
        })
        accs.append(acc_r); cals.append(cal_r); zs.append(float(g.z))

    LAST_PAIRED_LOG.clear()
    LAST_PAIRED_LOG.update({
        "method": "dcpo", "protocol_phase": "train", "n_rows": n, "n_scored": len(accs),
        "acc_reward_mean": (sum(accs) / len(accs)) if accs else 0.0,
        "cal_reward_mean": (sum(cals) / len(cals)) if cals else 0.0,
        "accuracy_mean": (sum(zs) / len(zs)) if zs else 0.0,
        "gamma": GROUP_TARGET_GAMMA, "calibration_coef": CALIBRATION_COEF,
        "n_groups": len(rows_by_uid), "reason": "dcpo_segmented_streams",
    })
    print(f"[dcpo-contract] rows={n} scored={len(accs)} groups={len(rows_by_uid)} "
          f"acc_r={LAST_PAIRED_LOG['acc_reward_mean']:.4f} "
          f"cal_r={LAST_PAIRED_LOG['cal_reward_mean']:.4f} "
          f"acc={LAST_PAIRED_LOG['accuracy_mean']:.4f}", flush=True)
    return scores


def _vl_calibration_scores(reward_inputs, meta, is_pad):
    """Track-B VL-Calibration scalar reward. Uses the native dual-confidence
    output + frozen harmonic aggregation via the single-source-of-truth `_score_one`
    (src/rewards/vl_calibration_medvqa). Returns the same per-row `scores` schema as the
    PAIR path so E3 evidence / reward logging are unchanged. Token-shaping and vision-KL are
    trainer-side (fork), not part of this scalar reward."""
    from src.rewards import vl_calibration_medvqa as _vlmod

    active_indices = [index for index in range(len(reward_inputs)) if not is_pad(index)]
    active_records = [
        {
            "response": reward_inputs[index]["response"],
            "ground_truth": reward_inputs[index]["ground_truth"],
            "answer_type": _answer_type(meta, index),
            "vision_entropy": reward_inputs[index].get("vision_entropy"),
            "vision_kl": reward_inputs[index].get("vision_kl"),
        }
        for index in active_indices
    ]
    active_rewards, active_graded = _vlmod.score_records(active_records)
    active_by_index = {
        index: (reward, info)
        for index, reward, info in zip(active_indices, active_rewards, active_graded)
    }

    scores = []
    accs, confs, rewards_all, fmt_ok = [], [], [], []
    soft_label_valid = []
    for i, ri in enumerate(reward_inputs):
        if is_pad(i):
            scores.append({"overall": 0.0, "accuracy": 0.0, "confidence": 0.0, "brier": 0.0,
                           "format": 0.0, "pair_term": 0.0, "answer_valid": 0.0,
                           "confidence_valid": 0.0, "fixed_candidate_row": 0.0,
                           "answer_stream": 0.0, "confidence_stream": 0.0,
                           "effective_lambda_pair": 0.0, "is_padding": 1.0,
                           **_ZERO_PAIRED_DIAG})
            continue
        r, info = active_by_index[i]
        z, c, fmt = float(info["z"]), float(info["c"]), float(info["fmt"])
        scores.append({
            "overall": float(r), "accuracy": z, "confidence": c,
            "brier": float(-((c - z) ** 2)), "format": fmt, "pair_term": 0.0,
            "fixed_candidate_row": 0.0,
            "answer_stream": z, "confidence_stream": float(r) - z,
            "effective_lambda_pair": 0.0,
            "answer_valid": float(info["answer_valid"]),
            "confidence_valid": float(info["confidence_valid"]),
            "is_padding": 0.0, **_ZERO_PAIRED_DIAG,
        })
        accs.append(z); confs.append(c); rewards_all.append(float(r))
        fmt_ok.append(1.0 if info["confidence_valid"] and info["answer_valid"] else 0.0)
        soft_label_valid.append(float(info["soft_label"] is not None))

    LAST_PAIRED_LOG.clear()
    LAST_PAIRED_LOG.update({
        "method": "vl_calibration", "protocol_phase": "train",
        "n_rows": len(reward_inputs), "n_scored": len(rewards_all),
        "reward_mean": (sum(rewards_all) / len(rewards_all)) if rewards_all else 0.0,
        "accuracy_mean": (sum(accs) / len(accs)) if accs else 0.0,
        "confidence_mean": (sum(confs) / len(confs)) if confs else 0.0,
        "native_format_valid_rate": (sum(fmt_ok) / len(fmt_ok)) if fmt_ok else 0.0,
        "soft_label_valid_rate": (
            sum(soft_label_valid) / len(soft_label_valid) if soft_label_valid else 0.0
        ),
        "reason": "vl_native_batch_visual_soft_label",
    })
    print(f"[vl-contract] vl_calibration rows={len(reward_inputs)} scored={len(rewards_all)} "
          f"reward_mean={LAST_PAIRED_LOG['reward_mean']:.4f} "
          f"acc_mean={LAST_PAIRED_LOG['accuracy_mean']:.4f} "
          f"fmt_ok={LAST_PAIRED_LOG['native_format_valid_rate']:.3f} "
          f"soft_label_ok={LAST_PAIRED_LOG['soft_label_valid_rate']:.3f}", flush=True)

    # Diagnostic only (env-gated, off in real runs): dump raw completions so we can tell a
    # truncated generation apart from one that simply ignored the native format.
    _dump_path = os.environ.get("VL_DUMP_SAMPLES")
    if _dump_path:
        try:
            import json as _json
            with open(_dump_path, "w") as _fh:
                for _ri in reward_inputs[:8]:
                    _txt = _ri.get("response") or ""
                    _fh.write(_json.dumps({
                        "n_chars": len(_txt),
                        "has_boxed": "\\boxed{" in _txt,
                        "has_conf_block": "vision_confidence" in _txt,
                        "ends_with": _txt[-120:],
                        "text": _txt[:4000],
                    }) + "\n")
        except Exception as _exc:
            print(f"[vl-contract] sample dump failed: {_exc}", flush=True)
    return scores


def compute_score(reward_inputs):
    if not isinstance(reward_inputs, list):
        raise ValueError("Use reward_type=batch for the verl_adapter reward.")

    # Per-call reset prevents validation / lambda=0 from exposing a stale prior training log.
    LAST_PAIRED_LOG.clear()

    # E0: assemble the per-row metadata columns from whatever the reward manager forwarded.
    keys = ("protocol_phase", "split", "schedule_row_id", "epoch", "uid", "pair_id",
            "partner_id", "qa_id", "image_id", "family_id", "answer_type", "loss_weight",
            "is_padding", "pair_eligible", "pair_objective", "candidate_answer",
            "candidate_correct", "confidence_only")
    meta = {k: [ri.get(k) for ri in reward_inputs] for k in keys}

    # PAIR batch identity is explicit.  Never infer validation from all-absent metadata: that
    # would let a formal train loader bug silently degrade PAIR to pointwise RLCR.
    protocol_phase = None
    if _METHOD in _PAIRED_FAMILY:
        from src.protocol.dataproto_contract import validate_pair_batch_identity
        protocol_phase = validate_pair_batch_identity(reward_inputs)

    def _is_pad(i):
        return bool(meta["is_padding"][i]) or (meta["loss_weight"][i] == 0.0
                                               and meta["is_padding"][i] is not None)

    # Track B: VL-Calibration scores its native dual-confidence output pointwise and never
    # touches the PAIR path (no active edges, no PAIR metadata contract).
    if _METHOD == "vl_calibration":
        return _vl_calibration_scores(reward_inputs, meta, _is_pad)

    # Track B: DCPO shares the output contract and grader; only the two reward streams and
    # their token-level placement differ (the splice itself is the trainer's estimator).
    if _METHOD == "dcpo":
        return _dcpo_scores(reward_inputs, meta, _is_pad)

    graded = [None if _is_pad(i)
              else grade_rollout(ri["response"], ri["ground_truth"], _answer_type(meta, i))
              for i, ri in enumerate(reward_inputs)]

    r_pair = [0.0] * len(graded)
    if _METHOD in _PAIRED_FAMILY and protocol_phase == "validation":
        LAST_PAIRED_LOG.update({
            "method": _METHOD,
            "protocol_phase": "validation",
            "n_rows": len(graded),
            "pair_term_nonzero": 0,
            "pair_term_mean": 0.0,
            "pair_term_min": 0.0,
            "pair_term_max": 0.0,
            "reason": "validation_pointwise_only",
        })
        print("[pair-contract] protocol_phase=validation pair_term=0 "
              "reason=validation_pointwise_only", flush=True)
    elif _LAMBDA_PAIR != 0.0 and _METHOD in _PAIRED_FAMILY:
        r_pair = (_fixed_margin_pair_terms(graded, meta) if _METHOD == "paired_fixed"
                  else _pair_terms(graded, meta))
        LAST_PAIRED_LOG["protocol_phase"] = "train"
        LAST_PAIRED_LOG["reason"] = (
            "training_pair_active" if LAST_PAIRED_LOG.get("active_edges", 0) > 0
            else LAST_PAIRED_LOG.get("zero_activation_reason", "training_no_active_pair"))
    elif _METHOD in _PAIRED_FAMILY:
        LAST_PAIRED_LOG.update({
            "method": _METHOD,
            "protocol_phase": "train",
            "n_rows": len(graded),
            "pair_term_nonzero": 0,
            "pair_term_mean": 0.0,
            "pair_term_min": 0.0,
            "pair_term_max": 0.0,
            "reason": "lambda_pair_zero",
        })

    _dump = os.environ.get("PAIRED_DUMP_ROLLOUTS")
    if _dump:
        try:
            import json as _json
            with open(_dump, "w") as _fh:
                for _g, _ri in zip(graded, reward_inputs):
                    if _g is None:
                        continue
                    _fh.write(_json.dumps({"c": _g.c, "z": _g.z, "answer_valid": _g.answer_valid,
                                           "gt": _ri.get("ground_truth")}) + "\n")
        except Exception:
            pass

    effective_lambda_pair = _LAMBDA_PAIR
    if _METHOD == "paired_hinge":
        effective_lambda_pair = (lambda_pair_at_step(
            batch_global_step(meta["schedule_row_id"]), maximum=_LAMBDA_PAIR)
            if protocol_phase == "train" else 0.0)
        LAST_PAIRED_LOG["effective_lambda_pair"] = effective_lambda_pair

    repeated_pair_diagnostics = {
        "pair_active_edges_batch": float(LAST_PAIRED_LOG.get("active_edges", 0)),
        "pair_zero_activation_batch": float(LAST_PAIRED_LOG.get("active_edges", 0) == 0),
        "pair_omega_mean_batch": float(LAST_PAIRED_LOG.get("omega_mean", 0.0)),
        "pair_cross_same_answer_rate_batch": float(
            LAST_PAIRED_LOG.get("cross_endpoint_same_answer_rate", 0.0)),
        "pair_cross_discordant_rate_batch": float(
            LAST_PAIRED_LOG.get("cross_endpoint_discordant_rate", 0.0)),
        "pair_cross_eligible_rate_batch": float(
            LAST_PAIRED_LOG.get("cross_endpoint_eligible_rate", 0.0)),
        "pair_answer_empty_rate_batch": float(
            LAST_PAIRED_LOG.get("pair_answer_empty_rate", 0.0)),
        "pair_hedge_rate_batch": float(LAST_PAIRED_LOG.get("pair_hedge_rate", 0.0)),
    }

    scores = []
    for k, g in enumerate(graded):
        if g is None:                                # padding: inert reward (masked by loss_weight)
            scores.append({"overall": 0.0, "accuracy": 0.0, "confidence": 0.0, "brier": 0.0,
                           "format": 0.0, "pair_term": 0.0, "answer_valid": 0.0,
                           "confidence_valid": 0.0, "fixed_candidate_row": 0.0,
                           "answer_stream": 0.0, "confidence_stream": 0.0,
                           "effective_lambda_pair": float(effective_lambda_pair),
                           "is_padding": 1.0, **repeated_pair_diagnostics})
            continue
        r_cal = -((g.c - g.z) ** 2)
        is_fixed = _METHOD == "paired_fixed" and bool(meta["confidence_only"][k])
        if is_fixed:
            # Candidate rows are an auxiliary verification task: no realised-label Brier
            # and no answer reward.  The finite-margin pair objective is the only semantic
            # signal, with confidence-format recovery kept explicit.
            conf_fmt = 0.0 if g.confidence_valid else -1.0
            overall = _LAMBDA_PAIR * r_pair[k] + conf_fmt
        elif _METHOD == "paired_hinge":
            answer_stream = float(g.z) - (0.0 if g.answer_valid else 1.0)
            confidence_stream = (float(r_cal)
                                 + effective_lambda_pair * float(r_pair[k])
                                 - (0.0 if g.confidence_valid else 1.0))
            overall = answer_stream + confidence_stream
        else:
            overall = g.z + _LAMBDA_CAL * r_cal + _LAMBDA_PAIR * r_pair[k] + g.fmt
        if _METHOD != "paired_hinge":
            answer_stream = float(g.z + g.fmt)
            confidence_stream = float(r_cal + _LAMBDA_PAIR * r_pair[k])
        scores.append({
            "overall": float(overall), "accuracy": float(g.z), "confidence": float(g.c),
            "brier": float(r_cal), "format": float(g.fmt), "pair_term": float(r_pair[k]),
            "fixed_candidate_row": float(is_fixed),
            "answer_stream": float(answer_stream),
            "confidence_stream": float(confidence_stream),
            "effective_lambda_pair": float(effective_lambda_pair if _METHOD == "paired_hinge" else _LAMBDA_PAIR),
            "answer_valid": float(g.answer_valid), "confidence_valid": float(g.confidence_valid),
            "is_padding": 0.0, **repeated_pair_diagnostics,
        })
    return scores
