"""Reward parity + PAIR mechanism tests (Phase -1)."""
import numpy as np

from src.rewards.common import (
    RewardBatch, PromptGroup, kappa, s_logit, compute_calibrated_pair_reward)
from src.rewards import rlvr, rlcr, paired_edge_reward, dcpo, rac_adapted, vl_calibration_medvqa
from src.rewards.dcpo import confidence_token_boundary


def out(ans, conf):
    return f"<reasoning>x</reasoning><answer>{ans}</answer><confidence>{conf}</confidence>"


def make_batch(edges=()):
    # prompt0 gold=liver, prompt1 gold=spleen (open). Same generated answers cross-case.
    g0 = PromptGroup("q0", "liver", "open",
                     [out("liver", 90), out("liver", 60), out("spleen", 55), out("spleen", 20)])
    g1 = PromptGroup("q1", "spleen", "open",
                     [out("liver", 85), out("liver", 30), out("spleen", 70), out("spleen", 40)])
    return RewardBatch([g0, g1], active_edges=list(edges))


# ---- parity: PAIR(lambda_pair=0) == RLCR, RLCR(lambda_cal=0) == RLVR ----

def test_pair_degrades_to_rlcr():
    b = make_batch(edges=[(0, 1)])
    r_pair = paired_edge_reward.compute_score(b, lambda_pair=0.0).rewards
    r_rlcr = rlcr.compute_score(make_batch(edges=[(0, 1)])).rewards
    assert np.allclose(np.array(r_pair), np.array(r_rlcr))


def test_rlcr_lambda_cal0_equals_rlvr():
    b1, b2 = make_batch(), make_batch()
    r0 = compute_calibrated_pair_reward(b1, lambda_cal=0.0, lambda_pair=0.0).rewards
    r_rlvr = rlvr.compute_score(b2).rewards
    assert np.allclose(np.array(r0), np.array(r_rlvr))


def test_rlvr_is_z_plus_fmt():
    b = make_batch()
    o = rlvr.compute_score(b)
    # prompt0 rollout0 = "liver" correct, valid format -> reward 1.0
    assert abs(o.rewards[0][0] - 1.0) < 1e-9
    # prompt0 rollout2 = "spleen" wrong, valid format -> reward 0.0
    assert abs(o.rewards[0][2] - 0.0) < 1e-9
    bad = RewardBatch([PromptGroup("q", "liver", "open", ["<answer>liver</answer>"])])  # no conf
    assert abs(rlvr.compute_score(bad).rewards[0][0] - 0.0) < 1e-9   # z=1 + fmt(-1) = 0


# ---- kappa properties ----

def test_kappa_properties():
    assert abs(kappa(1, 0, 0.7, 0.7)) < 1e-12            # equal confidence -> 0
    assert kappa(1, 0, 0.9, 0.2) > 0                     # correct side more confident
    assert kappa(0, 1, 0.2, 0.9) > 0                     # symmetric wrong/correct
    # swap invariance: kappa(i,g,j,h) == kappa(j,h,i,g)
    a = kappa(1, 0, 0.8, 0.3)
    swapped = kappa(0, 1, 0.3, 0.8)
    assert abs(a - swapped) < 1e-12
    assert abs(s_logit(0.5)) < 1e-12


# ---- PAIR activation rules ----

def test_pair_active_only_same_answer_and_discordant():
    o = paired_edge_reward.compute_score(make_batch(edges=[(0, 1)]))
    # There ARE eligible partners: e.g. p0 "liver"(z=1) vs p1 "liver"(z=0), same canon, z differ.
    assert o.diagnostics["n_active_edges"] == 1
    assert any(v != 0.0 for row in o.r_pair for v in row)


def test_pair_zero_when_all_correct():
    g0 = PromptGroup("q0", "liver", "open", [out("liver", 90)] * 4)
    g1 = PromptGroup("q1", "spleen", "open", [out("spleen", 80)] * 4)
    o = paired_edge_reward.compute_score(RewardBatch([g0, g1], active_edges=[(0, 1)]))
    assert all(v == 0.0 for row in o.r_pair for v in row)   # no discordant partner


def test_pair_zero_when_answers_differ():
    # discordant but never the same generated answer -> Omega empty
    g0 = PromptGroup("q0", "liver", "open", [out("liver", 90), out("liver", 80),
                                             out("liver", 70), out("liver", 60)])   # all z=1
    g1 = PromptGroup("q1", "spleen", "open", [out("kidney", 50)] * 4)              # all z=0, diff answer
    o = paired_edge_reward.compute_score(RewardBatch([g0, g1], active_edges=[(0, 1)]))
    assert all(v == 0.0 for row in o.r_pair for v in row)


def test_pair_min_partners():
    # only ONE eligible partner -> below min_partners=2 -> pair reward 0
    g0 = PromptGroup("q0", "liver", "open", [out("liver", 90)])   # G=1
    g1 = PromptGroup("q1", "spleen", "open", [out("liver", 40)])  # G=1
    o = paired_edge_reward.compute_score(RewardBatch([g0, g1], active_edges=[(0, 1)]), min_partners=2)
    assert all(v == 0.0 for row in o.r_pair for v in row)


# ---- DCPO hybrid group target ----

def test_dcpo_group_target():
    g = PromptGroup("q", "liver", "open",
                    [out("liver", 90), out("spleen", 90), out("liver", 10), out("spleen", 10)])
    o = dcpo.compute_score(RewardBatch([g]))
    z = [1, 0, 1, 0]
    zbar = 0.5
    # target_g = 0.5*z + 0.5*zbar ; R_conf = -0.5*(c-target)^2
    for k, (zc, c) in enumerate(zip(z, [0.9, 0.9, 0.1, 0.1])):
        target = 0.5 * zc + 0.5 * zbar
        assert abs(o.conf_reward[0][k] - (-0.5 * (c - target) ** 2)) < 1e-9
    assert len(o.acc_adv[0]) == 4 and len(o.conf_adv[0]) == 4


# ---- RAC shaping (ported from the pinned upstream) ----

class _CharTok:
    """Character-level tokenizer for testing the DCPO char->token mapping."""
    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]
    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def test_dcpo_confidence_boundary():
    tok = _CharTok()
    resp = "reason <answer>x</answer> <confidence>80</confidence>"
    cpos = resp.find("<confidence>")
    # char tokenizer: cum after idx tokens = idx+1; first idx with cum>=cpos is cpos-1;
    # boundary = max(idx-1, 0) = max(cpos-2, 0)  (hybrid.py pos=max(confidence_pos-1,0))
    assert confidence_token_boundary(resp, tok) == max(cpos - 2, 0)
    assert confidence_token_boundary("no conf here", tok) is None


def test_vl_reward_native_format():
    # VL reward consumes the native \boxed + dual-confidence format
    good = (r"<think><vision>v</vision><reasoning>r</reasoning></think>"
            r"\boxed{liver}<analysis>a</analysis><confidence>"
            r"<vision_confidence>9</vision_confidence>"
            r"<reasoning_confidence>9</reasoning_confidence></confidence>")
    b = RewardBatch([PromptGroup("q", "liver", "open", [good])])
    o = vl_calibration_medvqa.compute_score(b)
    assert o.graded[0][0]["z"] == 1 and o.graded[0][0]["answer_valid"]
    assert o.graded[0][0]["confidence_valid"]


def test_vl_combined_soft_labels_match_upstream_definition():
    # Upstream: sigmoid(zscore(log(KL+eps)-log(entropy+eps))) with population std.
    entropy = [0.5, 1.0, 2.0, None]
    kl = [2.0, 1.0, 0.5, 3.0]
    actual = vl_calibration_medvqa.calculate_batch_soft_labels(entropy, kl)
    raw = np.log(np.asarray(kl[:3]) + 1e-8) - np.log(np.asarray(entropy[:3]) + 1e-8)
    normalized = (raw - raw.mean()) / raw.std(ddof=0)
    expected = 1.0 / (1.0 + np.exp(-normalized))
    assert np.allclose(actual[:3], expected, atol=1e-12)
    assert actual[3] is None


def test_vl_reward_uses_visual_soft_label_not_correctness():
    response = (
        "<vision>v</vision><reasoning>r</reasoning><answer>liver</answer>"
        "<analysis>a</analysis><confidence>"
        "<vision_confidence>9</vision_confidence>"
        "<reasoning_confidence>9</reasoning_confidence></confidence>"
    )
    records = [
        {"response": response, "ground_truth": "liver", "answer_type": "open",
         "vision_entropy": 0.5, "vision_kl": 2.0},
        {"response": response, "ground_truth": "liver", "answer_type": "open",
         "vision_entropy": 2.0, "vision_kl": 0.5},
    ]
    rewards, graded = vl_calibration_medvqa.score_records(records)
    # Both answers/c_v are identical and correct, but the visual soft labels differ,
    # so the upstream vision-calibration component must distinguish the rows.
    assert graded[0]["z"] == graded[1]["z"] == 1
    assert graded[0]["c_vision"] == graded[1]["c_vision"] == 0.9
    assert graded[0]["soft_label"] > graded[1]["soft_label"]
    assert rewards[0] != rewards[1]


def test_rac_ranking_and_pair_bonus():
    # within prompt: correct(acc=1) with higher conf than wrong -> zero hinge loss
    accs = np.array([1.0, 0.0])
    confs = np.array([0.9, 0.2])
    b = rac_adapted.ranking_bonus(accs, confs, [[0, 1]], margin=0.05)
    assert b[0] == 0.0 and b[1] == 0.0            # correctly ordered, within margin
    # reversed ordering -> negative bonus (penalty) on both
    b2 = rac_adapted.ranking_bonus(np.array([1.0, 0.0]), np.array([0.2, 0.9]), [[0, 1]], 0.05)
    assert b2[0] < 0 and b2[1] < 0
    # clean-corrupted pair active only when clean correct
    out = rac_adapted.apply_rac_shaping(
        base_reward=np.array([1.0, 0.0]), accs=np.array([1.0, 0.0]),
        confs=np.array([0.8, 0.4]), groups=[[0], [1]],
        pair_ids=np.array([0, 0]), is_noisy=np.array([0.0, 1.0]),
        corr_levels=np.array([0.0, 0.4]))
    assert out.pair_count == 1
