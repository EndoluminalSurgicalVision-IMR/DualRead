"""DCPO confidence-token boundary (Track B, plan §5.4).

Upstream (icip-cas/DCPO ``verl/workers/reward_manager/hybrid.py``) locates the confidence
marker in the response and converts its CHARACTER offset to a TOKEN index, then uses

    pos = max(conf_token_pos - 1, 0)                      # marker found
    pos = max(valid_response_length - 2, 0)               # marker absent (fallback)

``pos`` is both where the segmented reward is placed and the splice point handed to
``compute_confidence_outcome_advantage``: tokens ``t >= pos`` carry the confidence-side
advantage, tokens ``t < pos`` the answer-side one.

Two deliberate adaptations, both required by our frozen shared contract:
  * the marker is our shared ``<confidence>`` tag, not upstream's ``CONFIDENCE:`` prefix
    (spec §3.1 -- one output contract for every method);
  * we search the token ids directly instead of upstream's decode-and-accumulate character
    walk, which is O(n) decodes and mis-handles tokenizers whose decode drops whitespace.
    The boundary semantics (``-1``, and the clamps) are preserved exactly.
"""

from __future__ import annotations

from src.protocol.confidence_span import find_last_subsequence

CONFIDENCE_OPEN = "<confidence>"


def confidence_tag_ids(tokenizer, tag: str = CONFIDENCE_OPEN) -> list[int]:
    """Token ids for the opening confidence tag, without special tokens."""
    return list(tokenizer.encode(tag, add_special_tokens=False))


def confidence_boundary(
    response_ids: list[int],
    valid_length: int,
    open_tag_ids: list[int],
) -> tuple[int, bool]:
    """Return ``(pos, found)`` following upstream's convention.

    ``pos`` is clamped into ``[0, valid_length - 1]`` so it is always a legal index into the
    response, which keeps ``token_level_rewards[i, pos]`` well defined even for degenerate
    (empty / 1-token) responses.
    """
    n = len(response_ids)
    valid_length = max(0, min(int(valid_length), n))
    if valid_length <= 0:
        return 0, False

    idx = find_last_subsequence(response_ids[:valid_length], open_tag_ids)
    if idx >= 0:
        pos = max(idx - 1, 0)
        found = True
    else:
        pos = max(valid_length - 2, 0)
        found = False
    return min(pos, valid_length - 1), found


def batch_confidence_boundaries(responses, response_mask, tokenizer) -> list[int]:
    """Per-row boundaries for a verl batch.

    ``responses`` is the (bs, L) token-id tensor and ``response_mask`` its validity mask;
    the tokenizer supplies the frozen tag ids. Pure function of the batch, so the reward
    side and the advantage side derive an identical boundary without extra plumbing.
    """
    open_ids = confidence_tag_ids(tokenizer)
    lengths = response_mask.sum(dim=-1).tolist()
    out = []
    for i in range(responses.shape[0]):
        ids = responses[i].tolist()
        pos, _ = confidence_boundary(ids, int(lengths[i]), open_ids)
        out.append(pos)
    return out
