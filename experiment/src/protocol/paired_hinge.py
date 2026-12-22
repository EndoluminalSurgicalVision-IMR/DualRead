"""paired-edge hinge frozen schedule, group normalization, and token-credit routing."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Sequence

from .confidence_span import confidence_span_mask

STD_EPS = 1e-6
HINGE_DELTA = 0.25
MAX_LAMBDA_PAIR = 0.5
_STEP_RE = re.compile(r":g(\d+):p\d+$")


def lambda_pair_at_step(step: int, maximum: float = MAX_LAMBDA_PAIR) -> float:
    """Frozen 39-step burn-in, 39-step ramp, then constant maximum."""
    step = int(step)
    if step < 1 or step > 117:
        raise ValueError(f"paired-edge hinge step must be in 1..117, got {step}")
    if step <= 39:
        return 0.0
    if step <= 78:
        return float(maximum) * (step - 39) / 39.0
    return float(maximum)


def batch_global_step(schedule_row_ids: Sequence[object]) -> int:
    """Read and validate the single schedule step represented by a rollout batch."""
    steps = set()
    for value in schedule_row_ids:
        match = _STEP_RE.search(str(value))
        if not match:
            raise ValueError(f"invalid schedule_row_id for paired-edge hinge: {value!r}")
        steps.add(int(match.group(1)))
    if len(steps) != 1:
        raise ValueError(f"paired-edge hinge reward batch spans multiple global steps: {sorted(steps)}")
    return next(iter(steps))


def saturated_hinge_score(z_a: int, z_b: int, c_a: float, c_b: float,
                          delta: float = HINGE_DELTA) -> float:
    """Negative squared hinge on the correctness-oriented raw-confidence margin."""
    margin = (int(z_a) - int(z_b)) * (float(c_a) - float(c_b))
    shortfall = max(0.0, float(delta) - margin)
    return -(shortfall ** 2)


def group_normalize_torch(scores, uids: Sequence[object], *, eps: float = STD_EPS):
    """Population-std GRPO normalization with an explicit exact-zero branch.

    Import torch lazily so reward-only CPU tests do not acquire a framework dependency.
    Returns ``(normalized, diagnostics)``.
    """
    import torch

    if scores.ndim != 1 or len(scores) != len(uids):
        raise ValueError("scores/uids must be aligned one-dimensional rows")
    groups: dict[str, list[int]] = defaultdict(list)
    for i, uid in enumerate(uids):
        groups[str(uid)].append(i)
    output = torch.zeros_like(scores)
    zero_std = 0
    std_values = []
    for indices in groups.values():
        idx = torch.as_tensor(indices, dtype=torch.long, device=scores.device)
        values = scores.index_select(0, idx)
        mean = values.mean()
        std = torch.sqrt(torch.mean((values - mean) ** 2))
        std_values.append(float(std.detach().cpu().item()))
        if float(std.detach().cpu().item()) < eps:
            zero_std += 1
            continue
        output.index_copy_(0, idx, (values - mean) / (std + eps))
    return output, {
        "groups": len(groups),
        "zero_std_groups": zero_std,
        "zero_std_fraction": zero_std / len(groups) if groups else 0.0,
        "std_mean": sum(std_values) / len(std_values) if std_values else 0.0,
        "std_min": min(std_values) if std_values else 0.0,
        "std_max": max(std_values) if std_values else 0.0,
    }


def route_dual_advantages(
    answer_scores,
    confidence_scores,
    uids: Sequence[object],
    response_ids,
    response_mask,
    tokenizer,
    *,
    eps: float = STD_EPS,
):
    """Normalize the two streams independently and route them onto disjoint valid spans.

    A malformed/missing confidence span receives the frozen full-response confidence fallback;
    in that exceptional row the answer stream also remains on the full response.
    """
    import torch

    if response_ids.shape != response_mask.shape:
        raise ValueError("responses and response_mask must have identical shape")
    if len(answer_scores) != response_ids.shape[0] or len(confidence_scores) != response_ids.shape[0]:
        raise ValueError("paired-edge hinge scores do not align with response rows")
    answer_adv, answer_diag = group_normalize_torch(answer_scores, uids, eps=eps)
    confidence_adv, confidence_diag = group_normalize_torch(confidence_scores, uids, eps=eps)

    open_ids = tokenizer.encode("<confidence>", add_special_tokens=False)
    close_ids = tokenizer.encode("</confidence>", add_special_tokens=False)
    if not open_ids or not close_ids:
        raise RuntimeError("tokenizer cannot represent the frozen confidence tags")

    confidence_mask = torch.zeros_like(response_mask)
    answer_mask = response_mask.clone()
    fallback_rows = 0
    found_rows = 0
    for i in range(response_ids.shape[0]):
        valid = int(response_mask[i].sum().item())
        ids = response_ids[i].detach().cpu().tolist()
        span, found = confidence_span_mask(ids, valid, open_ids, close_ids)
        if found:
            local = torch.tensor(span, dtype=response_mask.dtype, device=response_mask.device)
            confidence_mask[i] = local * response_mask[i]
            answer_mask[i] = response_mask[i] * (1 - local)
            found_rows += 1
        else:
            confidence_mask[i] = response_mask[i]
            fallback_rows += 1

    advantages = (answer_adv.unsqueeze(1) * answer_mask
                  + confidence_adv.unsqueeze(1) * confidence_mask)
    valid_tokens = float(response_mask.sum().item())
    diagnostics = {
        "answer": answer_diag,
        "confidence": confidence_diag,
        "span_found_rows": found_rows,
        "span_fallback_rows": fallback_rows,
        "span_fallback_rate": fallback_rows / response_ids.shape[0] if response_ids.shape[0] else 0.0,
        "confidence_token_fraction": (
            float(confidence_mask.sum().item()) / valid_tokens if valid_tokens else 0.0),
    }
    return advantages, advantages.clone(), diagnostics, confidence_mask, answer_mask
