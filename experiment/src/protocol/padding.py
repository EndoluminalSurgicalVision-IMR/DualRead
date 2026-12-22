"""Padding inertness (PROTOCOL_v2 A/B #4).

The 219 padding slots/seed keep the batch shape but must be fully inert: loss weight 0 (no
gradient), excluded from every training statistic denominator (reward/accuracy/confidence/
format), excluded from exposure, never PAIR-eligible, never a real sample's partner, and never
in checkpoint-selection / evaluator predictions. A per-slot ``schedule_row_id`` (not qa_id) is
used internally so a padding slot can never be mistaken for a real completion.

These helpers are what the actor-loss / stat / reward code masks with; the accompanying gradient
unit test proves that changing only padding rows leaves the effective-sample loss and every
parameter gradient unchanged.
"""

from __future__ import annotations


class PaddingError(RuntimeError):
    """Fail-closed error for padding-inertness violations."""


def is_padding(record: dict) -> bool:
    return bool(record.get("is_padding"))


def effective_loss_weight(record: dict) -> float:
    """Loss weight actually applied: 0.0 for padding, else the record's loss_weight."""
    return 0.0 if is_padding(record) else float(record.get("loss_weight", 1.0))


def gradient_weights(records: list[dict]) -> list[float]:
    """Per-row weights for a masked actor loss; padding rows are exactly 0."""
    return [effective_loss_weight(r) for r in records]


def stat_denominator(records: list[dict]) -> int:
    """Number of rows that count toward reward/accuracy/confidence/format statistics."""
    return sum(1 for r in records if not is_padding(r))


def pair_eligible(record: dict) -> bool:
    """Padding is never PAIR-eligible; a real row is eligible only if it carries a pair_id."""
    return (not is_padding(record)) and record.get("pair_id") is not None


def assert_padding_inert(records: list[dict]) -> None:
    """Fail-closed structural checks on padding slots."""
    real_qas = {r.get("qa_id") for r in records if not is_padding(r)}
    partners = {r.get("pair_partner_qa_id") for r in records if not is_padding(r)}
    for i, r in enumerate(records):
        if not is_padding(r):
            continue
        if effective_loss_weight(r) != 0.0:
            raise PaddingError(f"padding row {i}: non-zero effective loss weight")
        if r.get("pair_id") is not None or pair_eligible(r):
            raise PaddingError(f"padding row {i}: is PAIR-eligible / has pair_id")
        if r.get("qa_id") is not None:
            raise PaddingError(f"padding row {i}: carries a real qa_id {r['qa_id']!r}")
        if r.get("qa_id") in real_qas or (r.get("qa_id") is not None and r.get("qa_id") in partners):
            raise PaddingError(f"padding row {i}: aliases a real qa/partner")


def sum_gradient_weight(records: list[dict]) -> float:
    return float(sum(gradient_weights(records)))
