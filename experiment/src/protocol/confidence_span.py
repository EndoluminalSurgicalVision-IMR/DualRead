"""Pure token-id helpers for confidence-span-localised policy credit."""

from __future__ import annotations


def find_last_subsequence(sequence: list[int], needle: list[int], *, end: int | None = None) -> int:
    if not needle:
        raise ValueError("needle must be non-empty")
    stop = len(sequence) if end is None else min(len(sequence), end)
    for i in range(stop - len(needle), -1, -1):
        if sequence[i:i + len(needle)] == needle:
            return i
    return -1


def confidence_span_mask(
    response_ids: list[int],
    valid_length: int,
    open_tag_ids: list[int],
    close_tag_ids: list[int],
) -> tuple[list[bool], bool]:
    """Mask the final complete ``<confidence>...</confidence>`` span.

    Returns ``(mask, found)``.  Callers should deliberately choose their invalid-format
    fallback; the actor uses the full valid response so format recovery still has credit.
    """
    n = len(response_ids)
    valid_length = max(0, min(int(valid_length), n))
    ids = response_ids[:valid_length]
    close_at = find_last_subsequence(ids, close_tag_ids)
    if close_at < 0:
        return [False] * n, False
    open_at = find_last_subsequence(ids, open_tag_ids, end=close_at)
    if open_at < 0:
        return [False] * n, False
    span_end = close_at + len(close_tag_ids)
    mask = [False] * n
    for i in range(open_at, min(span_end, valid_length)):
        mask[i] = True
    return mask, True
