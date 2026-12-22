"""``correct_v2`` -- the single shared grader.

The *same* implementation and answer-normalization stack produces the training
reward ``z`` (``z_strict``) and every accuracy / reliability / measurement metric.
No LLM-as-judge for main results; no post-hoc synonyms after seeing test.

Design (deterministic, order-fixed):

    normalize_text(s):
        1. lowercase
        2. strip + collapse internal whitespace
        3. strip surrounding / trailing punctuation and quotes
        4. drop leading articles: the / a / an
        5. conservative singular->plural folding (trailing 's', guarded)

    canonicalize(s, answer_type):
        normalize_text -> map through the FROZEN synonym equivalence classes
        (+ closed yes/no canonical forms for answer_type == "closed").

    correct_v2(pred, gold, answer_type):
        1 iff canonicalize(pred) == canonicalize(gold); 0 if pred invalid/empty.

Invariants the unit tests pin:
  * yes / Yes / "yes." agree; negations handled; laterality NOT interchangeable
    (left != right); "liver" == "the liver"; singular/plural agree; empty /
    duplicate / hedged multi-answers score 0 against a single gold.

The synonym map is intentionally *small and frozen*.  It is expanded only by an
audited addition BEFORE the zero-touch evaluation (``z_lenient`` is a
separate frozen grader, not an edit to this one).
"""

from __future__ import annotations

import re

__all__ = ["normalize_text", "canonicalize", "correct_v2", "GRADER_VERSION"]

GRADER_VERSION = "correct_v2.strict.2026-07-12"

_ARTICLES = ("the ", "a ", "an ")
_PUNCT_STRIP = " \t\r\n.,;:!?\"'`()[]{}"


def _fold_plural(token: str) -> str:
    """Conservative singular<->plural fold on a single token.

    Strips a single trailing 's' only when it is safe: token length >= 4 and the
    token does not end in 'ss' (so 'yes'/'no' are untouched, 'lungs'->'lung',
    'kidneys'->'kidney', 'vessels'->'vessel', 'mass' stays 'mass')."""
    if len(token) >= 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def normalize_text(s: str | None) -> str:
    """Deterministic surface normalization shared by grading and pairing."""
    if not s:
        return ""
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = s.strip(_PUNCT_STRIP)
    # drop a single leading article
    for art in _ARTICLES:
        if s.startswith(art):
            s = s[len(art):]
            break
    s = s.strip()
    if not s:
        return ""
    # per-token plural fold, then rejoin
    tokens = [_fold_plural(t) for t in s.split(" ")]
    return " ".join(tokens)


# --------------------------------------------------------------------------- #
# FROZEN synonym equivalence classes.
# Each class maps every *normalized* surface form to a single canonical label.
# Laterality terms are deliberately absent so left/right/anterior/posterior stay
# non-interchangeable.  Keep this table minimal and audited.
# --------------------------------------------------------------------------- #
_SYNONYM_CLASSES: list[tuple[str, tuple[str, ...]]] = [
    # closed yes / no
    ("yes", ("yes", "ye", "yeah", "yep", "true")),
    ("no", ("no", "nope", "false")),
    # a few frozen medical equivalences (expand only via audited addition)
    ("x-ray", ("x-ray", "xray", "x ray", "radiograph", "radiography")),
    ("ct", ("ct", "computed tomography", "ct scan")),
    ("mri", ("mri", "magnetic resonance imaging", "mr")),
]

_SURFACE_TO_CANON: dict[str, str] = {}
for _canon, _forms in _SYNONYM_CLASSES:
    for _form in _forms:
        _SURFACE_TO_CANON[normalize_text(_form)] = _canon


def canonicalize(s: str | None, answer_type: str | None = None) -> str:
    """Canonical form used for exact-match grading AND pair-answer identity.

    ``canonicalize`` is the ``A`` / ``A_y`` map in the pseudocode: it backs both
    ``correct_v2`` and the pair-eligibility ``canon(answer_ig) == canon(answer_jh)``
    check, so the two can never drift apart.
    """
    base = normalize_text(s)
    if not base:
        return ""
    return _SURFACE_TO_CANON.get(base, base)


def correct_v2(pred: str | None, gold: str, answer_type: str | None = None) -> int:
    """Return z in {0,1}. Invalid / empty prediction -> 0 (pseudocode line 98)."""
    cp = canonicalize(pred, answer_type)
    if not cp:
        return 0
    cg = canonicalize(gold, answer_type)
    return 1 if cp == cg else 0
