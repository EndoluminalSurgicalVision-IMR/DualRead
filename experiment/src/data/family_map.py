"""Frozen question-family map (``family``; pseudocode ``phi``).

A *question family* is a coarse, frozen grouping of QA items used by the neutral
family-marginal decomposition (: AUC_W / AUC_B / FM-AUROC).  The map
``phi(question_norm, metadata) -> family`` must be:

  * frozen and hashed BEFORE any measurement (its SHA256 is recorded per run);
  * a pure function of the *rendered question* and *frozen metadata* only -- it
    never reads any validation/test/OOD outcome (pseudocode line 29);
  * shared byte-for-byte by every method and every metric.

For SLAKE, the native ``content_type`` field is the primary, frozen family
signal (10 families observed on English train: Organ, Position, Abnormality, KG,
Modality, Size, Plane, Quantity, Color, Shape).  VQA-RAD lacks ``content_type``;
its family is derived from ``question_type`` / a small frozen keyword map so the
same taxonomy applies OOD.

IMPORTANT: this is the current, buildable map.  The *final* frozen taxonomy and
its hash are locked in Phase 0 before the Route-B gate and the FM audit; changing
it afterward requires updating the two source docs, not just this file.
"""

from __future__ import annotations

import re

FAMILY_MAP_VERSION = "family_map.v1.2026-07-12"

# Canonical family label set (order fixed for stable hashing / reporting).
FAMILIES = (
    "modality",
    "organ",
    "position",
    "abnormality",
    "size",
    "plane",
    "quantity",
    "color",
    "shape",
    "knowledge",     # SLAKE "KG"
    "presence",      # VQA-RAD PRES and yes/no existence
    "other",
)

# SLAKE content_type -> canonical family.
_SLAKE_CONTENT_TYPE = {
    "modality": "modality",
    "organ": "organ",
    "position": "position",
    "abnormality": "abnormality",
    "size": "size",
    "plane": "plane",
    "quantity": "quantity",
    "color": "color",
    "shape": "shape",
    "kg": "knowledge",
}

# VQA-RAD question_type -> canonical family (frozen; OOD parity).
_VQARAD_QTYPE = {
    "modality": "modality",
    "plane": "plane",
    "organ": "organ",
    "organ system": "organ",
    "abn": "abnormality",
    "abnormality": "abnormality",
    "pres": "presence",
    "presence": "presence",
    "pos": "position",
    "position": "position",
    "size": "size",
    "color": "color",
    "count": "quantity",
    "counting": "quantity",
    "attrib": "other",
    "attribute": "other",
    "other": "other",
}

# Frozen keyword fallback (checked in order) when no structured type is present.
_KEYWORD_RULES: list[tuple[str, str]] = [
    (r"\bmodalit|what (imaging|scan)|x-?ray|ct\b|mri\b", "modality"),
    (r"\bplane\b|axial|coronal|sagittal", "plane"),
    (r"\bhow many\b|number of|count", "quantity"),
    (r"\bcolor\b|colour", "color"),
    (r"\bshape\b", "shape"),
    (r"\bsize\b|larger|smaller|bigger", "size"),
    (r"\bwhere\b|location|which side|left|right|position", "position"),
    (r"\bwhat organ\b|which organ|organ", "organ"),
    (r"abnormal|lesion|disease|tumou?r|cancer|fracture|edema|effusion", "abnormality"),
    (r"^is |^are |^does |^do |^has |^have |present|any\b", "presence"),
]


def family_for_slake(content_type: str | None, question_norm: str, modality: str | None) -> str:
    if content_type:
        fam = _SLAKE_CONTENT_TYPE.get(content_type.strip().lower())
        if fam:
            return fam
    return _family_by_keyword(question_norm)


def family_for_vqarad(question_type: str | None, question_norm: str) -> str:
    if question_type:
        key = question_type.strip().lower()
        # VQA-RAD types can be pipe-joined (e.g. "PRES|POS"); take the first.
        key = re.split(r"[|/,]", key)[0].strip()
        fam = _VQARAD_QTYPE.get(key)
        if fam:
            return fam
    return _family_by_keyword(question_norm)


def _family_by_keyword(question_norm: str) -> str:
    q = (question_norm or "").lower()
    for pattern, fam in _KEYWORD_RULES:
        if re.search(pattern, q):
            return fam
    return "other"
