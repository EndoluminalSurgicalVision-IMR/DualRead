"""Shared output / confidence parsing contract.

This is the single frozen parsing contract of the project. Every
Track-A method plus DCPO and RAC-adapted use :func:`parse_output`; VL-Calibration
keeps its native dual-confidence structure via :func:`parse_vl_native`.

Frozen output format::

    <reasoning>...</reasoning>
    <answer>...</answer>
    <confidence>NN</confidence>

Rules (pseudocode.tex line 8-9):
  * Exactly one ``<answer>`` block and exactly one ``<confidence>`` block.
  * ``NN`` must be a single integer 0..100; ``c = NN / 100``.
  * Multiple confidences, floats, percent signs, out-of-range or missing values
    are invalid confidence.
  * An empty / missing / duplicated answer block is an invalid answer.
  * ``reasoning`` is *not* part of format validity: ``R_fmt = 0`` iff answer AND
    confidence are both valid, else ``-1``.

The parser is deliberately side-effect free and returns *validity flags*; the
policy of "invalid confidence -> c=1" (eval / reward) and "invalid answer -> z=0"
(grader) is applied by the caller, never hidden here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_CONF_RE = re.compile(r"<confidence>(.*?)</confidence>", re.DOTALL | re.IGNORECASE)
_INT_RE = re.compile(r"^\d+$")


@dataclass(frozen=True)
class ParsedOutput:
    """Result of parsing one model completion under the shared contract."""

    answer: str | None            # stripped answer text, or None if no single block
    confidence: float | None      # c = NN/100 in [0,1], or None if invalid
    raw_confidence: int | None    # the integer NN, or None if invalid
    answer_valid: bool            # exactly one non-empty answer block
    confidence_valid: bool        # exactly one integer 0..100 confidence block

    @property
    def format_valid(self) -> bool:
        """R_fmt == 0 iff both fields are valid (pseudocode line 101)."""
        return self.answer_valid and self.confidence_valid

    def confidence_for_reward(self) -> float:
        """Confidence used downstream: invalid confidence -> c = 1.0.

        Frozen output contract: an invalid confidence scores c=1 at evaluation;
        in training it additionally incurs the format penalty."""
        return self.confidence if self.confidence_valid else 1.0


def parse_output(text: str) -> ParsedOutput:
    """Parse a completion under the shared Track-A / DCPO / RAC-adapted contract."""
    if text is None:
        text = ""

    ans_matches = _ANSWER_RE.findall(text)
    answer: str | None = None
    answer_valid = False
    if len(ans_matches) == 1:
        candidate = ans_matches[0].strip()
        if candidate:                      # empty answer -> invalid (z=0)
            answer = candidate
            answer_valid = True

    conf_matches = _CONF_RE.findall(text)
    confidence: float | None = None
    raw_confidence: int | None = None
    confidence_valid = False
    if len(conf_matches) == 1:
        inner = conf_matches[0].strip()
        if _INT_RE.match(inner):           # rejects floats, %, signs, spaces-between
            value = int(inner)
            if 0 <= value <= 100:
                raw_confidence = value
                confidence = value / 100.0
                confidence_valid = True

    return ParsedOutput(
        answer=answer,
        confidence=confidence,
        raw_confidence=raw_confidence,
        answer_valid=answer_valid,
        confidence_valid=confidence_valid,
    )


# --------------------------------------------------------------------------- #
# VL-Calibration native dual-confidence
# --------------------------------------------------------------------------- #
# Native format CONFIRMED against the pinned commit
# (third_party/vl_calibration/examples/reward_function/decouple.py:extract_confidence,
#  L122-146):
#   answer   : \boxed{...}
#   conf     : <confidence> ... <vision_confidence>N</vision_confidence> ...
#              <reasoning_confidence>N</reasoning_confidence> ... </confidence>
#              with N a float in [0,10]
#   holistic : v_norm=v/10, r_norm=r/10; c = 0 if v_norm==0 or r_norm==0
#              else 2/(1/v_norm + 1/r_norm)   (decouple.py L136-141)

_VL_DUAL_CONF_RE = re.compile(
    r"<confidence>.*?<vision_confidence>(\d+(?:\.\d+)?)</vision_confidence>"
    r".*?<reasoning_confidence>(\d+(?:\.\d+)?)</reasoning_confidence>.*?</confidence>",
    re.DOTALL | re.IGNORECASE,
)


def extract_boxed(text: str) -> str | None:
    r"""Content of the first balanced ``\boxed{...}`` (nested braces ok), else None.

    Mirrors mathruler's ``extract_boxed_content`` used by VL-Calibration/rlcr_vlm."""
    key = r"\boxed{"
    i = text.find(key)
    if i < 0:
        return None
    j = i + len(key)
    depth, out = 1, []
    while j < len(text):
        ch = text[j]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out).strip()
        out.append(ch)
        j += 1
    return None   # unbalanced


@dataclass(frozen=True)
class ParsedVLOutput:
    answer: str | None                  # content of \boxed{...}
    vision_confidence: float | None     # 0..10 (float)
    reasoning_confidence: float | None  # 0..10 (float)
    confidence: float | None            # frozen harmonic aggregation, in [0,1]
    answer_valid: bool
    confidence_valid: bool

    @property
    def format_valid(self) -> bool:
        return self.answer_valid and self.confidence_valid

    def confidence_for_reward(self) -> float:
        return self.confidence if self.confidence_valid else 1.0


def harmonic_confidence(vision_conf_0_10: float, reasoning_conf_0_10: float) -> float:
    """Frozen VL-Calibration holistic aggregation (decouple.py L136-141).

        c_v = vision_confidence / 10
        c_r = reasoning_confidence / 10
        c   = 0 if c_v == 0 or c_r == 0 else 2 / (1/c_v + 1/c_r)

    Must never be replaced by mean/min/max or a post-hoc best-of at test time.
    """
    c_v = vision_conf_0_10 / 10.0
    c_r = reasoning_conf_0_10 / 10.0
    if c_v == 0.0 or c_r == 0.0:
        return 0.0
    return 2.0 / (1.0 / c_v + 1.0 / c_r)


_VL_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


def parse_vl_native(text: str) -> ParsedVLOutput:
    r"""Parse VL-Calibration native output: answer + nested dual confidence.

    Answer delimiter (2026-07-21): accepts ``<answer>...</answer>`` OR the upstream
    ``\boxed{...}``. Qwen3-VL-2B never emits ``\boxed{}`` (0/8 across every prompt variant),
    which zeroed z and left GRPO with no relative signal, while the same backbone complies
    with ``<answer>`` tags (that is how Track A parses). The delimiter is a surface convention,
    NOT VL's calibration mechanism: the dual vision/reasoning confidences, the frozen harmonic
    aggregation, token shaping and vision-KL are all unchanged. ``\boxed{}`` is still accepted
    first so upstream-format fixtures/parity tests keep passing.
    """
    if text is None:
        text = ""

    answer = extract_boxed(text)
    if not answer:
        m_ans = _VL_ANSWER_TAG_RE.search(text)
        if m_ans:
            answer = m_ans.group(1).strip() or None
    answer_valid = bool(answer)

    m = _VL_DUAL_CONF_RE.search(text)
    vision_conf = reasoning_conf = confidence = None
    confidence_valid = False
    if m:
        try:
            v, r = float(m.group(1)), float(m.group(2))
        except ValueError:
            v = r = None
        if v is not None and 0.0 <= v <= 10.0 and 0.0 <= r <= 10.0:
            vision_conf, reasoning_conf = v, r
            confidence = harmonic_confidence(v, r)
            confidence_valid = True

    return ParsedVLOutput(
        answer=answer,
        vision_confidence=vision_conf,
        reasoning_confidence=reasoning_conf,
        confidence=confidence,
        answer_valid=answer_valid,
        confidence_valid=confidence_valid,
    )
