"""Shared parser contract tests (Phase -1)."""
from src.data.parser import parse_output, parse_vl_native, harmonic_confidence, extract_boxed

GOOD = "<reasoning>r</reasoning><answer>liver</answer><confidence>80</confidence>"


def test_valid_output():
    p = parse_output(GOOD)
    assert p.answer == "liver"
    assert p.raw_confidence == 80 and abs(p.confidence - 0.80) < 1e-9
    assert p.answer_valid and p.confidence_valid and p.format_valid


def test_confidence_bounds_and_forms():
    assert parse_output("<answer>a</answer><confidence>0</confidence>").confidence == 0.0
    assert parse_output("<answer>a</answer><confidence>100</confidence>").confidence == 1.0
    # invalid: float, percent, out of range, missing, multiple
    for bad in ["<answer>a</answer><confidence>80.0</confidence>",
                "<answer>a</answer><confidence>80%</confidence>",
                "<answer>a</answer><confidence>101</confidence>",
                "<answer>a</answer>",
                "<answer>a</answer><confidence>80</confidence><confidence>10</confidence>"]:
        p = parse_output(bad)
        assert not p.confidence_valid
        assert p.confidence_for_reward() == 1.0        # eval/reward: invalid -> c=1
        assert not p.format_valid


def test_answer_validity():
    assert not parse_output("<answer></answer><confidence>50</confidence>").answer_valid   # empty
    dup = parse_output("<answer>a</answer><answer>b</answer><confidence>50</confidence>")
    assert not dup.answer_valid                                                            # duplicate
    assert parse_output("<confidence>50</confidence>").answer is None                      # missing


def test_reasoning_not_required_for_format():
    p = parse_output("<answer>liver</answer><confidence>70</confidence>")
    assert p.format_valid       # no reasoning block, still format-valid


def test_vl_native_and_harmonic():
    # native format confirmed against third_party/vl_calibration decouple.py
    assert harmonic_confidence(0, 8) == 0.0
    assert abs(harmonic_confidence(8, 8) - 0.8) < 1e-9
    assert abs(harmonic_confidence(10, 5) - (2 / 3)) < 1e-9   # 2/(1/1.0 + 1/0.5)
    txt = (r"<think><vision>v</vision><reasoning>r</reasoning></think>"
           r"\boxed{ct}<analysis>a</analysis>"
           r"<confidence><vision_confidence>8</vision_confidence>"
           r"<reasoning_confidence>6</reasoning_confidence></confidence>")
    p = parse_vl_native(txt)
    assert p.answer == "ct" and p.confidence_valid
    assert abs(p.confidence - harmonic_confidence(8, 6)) < 1e-9
    # float confidence + boxed answer with spaces
    p2 = parse_vl_native(r"\boxed{left lung}<confidence>"
                         r"<vision_confidence>7.5</vision_confidence>"
                         r"<reasoning_confidence>9</reasoning_confidence></confidence>")
    assert p2.answer == "left lung" and abs(p2.vision_confidence - 7.5) < 1e-9
    assert extract_boxed(r"text \boxed{a\frac{1}{2}} end") == r"a\frac{1}{2}"   # nested braces
    assert parse_vl_native("no boxed, no conf").answer is None
