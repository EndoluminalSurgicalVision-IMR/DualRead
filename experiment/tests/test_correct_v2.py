"""correct_v2 grader tests (required unit tests)."""
from src.data.correct_v2 import correct_v2, canonicalize


def test_yes_variants_consistent():
    for a in ["yes", "Yes", "yes.", " YES ", "yes!"]:
        assert correct_v2(a, "yes", "closed") == 1
    assert correct_v2("no", "yes", "closed") == 0


def test_no_and_negation():
    assert correct_v2("no", "no", "closed") == 1
    assert correct_v2("No.", "no", "closed") == 1
    assert correct_v2("yes", "no", "closed") == 0


def test_laterality_not_interchangeable():
    assert correct_v2("left", "right", "open") == 0
    assert correct_v2("right", "left", "open") == 0
    assert correct_v2("left lung", "right lung", "open") == 0
    assert correct_v2("left", "left", "open") == 1


def test_articles_stripped():
    assert correct_v2("the liver", "liver", "open") == 1
    assert correct_v2("liver", "the liver", "open") == 1
    assert correct_v2("a lung", "lung", "open") == 1


def test_singular_plural():
    assert correct_v2("lungs", "lung", "open") == 1
    assert correct_v2("kidneys", "kidney", "open") == 1
    assert correct_v2("mass", "mass", "open") == 1     # 'ss' not folded


def test_empty_and_hedged():
    assert correct_v2("", "liver", "open") == 0
    assert correct_v2(None, "liver", "open") == 0
    assert correct_v2("liver or spleen", "liver", "open") == 0   # hedged multi-answer


def test_medical_synonyms_frozen():
    assert correct_v2("x-ray", "xray", "open") == 1
    assert correct_v2("computed tomography", "ct", "open") == 1
    assert canonicalize("MRI", "open") == canonicalize("magnetic resonance imaging", "open")
