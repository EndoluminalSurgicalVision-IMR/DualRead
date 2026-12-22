from experiment.scripts.extract_natural_visual_features import answer_boundaries


class FakeTokenizer:
    pieces = {
        10: "<",
        11: "answer",
        12: ">",
        13: ">No",
        14: " MRI",
        20: "</",
        21: "answer",
        22: ">\n",
        23: ".</",
        24: " Avoid",
    }

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [10, 11] if text == "<answer" else [20, 21]

    def decode(self, ids, **kwargs):
        return "".join(self.pieces[item] for item in ids)


def test_answer_boundary_includes_bpe_fused_first_answer_token():
    boundary = answer_boundaries(FakeTokenizer(), [10, 11, 13, 20, 21, 22])
    assert boundary["valid"]
    assert boundary["answer_indices"] == [2]
    assert boundary["prefix_stop"] == 6


def test_answer_boundary_keeps_separate_answer_token_behavior():
    boundary = answer_boundaries(FakeTokenizer(), [10, 11, 12, 14, 20, 21, 22])
    assert boundary["valid"]
    assert boundary["answer_indices"] == [3]
    assert boundary["prefix_stop"] == 7


def test_answer_boundary_maps_punctuation_fused_with_closing_tag():
    boundary = answer_boundaries(FakeTokenizer(), [10, 11, 12, 24, 23, 21, 22])
    assert boundary["valid"]
    assert boundary["answer_indices"] == [3, 4]
    assert boundary["prefix_stop"] == 7
