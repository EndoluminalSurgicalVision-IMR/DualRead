from pathlib import Path

import numpy as np

from medgemma_probe.extract_dualread_features_medgemma import answer_boundaries
from medgemma_probe.fit_eval_dualread_medgemma import load_features


def test_gemma_answer_boundaries_with_minimal_tokenizer():
    class CharacterTokenizer:
        @staticmethod
        def encode(text, add_special_tokens=False):
            del add_special_tokens
            return [ord(char) for char in text]

        @staticmethod
        def decode(ids, skip_special_tokens=False):
            del skip_special_tokens
            return "".join(chr(value) for value in ids)

    tokenizer = CharacterTokenizer()
    text = "<reasoning>x</reasoning><answer>MRI</answer><confidence>80</confidence>"
    ids = tokenizer.encode(text)
    boundary = answer_boundaries(tokenizer, ids)
    answer = tokenizer.decode([ids[index] for index in boundary["answer_indices"]])
    assert boundary["valid"]
    assert answer == "MRI"
    assert tokenizer.decode(ids[: boundary["prefix_stop"]]).endswith("</answer>")


def test_medgemma_feature_loader_builds_portable_batch(tmp_path: Path):
    root = tmp_path / "features" / "shard_00_of_01"
    root.mkdir(parents=True)
    n, hidden = 2, 3
    chunk = root / "chunk_000000_000002.npz"
    np.savez_compressed(
        chunk,
        keys=np.asarray(["qa-b", "qa-a"]),
        prompt_state=np.ones((n, hidden), dtype=np.float32),
        answer_close=np.ones((n, hidden), dtype=np.float32),
        answer_mean=np.ones((n, hidden), dtype=np.float32),
        visual_mean=np.ones((n, hidden), dtype=np.float32),
        visual_attn=np.ones((n, hidden), dtype=np.float32),
        stats=np.ones((n, 10), dtype=np.float32),
        z=np.asarray([0, 1], dtype=np.int8),
    )
    chunk.with_suffix(".jsonl").write_text(
        "\n".join([
            '{"qa_id":"qa-b","image_id":"image-b","answer_type":"open",'
            '"family":"f","z":0}',
            '{"qa_id":"qa-a","image_id":"image-a","answer_type":"closed",'
            '"family":"f","z":1}',
        ]) + "\n",
        encoding="utf-8",
    )
    batch, rows = load_features(tmp_path / "features")
    assert [row["qa_id"] for row in rows] == ["qa-a", "qa-b"]
    assert batch.targets.tolist() == [1, 0]
    assert batch.prompt_state.shape == (2, 3)
