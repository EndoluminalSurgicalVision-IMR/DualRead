"""Offline smoke checks. Set --weights to a downloaded repository for reader tests."""
import argparse
from pathlib import Path
import tempfile
import numpy as np
import torch
from safetensors.torch import save_file, load_file

from dualread.ccg import summarize
from dualread.reader import DualRead, DualReadConfig, FeatureBatch, TokenPositions, extract_features
from infer import DEFAULT, LEGACY, score_sample, legacy_features
from infer import load_reader, processor_for, prepare, replay_inputs, gemma_bounds, qwen_bounds


def test_ccg():
    row = dict(source_id="a", donor_id="b", answer_real="YES.", answer_hn="yes",
               z_real=1, z_hn=0, c_real=0.7, c_hn=0.7, baseline_real=0.2, baseline_hn=0.3)
    results = summarize([row, dict(row, answer_hn="no", c_hn=0.1), dict(row, z_hn=1)])
    assert results["natural"]["ccg_auc"] == .75 and results["strict"]["ccg_auc"] == .5
    assert results["strict"]["descriptive_only"]
    assert summarize([dict(row, answer_hn=None)])["strict"]["ccg_auc"] is None
    powered = [dict(row, source_id=f"s{i}", donor_id=f"d{i}") for i in range(32)]
    assert summarize(powered, repeats=100)["natural"]["delta_ci95"] == [.5, .5]


def test_fit():
    rng = np.random.default_rng(0)
    features = FeatureBatch(*(rng.normal(size=(256, 8)).astype("f") for _ in range(5)))
    cfg = DualReadConfig(residual_steps=3, pik_max_epochs=2)
    reader, _ = DualRead.fit(features, np.arange(256) % 2, [str(i//2) for i in range(256)], config=cfg)
    ref = reader.predict(features)
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "reader.safetensors")
        save_file(reader.state_dict(), path)
        clone = DualRead(8)
        clone.load_state_dict(load_file(path))
        scores = clone.predict(features)
        assert np.isfinite(scores["dualread"]).all()
        np.testing.assert_array_equal(ref["dualread"], scores["dualread"])
        a, b = (np.clip(scores[k], 1e-6, 1-1e-6) for k in ("pik", "p_visual"))
        odds = np.sqrt((a/(1-a)) * (b/(1-b)))
        np.testing.assert_allclose(scores["dualread"], odds/(1+odds), atol=1e-6)


def test_variants():
    from experiment.dualread_portable import SampleFeatures
    from dualread.fit import fit_and_write

    rng = np.random.default_rng(42)
    samples = [SampleFeatures(*(rng.normal(size=8).astype("f") for _ in range(5)),
                              stats=rng.normal(size=10).astype("f")) for _ in range(256)]
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d) / "seed-43"
        (folder / "actor").mkdir(parents=True)
        (folder / "actor/config.json").write_text("{}")
        fit_and_write(folder, "qwen", 1, samples, np.arange(256) % 2, [str(i // 2) for i in range(256)],
                      "cpu", LEGACY)
        a, meta = load_reader(folder)
        b, old = load_reader(folder, LEGACY)
        assert meta["variant"] == DEFAULT and old["variant"] == LEGACY
        assert old["parent_reader_sha256"] == meta["reader_sha256"]
        first, second = score_sample(a, samples[0]), score_sample(b, samples[0], LEGACY)
        samples[0].stats += b.stats.weight.detach().numpy().reshape(-1) * 10
        assert score_sample(a, samples[0])["dualread"][0] == first["dualread"][0]
        assert score_sample(b, samples[0], LEGACY)["p_visual"][0] != second["p_visual"][0]
        with (folder / "legacy/reader.safetensors").open("ab") as f:
            f.write(b"x")
        try:
            load_reader(folder, LEGACY)
        except ValueError:
            pass
        else:
            raise AssertionError("Corruption went undetected")
        assert load_reader(folder)[1]["variant"] == DEFAULT


def test_checkpoint(folder):
    from PIL import Image
    reader, meta = load_reader(folder)
    kind = meta["backbone"]
    proc = processor_for(folder / "actor", kind)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "test.png"
        Image.new("RGB", (512, 512)).save(path)
        inputs = prepare(proc, kind, path, "Synthetic input")
    ids = proc.tokenizer.encode("<reasoning>Test</reasoning>\n<answer>yes</answer>\n<confidence>80</confidence>", add_special_tokens=False)
    bounds = (qwen_bounds if kind == "qwen" else gemma_bounds)(proc.tokenizer, ids)
    assert bounds["valid"] and bounds["answer_indices"]
    generated = torch.cat([inputs["input_ids"], torch.tensor([ids])], dim=1)
    replay = replay_inputs(inputs, generated, bounds, kind)
    assert replay["input_ids"].size(1) < generated.size(1)
    if kind == "medgemma":
        assert replay["token_type_ids"].shape == replay["input_ids"].shape
    hidden = torch.zeros(8, meta["hidden_size"])
    f = extract_features(hidden, TokenPositions(3, 7, [4, 5], [0, 1]))
    result = reader.predict(FeatureBatch.stack([f]))
    assert 0 <= result["dualread"][0] <= 1
    assert meta["variant"] == DEFAULT
    if (folder / "legacy").is_dir():
        legacy, info = load_reader(folder, LEGACY)
        assert info["psr_temperature"] == meta["psr_temperature"]
        class Toy:
            @staticmethod
            def lm_head(x):
                return x[:, :12]

        pos = TokenPositions(3, 7, [4, 5], [0, 1])
        hidden[3, 2] = 4
        hidden[4, 7] = 2
        tokens = torch.tensor([1, 0, 0, 0, 2, 7, 0, 0])
        bounds = dict(reasoning_count=0, prefix_stop=4, valid=True)
        sample = legacy_features(Toy(), hidden, pos, bounds, tokens)
        expected = torch.log_softmax(hidden[[3, 4], :12], dim=-1)[[0, 1], [2, 7]]
        np.testing.assert_allclose(sample.stats[:2], [expected.mean(), expected.min()])
        assert sample.stats.tolist()[4:] == [3., 2., 2., 0., 4., 1.]
        scores = score_sample(legacy, sample, LEGACY)
        assert 0 <= scores["dualread"][0] <= 1
        print(kind, folder.name, "legacy reader and decoder statistics OK")
    print(kind, folder.name, "default reader, processor and replay inputs OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    torch.set_num_threads(1)
    test_ccg()
    test_fit()
    test_variants()
    print("CCG, synthetic fits, variant selection and reader round trips OK")
    for root in args.weights:
        folders = sorted(root.glob("seed-*"))
        if not folders:
            parser.error(f"No seed directories in {root}")
        for folder in folders:
            test_checkpoint(folder)
