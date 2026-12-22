import numpy as np
import torch

from dualread_portable import (
    DualReadConfig,
    DualReadModel,
    FeatureBatch,
    TokenPositions,
    calibration_image,
    decoder_statistics,
    extract_sample_features,
    fit_dualread,
    fuse_probabilities,
    load_dualread,
    raw_visual_block,
    save_dualread,
    split_fit_calibration,
)


def test_extracts_frozen_token_positions_and_answer_conditioned_pool():
    hidden = torch.arange(8 * 4, dtype=torch.float32).reshape(8, 4)
    positions = TokenPositions(
        prompt_last=2,
        answer_tokens=[5, 6],
        answer_close=7,
        image_tokens=[0, 1],
    )
    sample = extract_sample_features(
        hidden,
        positions,
        decoder_stats=np.arange(10, dtype=np.float32),
        attention_temperature=0.1,
    )
    np.testing.assert_allclose(sample.prompt_state, hidden[2].numpy())
    np.testing.assert_allclose(sample.answer_close, hidden[7].numpy())
    np.testing.assert_allclose(sample.answer_mean, hidden[[5, 6]].mean(0).numpy())
    np.testing.assert_allclose(sample.visual_mean, hidden[[0, 1]].mean(0).numpy())
    assert sample.visual_attn.shape == (4,)
    assert sample.stats.shape == (10,)


def test_extract_indices_follow_hidden_state_device():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hidden = torch.arange(8 * 4, dtype=torch.float32, device=device).reshape(8, 4)
    sample = extract_sample_features(
        hidden,
        TokenPositions(
            prompt_last=2, answer_tokens=[5, 6], answer_close=7, image_tokens=[0, 1]
        ),
        decoder_stats=np.arange(10, dtype=np.float32),
    )
    assert sample.answer_mean.shape == (4,)


def test_visual_block_has_frozen_four_part_order():
    answer = torch.tensor([[1.0, 2.0]])
    visual_mean = torch.tensor([[3.0, 4.0]])
    visual_attn = torch.tensor([[5.0, 7.0]])
    block = raw_visual_block(answer, visual_mean, visual_attn)
    expected = torch.tensor([[3.0, 4.0, 5.0, 7.0, 5.0, 14.0, 4.0, 5.0]])
    torch.testing.assert_close(block, expected)


def test_decoder_statistics_use_logits_that_predict_answer_tokens():
    logits = torch.tensor([[4.0, 0.0, -1.0], [0.0, 3.0, -2.0]])
    stats = decoder_statistics(
        logits,
        [0, 1],
        reasoning_token_count=7,
        generated_prefix_token_count=11,
        answer_format_valid=True,
    )
    assert stats.shape == (10,)
    assert stats[0] <= 0.0
    assert stats[6:].tolist() == [2.0, 7.0, 11.0, 1.0]


def test_fusion_is_symmetric_in_log_odds():
    prompt = torch.tensor([0.2, 0.8, 0.5])
    visual = torch.tensor([0.8, 0.2, 0.5])
    fused = fuse_probabilities(prompt, visual)
    torch.testing.assert_close(fused, torch.full_like(fused, 0.5), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        fuse_probabilities(prompt, visual, visual_weight=0.0), prompt, atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        fuse_probabilities(prompt, visual, visual_weight=1.0), visual, atol=1e-6, rtol=0
    )


def test_image_split_is_deterministic_and_image_disjoint():
    config = DualReadConfig()
    image_ids = [f"image-{index // 2}" for index in range(100)]
    fit, calibration = split_fit_calibration(image_ids, config)
    assert len(fit) and len(calibration)
    assert not set(np.asarray(image_ids)[fit]) & set(np.asarray(image_ids)[calibration])
    assert calibration_image("fixed-image") == calibration_image("fixed-image")


def test_bundle_round_trip_preserves_predictions(tmp_path):
    rng = np.random.default_rng(4)
    n, d = 12, 6
    batch = FeatureBatch(
        prompt_state=rng.normal(size=(n, d)).astype(np.float32),
        answer_close=rng.normal(size=(n, d)).astype(np.float32),
        answer_mean=rng.normal(size=(n, d)).astype(np.float32),
        visual_mean=rng.normal(size=(n, d)).astype(np.float32),
        visual_attn=rng.normal(size=(n, d)).astype(np.float32),
        stats=rng.normal(size=(n, 10)).astype(np.float32),
        targets=np.asarray([0, 1] * (n // 2), dtype=np.float32),
        image_ids=[f"image-{index}" for index in range(n)],
    )
    model = DualReadModel(d)
    before = model.predict(batch)
    destination = tmp_path / "dualread.pt"
    save_dualread(destination, model, actor_identity={"name": "unit-test"})
    restored, metadata = load_dualread(destination)
    after = restored.predict(batch)
    assert metadata["actor_identity"] == {"name": "unit-test"}
    for name in before:
        np.testing.assert_allclose(before[name], after[name], atol=0, rtol=0)


def test_small_end_to_end_fit_produces_finite_natural_predictions():
    rng = np.random.default_rng(17)
    config = DualReadConfig(
        pvisual_steps=3,
        pik_hidden_layers=(4,),
        pik_batch_size=8,
        pik_max_epochs=3,
        pik_patience=2,
    )
    fit_ids = []
    calibration_ids = []
    candidate = 0
    while len(fit_ids) < 16 or len(calibration_ids) < 8:
        image_id = f"synthetic-image-{candidate}"
        destination = calibration_ids if calibration_image(image_id) else fit_ids
        limit = 8 if destination is calibration_ids else 16
        if len(destination) < limit:
            destination.append(image_id)
        candidate += 1
    image_ids = fit_ids + calibration_ids
    n, d = len(image_ids), 5
    targets = np.asarray(
        [index % 2 for index in range(len(fit_ids))]
        + [index % 2 for index in range(len(calibration_ids))],
        dtype=np.float32,
    )
    signal = (2.0 * targets - 1.0)[:, None]
    batch = FeatureBatch(
        prompt_state=(rng.normal(size=(n, d)) + signal).astype(np.float32),
        answer_close=(rng.normal(size=(n, d)) + signal).astype(np.float32),
        answer_mean=rng.normal(size=(n, d)).astype(np.float32),
        visual_mean=rng.normal(size=(n, d)).astype(np.float32),
        visual_attn=(rng.normal(size=(n, d)) + signal).astype(np.float32),
        stats=rng.normal(size=(n, 10)).astype(np.float32),
        targets=targets,
        image_ids=image_ids,
    )
    model, report = fit_dualread(batch, config=config)
    predictions = model.predict(batch)
    assert report["data"]["fit_rows"] == 16
    assert report["data"]["calibration_rows"] == 8
    assert set(predictions) == {"pik", "p_natural", "p_stats", "p_visual", "dualread"}
    for values in predictions.values():
        assert values.shape == (n,)
        assert np.isfinite(values).all()
        assert ((values >= 0.0) & (values <= 1.0)).all()
