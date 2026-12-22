#!/usr/bin/env python3
"""Portable, frozen implementation of DualRead-v1.

DualRead separates answer generation from reliability estimation:

1. A VLM actor is trained for answer quality and then frozen.
2. ``PIK`` reads the final prompt state (pre-answer solvability).
3. ``PVisual`` reads the natural answer state, optional decoder statistics, and
   answer/image compatibility (post-answer evidence compatibility).
4. Their calibrated probabilities are averaged symmetrically in log-odds space.

This file intentionally contains no Qwen-specific tokenizer, prompt, parser, or
model-loading code.  A model adapter only has to provide the final-layer states
and token positions described by :class:`TokenPositions`.  For a decoder-only
VLM with image tokens in the language sequence, a typical adapter is::

    hidden = vlm_backbone(**model_inputs).last_hidden_state[0]  # [L, D]
    positions = TokenPositions(
        prompt_last=prompt_length - 1,
        answer_tokens=answer_positions,
        answer_close=answer_close_position,
        image_tokens=image_positions,
    )
    sample = extract_sample_features(
        hidden, positions, decoder_stats=ten_decoder_statistics
    )

For a cross-attention VLM, the adapter may call
``pool_answer_visual_states`` directly with model-native visual states after a
*frozen* projection into the decoder hidden dimension.  Adding a learned
projection changes the frozen method and must be treated as a new variant.

Important portability boundary
------------------------------
The Python implementation and recipe are portable; fitted head weights are not.
Each new actor/checkpoint must fit its own heads on natural generated answers.
No matched pairs, counterfactual prefixes, blank images, confidence tokens, or
test/OOD examples may enter fitting or temperature calibration.

Dependencies: Python >=3.10, NumPy, PyTorch, and SciPy (temperature fitting).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn


SCHEMA = "dualread_portable_v1"
RECIPE_ID = "dualread-v1-20260717"
STAT_NAMES = (
    "answer_mean_logprob",
    "answer_min_logprob",
    "answer_mean_entropy",
    "answer_max_entropy",
    "answer_mean_top12_margin",
    "answer_min_top12_margin",
    "answer_token_count",
    "reasoning_token_count",
    "generated_prefix_token_count",
    "answer_format_valid",
)


@dataclass(frozen=True)
class DualReadConfig:
    """The frozen DualRead-v1 training and fusion recipe.

    ``pik_*`` values are the seed-43-selected PIK configuration.  They are fixed
    when moving to another actor; a new hyperparameter search is not part of
    DualRead-v1.
    """

    seed: int = 20260717
    split_salt: str = "merit-cal-v1"
    calibration_modulus: int = 5
    attention_temperature: float = 0.1

    pvisual_steps: int = 1000
    pvisual_learning_rate: float = 1e-3
    base_l2: float = 1e-4
    stats_l2: float = 1e-3
    visual_l2: float = 1e-3

    # DualRead-v1 fits a decoder-statistics residual between P-natural and
    # P-visual.  Setting this False skips that stage entirely, so the deployed
    # P-visual logit is base + visual with no decoder-statistics term.  The
    # default excludes the residual. Historical comparisons set this flag to True.
    include_decoder_stats: bool = False

    # Setting this False additionally drops the answer-state base term, so the
    # post-answer logit is the answer-conditioned visual residual alone.  With
    # both flags False, P-Visual carries no P-State and no P-Dec component.
    include_answer_state: bool = True

    pik_hidden_layers: tuple[int, ...] = (256, 128)
    pik_dropout: float = 0.0
    pik_learning_rate: float = 0.00012760329765975733
    pik_weight_decay: float = 2.0166473137361054e-6
    pik_batch_size: int = 32
    pik_max_epochs: int = 200
    pik_patience: int = 20

    fusion_visual_weight: float = 0.5
    probability_epsilon: float = 1e-6

    def validate(self) -> None:
        if self.calibration_modulus < 2:
            raise ValueError("calibration_modulus must be at least 2")
        if self.attention_temperature <= 0:
            raise ValueError("attention_temperature must be positive")
        if self.pvisual_steps < 1 or self.pik_max_epochs < 1:
            raise ValueError("training lengths must be positive")
        if not 0.0 <= self.fusion_visual_weight <= 1.0:
            raise ValueError("fusion_visual_weight must lie in [0, 1]")
        if not 0.0 < self.probability_epsilon < 0.5:
            raise ValueError("probability_epsilon must lie in (0, 0.5)")


@dataclass(frozen=True)
class TokenPositions:
    """Absolute positions in a single, unpadded multimodal token sequence."""

    prompt_last: int
    answer_tokens: Sequence[int]
    answer_close: int
    image_tokens: Sequence[int]


@dataclass
class SampleFeatures:
    """Natural-state features for one generated answer."""

    prompt_state: np.ndarray
    answer_close: np.ndarray
    answer_mean: np.ndarray
    visual_mean: np.ndarray
    visual_attn: np.ndarray
    stats: np.ndarray


@dataclass
class FeatureBatch:
    """A batch of natural states and realized correctness targets."""

    prompt_state: np.ndarray
    answer_close: np.ndarray
    answer_mean: np.ndarray
    visual_mean: np.ndarray
    visual_attn: np.ndarray
    stats: np.ndarray
    targets: np.ndarray
    image_ids: Sequence[str]

    def validate(self) -> tuple[int, int]:
        arrays = {
            "prompt_state": np.asarray(self.prompt_state),
            "answer_close": np.asarray(self.answer_close),
            "answer_mean": np.asarray(self.answer_mean),
            "visual_mean": np.asarray(self.visual_mean),
            "visual_attn": np.asarray(self.visual_attn),
            "stats": np.asarray(self.stats),
            "targets": np.asarray(self.targets),
        }
        n = int(arrays["targets"].shape[0])
        if n == 0:
            raise ValueError("FeatureBatch cannot be empty")
        if len(self.image_ids) != n:
            raise ValueError("image_ids and targets have different lengths")
        for name, value in arrays.items():
            if value.shape[0] != n:
                raise ValueError(f"{name} has {value.shape[0]} rows, expected {n}")
            if not np.isfinite(value).all():
                raise ValueError(f"{name} contains non-finite values")
        state_names = (
            "prompt_state", "answer_close", "answer_mean", "visual_mean", "visual_attn"
        )
        if any(arrays[name].ndim != 2 for name in state_names):
            raise ValueError("all hidden-state arrays must be rank 2")
        hidden_size = int(arrays["answer_close"].shape[1])
        if any(arrays[name].shape[1] != hidden_size for name in state_names):
            raise ValueError("all prompt/answer/visual states must share one hidden size")
        if arrays["stats"].shape != (n, len(STAT_NAMES)):
            raise ValueError(f"stats must have shape [N, {len(STAT_NAMES)}]")
        labels = arrays["targets"].astype(np.int64)
        if not np.isin(labels, (0, 1)).all():
            raise ValueError("targets must be binary")
        return n, hidden_size

    def subset(self, indices: np.ndarray) -> "FeatureBatch":
        indices = np.asarray(indices, dtype=np.int64)
        return FeatureBatch(
            prompt_state=np.asarray(self.prompt_state)[indices],
            answer_close=np.asarray(self.answer_close)[indices],
            answer_mean=np.asarray(self.answer_mean)[indices],
            visual_mean=np.asarray(self.visual_mean)[indices],
            visual_attn=np.asarray(self.visual_attn)[indices],
            stats=np.asarray(self.stats)[indices],
            targets=np.asarray(self.targets)[indices],
            image_ids=[str(self.image_ids[index]) for index in indices],
        )


def calibration_image(
    image_id: str,
    *,
    salt: str = "merit-cal-v1",
    modulus: int = 5,
) -> bool:
    """Return the frozen deterministic image-level calibration assignment."""

    digest = hashlib.sha256(f"{salt}|{image_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % modulus == 0


def split_fit_calibration(
    image_ids: Sequence[str], config: DualReadConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Split rows without placing one image in both fit and calibration."""

    flags = np.asarray([
        calibration_image(
            str(image_id), salt=config.split_salt, modulus=config.calibration_modulus
        )
        for image_id in image_ids
    ])
    fit = np.flatnonzero(~flags)
    calibration = np.flatnonzero(flags)
    if len(fit) == 0 or len(calibration) == 0:
        raise ValueError("deterministic split produced an empty fit or calibration set")
    if set(np.asarray(image_ids, dtype=str)[fit]) & set(np.asarray(image_ids, dtype=str)[calibration]):
        raise AssertionError("image leakage across fit and calibration")
    return fit, calibration


def _as_float_tensor(value: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.float()
    return torch.as_tensor(value, dtype=torch.float32)


def pool_answer_visual_states(
    answer_states: np.ndarray | torch.Tensor,
    visual_states: np.ndarray | torch.Tensor,
    *,
    temperature: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return answer mean, visual mean, and fixed answer-conditioned visual pool."""

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    answer = _as_float_tensor(answer_states)
    visual = _as_float_tensor(visual_states)
    if answer.ndim != 2 or visual.ndim != 2:
        raise ValueError("answer_states and visual_states must both be rank 2")
    if answer.shape[0] == 0 or visual.shape[0] == 0:
        raise ValueError("answer_states and visual_states must be non-empty")
    if answer.shape[1] != visual.shape[1]:
        raise ValueError(
            "answer and visual states must share a hidden size; provide a frozen "
            "model-native visual projection in the adapter"
        )
    answer_mean = answer.mean(dim=0)
    visual_mean = visual.mean(dim=0)
    query = torch.nn.functional.normalize(answer_mean, dim=-1)
    keys = torch.nn.functional.normalize(visual, dim=-1)
    weights = torch.softmax((keys @ query) / temperature, dim=0)
    visual_attn = (weights[:, None] * visual).sum(dim=0)
    return answer_mean, visual_mean, visual_attn


def extract_sample_features(
    last_hidden_state: np.ndarray | torch.Tensor,
    positions: TokenPositions,
    *,
    decoder_stats: Sequence[float] | np.ndarray | torch.Tensor,
    attention_temperature: float = 0.1,
) -> SampleFeatures:
    """Extract all DualRead states from an adapter-supplied final-layer sequence.

    Indices are absolute positions in ``last_hidden_state``.  Padding must be
    removed first, or the adapter must provide positions relative to the unpadded
    row.  Gold labels are deliberately absent from this function.
    """

    hidden = _as_float_tensor(last_hidden_state)
    if hidden.ndim != 2:
        raise ValueError("last_hidden_state must have shape [sequence, hidden]")
    length = int(hidden.shape[0])
    # Indices must follow the adapter-supplied hidden-state device.  The original
    # Qwen cache path supplied CPU arrays, while direct Gemma3 extraction keeps
    # the replay states on CUDA; this is device placement only and does not alter
    # any frozen position or pooling definition.
    answer_indices = torch.as_tensor(
        list(positions.answer_tokens), dtype=torch.long, device=hidden.device
    )
    image_indices = torch.as_tensor(
        list(positions.image_tokens), dtype=torch.long, device=hidden.device
    )
    all_indices = [positions.prompt_last, positions.answer_close, *answer_indices.tolist(), *image_indices.tolist()]
    if not all_indices or min(all_indices) < 0 or max(all_indices) >= length:
        raise IndexError("a DualRead token position is outside last_hidden_state")
    if answer_indices.numel() == 0 or image_indices.numel() == 0:
        raise ValueError("answer_tokens and image_tokens must be non-empty")
    answer_mean, visual_mean, visual_attn = pool_answer_visual_states(
        hidden.index_select(0, answer_indices),
        hidden.index_select(0, image_indices),
        temperature=attention_temperature,
    )
    stats = _as_float_tensor(decoder_stats).flatten()
    if stats.numel() != len(STAT_NAMES):
        raise ValueError(f"decoder_stats must contain {len(STAT_NAMES)} values")
    return SampleFeatures(
        prompt_state=hidden[positions.prompt_last].cpu().numpy().astype(np.float32),
        answer_close=hidden[positions.answer_close].cpu().numpy().astype(np.float32),
        answer_mean=answer_mean.cpu().numpy().astype(np.float32),
        visual_mean=visual_mean.cpu().numpy().astype(np.float32),
        visual_attn=visual_attn.cpu().numpy().astype(np.float32),
        stats=stats.cpu().numpy().astype(np.float32),
    )


def decoder_statistics(
    answer_logits: torch.Tensor,
    answer_token_ids: Sequence[int] | torch.Tensor,
    *,
    reasoning_token_count: int,
    generated_prefix_token_count: int,
    answer_format_valid: bool,
) -> np.ndarray:
    """Compute the frozen ten decoder statistics for already-generated tokens.

    ``answer_logits[t]`` must be the next-token logits that predicted
    ``answer_token_ids[t]`` (normally hidden position ``answer_position - 1``).
    """

    logits = _as_float_tensor(answer_logits)
    token_ids = torch.as_tensor(answer_token_ids, dtype=torch.long, device=logits.device)
    if logits.ndim != 2 or token_ids.ndim != 1 or logits.shape[0] != token_ids.numel():
        raise ValueError("answer_logits must be [A,V] and answer_token_ids must be [A]")
    if token_ids.numel() == 0:
        raise ValueError("at least one answer token is required")
    log_probabilities = torch.log_softmax(logits, dim=-1)
    selected = log_probabilities.gather(1, token_ids[:, None]).squeeze(1)
    probabilities = log_probabilities.exp()
    entropy = -(probabilities * log_probabilities).sum(dim=-1)
    top2 = torch.topk(logits, k=2, dim=-1).values
    margin = top2[:, 0] - top2[:, 1]
    return np.asarray([
        selected.mean().item(),
        selected.min().item(),
        entropy.mean().item(),
        entropy.max().item(),
        margin.mean().item(),
        margin.min().item(),
        token_ids.numel(),
        reasoning_token_count,
        generated_prefix_token_count,
        float(answer_format_valid),
    ], dtype=np.float32)


def collate_samples(
    samples: Sequence[SampleFeatures],
    targets: Sequence[int],
    image_ids: Sequence[str],
) -> FeatureBatch:
    if not samples:
        raise ValueError("cannot collate an empty sample list")
    batch = FeatureBatch(
        prompt_state=np.stack([sample.prompt_state for sample in samples]).astype(np.float32),
        answer_close=np.stack([sample.answer_close for sample in samples]).astype(np.float32),
        answer_mean=np.stack([sample.answer_mean for sample in samples]).astype(np.float32),
        visual_mean=np.stack([sample.visual_mean for sample in samples]).astype(np.float32),
        visual_attn=np.stack([sample.visual_attn for sample in samples]).astype(np.float32),
        stats=np.stack([sample.stats for sample in samples]).astype(np.float32),
        targets=np.asarray(targets, dtype=np.float32),
        image_ids=[str(value) for value in image_ids],
    )
    batch.validate()
    return batch


def raw_visual_block(
    answer_mean: np.ndarray | torch.Tensor,
    visual_mean: np.ndarray | torch.Tensor,
    visual_attn: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Construct the frozen 4D visual block without answer-only capacity."""

    answer = _as_float_tensor(answer_mean)
    mean = _as_float_tensor(visual_mean)
    attended = _as_float_tensor(visual_attn)
    if answer.shape != mean.shape or answer.shape != attended.shape or answer.ndim != 2:
        raise ValueError("answer_mean, visual_mean, and visual_attn must share shape [N,D]")
    return torch.cat(
        [mean, attended, answer * attended, torch.abs(answer - attended)], dim=1
    )


class PIKHead(nn.Module):
    def __init__(self, hidden_size: int, hidden_layers: Sequence[int], dropout: float):
        super().__init__()
        dimensions = [hidden_size, *hidden_layers]
        blocks: list[nn.Module] = []
        for left, right in zip(dimensions[:-1], dimensions[1:]):
            blocks.extend([nn.Linear(left, right), nn.ReLU()])
            if dropout > 0:
                blocks.append(nn.Dropout(dropout))
        blocks.append(nn.Linear(dimensions[-1], 1))
        self.net = nn.Sequential(*blocks)

    def forward(self, prompt_state: torch.Tensor) -> torch.Tensor:
        return self.net(prompt_state).squeeze(-1)


class DualReadModel(nn.Module):
    """Fitted DualRead heads plus standardization and scalar temperatures."""

    def __init__(self, hidden_size: int, config: DualReadConfig | None = None):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.config = config or DualReadConfig()
        self.config.validate()
        self.pik = PIKHead(
            self.hidden_size, self.config.pik_hidden_layers, self.config.pik_dropout
        )
        self.base = nn.Linear(self.hidden_size, 1)
        self.stats = nn.Linear(len(STAT_NAMES), 1)
        self.visual = nn.Linear(4 * self.hidden_size, 1)
        for layer in (self.base, self.stats, self.visual):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

        self.register_buffer("base_mean", torch.zeros(self.hidden_size))
        self.register_buffer("base_scale", torch.ones(self.hidden_size))
        self.register_buffer("stats_mean", torch.zeros(len(STAT_NAMES)))
        self.register_buffer("stats_scale", torch.ones(len(STAT_NAMES)))
        self.register_buffer("visual_mean", torch.zeros(4 * self.hidden_size))
        self.register_buffer("visual_scale", torch.ones(4 * self.hidden_size))
        self.register_buffer("pik_temperature", torch.ones(()))
        self.register_buffer("pvisual_temperature", torch.ones(()))
        self.register_buffer("pnatural_temperature", torch.ones(()))
        self.register_buffer("pstats_temperature", torch.ones(()))

    @staticmethod
    def _standardize(value: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return (value.float() - mean) / scale

    def logits(
        self,
        prompt_state: torch.Tensor,
        answer_close: torch.Tensor,
        answer_mean: torch.Tensor,
        visual_mean: torch.Tensor,
        visual_attn: torch.Tensor,
        stats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        prompt_state = prompt_state.float()
        base_x = self._standardize(answer_close, self.base_mean, self.base_scale)
        stats_x = self._standardize(stats, self.stats_mean, self.stats_scale)
        visual_raw = raw_visual_block(answer_mean, visual_mean, visual_attn).to(base_x.device)
        visual_x = self._standardize(visual_raw, self.visual_mean, self.visual_scale)
        # Disabled stages keep their zero initialization, so the corresponding
        # term contributes exactly zero and the cascade degrades cleanly.
        natural = self.base(base_x).squeeze(-1)
        with_stats = natural + self.stats(stats_x).squeeze(-1)
        with_visual = with_stats + self.visual(visual_x).squeeze(-1)
        return {
            "pik": self.pik(prompt_state),
            "p_natural": natural,
            "p_stats": with_stats,
            "p_visual": with_visual,
        }

    def forward(
        self,
        prompt_state: torch.Tensor,
        answer_close: torch.Tensor,
        answer_mean: torch.Tensor,
        visual_mean: torch.Tensor,
        visual_attn: torch.Tensor,
        stats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        logits = self.logits(
            prompt_state, answer_close, answer_mean, visual_mean, visual_attn, stats
        )
        probabilities = {
            "pik": torch.sigmoid(logits["pik"] / self.pik_temperature),
            "p_natural": torch.sigmoid(logits["p_natural"] / self.pnatural_temperature),
            "p_stats": torch.sigmoid(logits["p_stats"] / self.pstats_temperature),
            "p_visual": torch.sigmoid(logits["p_visual"] / self.pvisual_temperature),
        }
        probabilities["dualread"] = fuse_probabilities(
            probabilities["pik"],
            probabilities["p_visual"],
            visual_weight=self.config.fusion_visual_weight,
            epsilon=self.config.probability_epsilon,
        )
        return probabilities

    def predict(self, batch: FeatureBatch, *, device: str | torch.device = "cpu") -> dict[str, np.ndarray]:
        _, hidden_size = batch.validate()
        if hidden_size != self.hidden_size:
            raise ValueError(
                f"batch hidden size {hidden_size} does not match fitted model {self.hidden_size}"
            )
        self.to(device).eval()
        tensors = _batch_tensors(batch, device)
        with torch.inference_mode():
            output = self(
                tensors["prompt_state"], tensors["answer_close"], tensors["answer_mean"],
                tensors["visual_mean"], tensors["visual_attn"], tensors["stats"],
            )
        return {name: value.float().cpu().numpy() for name, value in output.items()}


def fuse_probabilities(
    prompt_probability: np.ndarray | torch.Tensor,
    visual_probability: np.ndarray | torch.Tensor,
    *,
    visual_weight: float = 0.5,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Frozen convex average in log-odds space (0.5 for DualRead-v1)."""

    if not 0.0 <= visual_weight <= 1.0:
        raise ValueError("visual_weight must lie in [0,1]")
    prompt = torch.clamp(_as_float_tensor(prompt_probability), epsilon, 1.0 - epsilon)
    visual = torch.clamp(_as_float_tensor(visual_probability), epsilon, 1.0 - epsilon)
    prompt_logit = torch.logit(prompt)
    visual_logit = torch.logit(visual)
    return torch.sigmoid((1.0 - visual_weight) * prompt_logit + visual_weight * visual_logit)


def _batch_tensors(batch: FeatureBatch, device: str | torch.device) -> dict[str, torch.Tensor]:
    return {
        "prompt_state": torch.as_tensor(batch.prompt_state, dtype=torch.float32, device=device),
        "answer_close": torch.as_tensor(batch.answer_close, dtype=torch.float32, device=device),
        "answer_mean": torch.as_tensor(batch.answer_mean, dtype=torch.float32, device=device),
        "visual_mean": torch.as_tensor(batch.visual_mean, dtype=torch.float32, device=device),
        "visual_attn": torch.as_tensor(batch.visual_attn, dtype=torch.float32, device=device),
        "stats": torch.as_tensor(batch.stats, dtype=torch.float32, device=device),
        "targets": torch.as_tensor(batch.targets, dtype=torch.float32, device=device),
    }


def _standardizer(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = value.double().mean(dim=0).float()
    scale = value.double().std(dim=0, correction=0).float()
    scale = torch.where(scale < 1e-6, torch.ones_like(scale), scale)
    return mean, scale


def _train_linear_residual(
    layer: nn.Linear,
    features: torch.Tensor,
    targets: torch.Tensor,
    offset: torch.Tensor,
    *,
    steps: int,
    learning_rate: float,
    l2: float,
) -> list[dict[str, float]]:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    optimizer = torch.optim.Adam(layer.parameters(), lr=learning_rate)
    history: list[dict[str, float]] = []
    checkpoints = {0, steps // 4, steps // 2, 3 * steps // 4, steps - 1}
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = offset + layer(features).squeeze(-1)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        penalty = 0.5 * l2 * layer.weight.square().sum()
        loss = bce + penalty
        loss.backward()
        optimizer.step()
        if step in checkpoints:
            history.append({
                "step": float(step + 1),
                "loss": float(loss.detach().cpu()),
                "bce": float(bce.detach().cpu()),
                "l2_penalty": float(penalty.detach().cpu()),
            })
    return history


def _sigmoid_numpy(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    output = np.empty_like(logits)
    positive = logits >= 0
    output[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exponential = np.exp(logits[~positive])
    output[~positive] = exponential / (1.0 + exponential)
    return output


def _auroc(probability: np.ndarray, target: np.ndarray) -> float:
    """Mann--Whitney AUROC with half credit for score ties."""

    probability = np.asarray(probability, dtype=np.float64)
    target = np.asarray(target, dtype=np.int64)
    positive = probability[target == 1]
    negative = probability[target == 0]
    if len(positive) == 0 or len(negative) == 0:
        raise ValueError("AUROC requires both target classes")
    comparison = positive[:, None] - negative[None, :]
    return float((np.sum(comparison > 0) + 0.5 * np.sum(comparison == 0)) / comparison.size)


def _ece10(probability: np.ndarray, target: np.ndarray) -> float:
    value = 0.0
    probability = np.asarray(probability, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    for lower, upper in zip(np.linspace(0.0, 0.9, 10), np.linspace(0.1, 1.0, 10)):
        mask = (probability > lower) & (probability <= upper)
        if mask.any():
            value += float(mask.mean()) * abs(float(probability[mask].mean() - target[mask].mean()))
    return float(value)


def _fit_temperature(logits: np.ndarray, targets: np.ndarray) -> tuple[float, dict[str, Any]]:
    from scipy.optimize import minimize_scalar

    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)

    def objective(log_temperature: float) -> float:
        scaled = logits / float(np.exp(log_temperature))
        return float(np.mean(
            np.maximum(scaled, 0.0) - scaled * targets + np.log1p(np.exp(-np.abs(scaled)))
        ))

    result = minimize_scalar(objective, bounds=(-4.0, 4.0), method="bounded")
    if not result.success:
        raise RuntimeError(f"temperature fitting failed: {result.message}")
    temperature = float(np.exp(result.x))
    return temperature, {
        "temperature": temperature,
        "calibration_bce_before": objective(0.0),
        "calibration_bce_after": float(result.fun),
        "n": int(len(targets)),
        "optimizer": "bounded scalar minimization over log(T) in [-4,4]",
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_dualread(
    natural_training_batch: FeatureBatch,
    *,
    config: DualReadConfig | None = None,
    device: str | torch.device = "cpu",
) -> tuple[DualReadModel, dict[str, Any]]:
    """Fit frozen DualRead-v1 heads on one actor's natural generated states.

    The deterministic image split is performed internally.  Evaluation/test/OOD
    rows must not be passed to this function.
    """

    config = config or DualReadConfig()
    config.validate()
    n, hidden_size = natural_training_batch.validate()
    fit_indices, calibration_indices = split_fit_calibration(
        natural_training_batch.image_ids, config
    )
    fit = natural_training_batch.subset(fit_indices)
    calibration = natural_training_batch.subset(calibration_indices)
    if len(np.unique(fit.targets)) < 2 or len(np.unique(calibration.targets)) < 2:
        raise ValueError("fit and calibration partitions must both contain correct and wrong answers")

    _seed_everything(config.seed)
    model = DualReadModel(hidden_size, config).to(device)
    fit_tensors = _batch_tensors(fit, device)
    calibration_tensors = _batch_tensors(calibration, device)

    # Fit-only standardization, exactly matching the frozen nested P-visual recipe.
    visual_fit_raw = raw_visual_block(
        fit_tensors["answer_mean"], fit_tensors["visual_mean"], fit_tensors["visual_attn"]
    ).to(device)
    with torch.no_grad():
        model.base_mean.copy_(_standardizer(fit_tensors["answer_close"])[0])
        model.base_scale.copy_(_standardizer(fit_tensors["answer_close"])[1])
        model.stats_mean.copy_(_standardizer(fit_tensors["stats"])[0])
        model.stats_scale.copy_(_standardizer(fit_tensors["stats"])[1])
        model.visual_mean.copy_(_standardizer(visual_fit_raw)[0])
        model.visual_scale.copy_(_standardizer(visual_fit_raw)[1])

    base_fit = model._standardize(
        fit_tensors["answer_close"], model.base_mean, model.base_scale
    )
    stats_fit = model._standardize(fit_tensors["stats"], model.stats_mean, model.stats_scale)
    visual_fit = model._standardize(visual_fit_raw, model.visual_mean, model.visual_scale)
    zero_offset = torch.zeros(len(fit_indices), dtype=torch.float32, device=device)
    history: dict[str, Any] = {}
    if config.include_answer_state:
        history["p_natural"] = _train_linear_residual(
            model.base, base_fit, fit_tensors["targets"], zero_offset,
            steps=config.pvisual_steps, learning_rate=config.pvisual_learning_rate,
            l2=config.base_l2,
        )
        with torch.no_grad():
            base_offset = model.base(base_fit).squeeze(-1).detach()
    else:
        # model.base stays zero-initialized, so p_natural is identically zero and
        # the visual residual is fitted against no answer-state offset.
        history["p_natural"] = {"skipped": True}
        base_offset = zero_offset
    if config.include_decoder_stats:
        history["p_stats"] = _train_linear_residual(
            model.stats, stats_fit, fit_tensors["targets"], base_offset,
            steps=config.pvisual_steps, learning_rate=config.pvisual_learning_rate,
            l2=config.stats_l2,
        )
        with torch.no_grad():
            stats_offset = base_offset + model.stats(stats_fit).squeeze(-1).detach()
    else:
        # model.stats stays at its zero initialization, so the p_stats logit is
        # identically the p_natural logit and p_visual = base + visual.
        history["p_stats"] = {"skipped": True}
        stats_offset = base_offset
    history["p_visual"] = _train_linear_residual(
        model.visual, visual_fit, fit_tensors["targets"], stats_offset,
        steps=config.pvisual_steps, learning_rate=config.pvisual_learning_rate,
        l2=config.visual_l2,
    )

    # Fixed PIK architecture and optimizer; calibration images select the epoch.
    _seed_everything(config.seed)
    model.pik = PIKHead(hidden_size, config.pik_hidden_layers, config.pik_dropout).to(device)
    optimizer = torch.optim.Adam(
        model.pik.parameters(),
        lr=config.pik_learning_rate,
        weight_decay=config.pik_weight_decay,
    )
    positives = float((fit_tensors["targets"] == 1).sum().item())
    negatives = float((fit_tensors["targets"] == 0).sum().item())
    pos_weight = torch.as_tensor([negatives / max(positives, 1.0)], device=device)
    best_score = -math.inf
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    patience = 0
    pik_history: list[dict[str, float]] = []
    for epoch in range(config.pik_max_epochs):
        model.pik.train()
        permutation = torch.randperm(len(fit_indices), device=device)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, len(fit_indices), config.pik_batch_size):
            index = permutation[start : start + config.pik_batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model.pik(fit_tensors["prompt_state"][index])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, fit_tensors["targets"][index], pos_weight=pos_weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.pik.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            batches += 1
        model.pik.eval()
        with torch.inference_mode():
            calibration_logits = model.pik(calibration_tensors["prompt_state"]).float().cpu().numpy()
        probability = _sigmoid_numpy(calibration_logits)
        target = np.asarray(calibration.targets, dtype=np.int64)
        score = 0.6 * _auroc(probability, target) + 0.4 * (1.0 - _ece10(probability, target))
        pik_history.append({
            "epoch": float(epoch + 1),
            "loss": epoch_loss / max(batches, 1),
            "selection_score": score,
        })
        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.pik.state_dict().items()
            }
            patience = 0
        else:
            patience += 1
        if patience >= config.pik_patience:
            break
    if best_state is None:
        raise RuntimeError("PIK training produced no checkpoint")
    model.pik.load_state_dict(best_state)
    model.pik.to(device).eval()
    history["pik"] = pik_history

    with torch.inference_mode():
        calibration_logits = model.logits(
            calibration_tensors["prompt_state"], calibration_tensors["answer_close"],
            calibration_tensors["answer_mean"], calibration_tensors["visual_mean"],
            calibration_tensors["visual_attn"], calibration_tensors["stats"],
        )
    temperatures: dict[str, Any] = {}
    target = np.asarray(calibration.targets, dtype=np.float64)
    temperature_targets = {
        "pik": "pik_temperature",
        "p_natural": "pnatural_temperature",
        "p_stats": "pstats_temperature",
        "p_visual": "pvisual_temperature",
    }
    for name, buffer_name in temperature_targets.items():
        value, audit = _fit_temperature(
            calibration_logits[name].float().cpu().numpy(), target
        )
        getattr(model, buffer_name).fill_(value)
        temperatures[name] = audit

    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    report = {
        "schema": SCHEMA,
        "recipe_id": RECIPE_ID,
        "config": asdict(config),
        "data": {
            "rows": n,
            "hidden_size": hidden_size,
            "fit_rows": int(len(fit_indices)),
            "calibration_rows": int(len(calibration_indices)),
            "fit_images": int(len(set(fit.image_ids))),
            "calibration_images": int(len(set(calibration.image_ids))),
            "fit_positive_rate": float(np.mean(fit.targets)),
            "calibration_positive_rate": float(np.mean(calibration.targets)),
        },
        "pik": {
            "best_epoch": best_epoch,
            "best_selection_score": best_score,
            "parameters": sum(parameter.numel() for parameter in model.pik.parameters()),
            "selection": "0.6*AUROC+0.4*(1-ECE10) on image-held-out training calibration",
        },
        "temperatures": temperatures,
        "history": history,
    }
    return model, report


def save_dualread(
    path: str | Path,
    model: DualReadModel,
    *,
    report: Mapping[str, Any] | None = None,
    actor_identity: Mapping[str, Any] | None = None,
) -> None:
    """Save heads with an explicit actor identity to prevent cross-actor misuse."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": SCHEMA,
        "recipe_id": RECIPE_ID,
        "hidden_size": model.hidden_size,
        "config": asdict(model.config),
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "actor_identity": dict(actor_identity or {}),
        "report": dict(report or {}),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_dualread(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[DualReadModel, dict[str, Any]]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if payload.get("schema") != SCHEMA or payload.get("recipe_id") != RECIPE_ID:
        raise ValueError("not a compatible DualRead-v1 bundle")
    config_data = dict(payload["config"])
    config_data["pik_hidden_layers"] = tuple(config_data["pik_hidden_layers"])
    config = DualReadConfig(**config_data)
    model = DualReadModel(int(payload["hidden_size"]), config)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(map_location).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    metadata = {
        "schema": payload["schema"],
        "recipe_id": payload["recipe_id"],
        "actor_identity": payload.get("actor_identity", {}),
        "report": payload.get("report", {}),
    }
    return model, metadata


def recipe_json() -> str:
    """Machine-readable frozen defaults for manifests and migration audits."""

    return json.dumps({
        "schema": SCHEMA,
        "recipe_id": RECIPE_ID,
        "config": asdict(DualReadConfig()),
        "stat_names": STAT_NAMES,
        "training_rows": "natural generated answers only",
        "forbidden_fit_inputs": [
            "matched pairs", "counterfactual prefixes", "blank images",
            "confidence tokens", "test/OOD rows",
        ],
    }, indent=2, sort_keys=True)


if __name__ == "__main__":
    print(recipe_json())
