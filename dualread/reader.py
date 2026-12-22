#!/usr/bin/env python3
"""DualRead reference implementation for a frozen actor.

PSR uses the final prompt state. PER combines the answer-close state
with pooled visual features. The checkpoint keys ``pik`` and ``p_visual``
correspond to PSR and the full PER score, respectively. Fit a reader for
each actor and checkpoint. See README.md for the inference and fitting commands.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import nn

__all__ = [
    "DualReadConfig",
    "TokenPositions",
    "SampleFeatures",
    "FeatureBatch",
    "DualRead",
    "extract_features",
    "pool_answer_visual_states",
    "visual_block",
    "is_calibration_image",
]

RECIPE_ID = "dualread-reference-v1"


# ------------------------------------------------------------------ configuration
@dataclass(frozen=True)
class DualReadConfig:
    """Every constant of the method.  These are the values used in the paper."""

    # Deterministic, image-level fit/calibration split of the training data.  The salt is
    # an opaque frozen constant -- changing its literal value repartitions the calibration
    # images and therefore moves every reported number.
    split_salt: str = "merit-cal-v1"
    calibration_modulus: int = 5          # one image in five is held out for calibration

    # Answer-conditioned visual pooling.
    attention_temperature: float = 0.1    # kappa in the paper

    # Post-answer linear residuals (full-batch, deterministic).
    residual_steps: int = 1000
    residual_learning_rate: float = 1e-3
    state_l2: float = 1e-4                # f_state
    visual_l2: float = 1e-3               # f_evid

    # Pre-answer MLP.  Selected once on one actor and then frozen: moving to a new
    # actor refits the weights but does not re-search the architecture.
    pik_hidden_layers: tuple[int, ...] = (256, 128)
    pik_dropout: float = 0.0
    pik_learning_rate: float = 0.00012760329765975733
    pik_weight_decay: float = 2.0166473137361054e-6
    pik_batch_size: int = 32
    pik_max_epochs: int = 200
    pik_patience: int = 20

    # Fusion: fixed, not learned, never tuned on test data.
    fusion_visual_weight: float = 0.5
    probability_epsilon: float = 1e-6

    seed: int = 20260717

    def validate(self) -> None:
        if self.calibration_modulus < 2:
            raise ValueError("calibration_modulus must be at least 2")
        if self.attention_temperature <= 0:
            raise ValueError("attention_temperature must be positive")
        if not 0.0 <= self.fusion_visual_weight <= 1.0:
            raise ValueError("fusion_visual_weight must lie in [0,1]")


# ------------------------------------------------------------------- feature side
@dataclass(frozen=True)
class TokenPositions:
    """Absolute positions in the replayed prompt+answer sequence.

    prompt_last   last non-padding prompt token, i.e. the state the actor would
                  generate from.  Read *before* any answer token exists.
    answer_close  the closing position of the answer span.
    answer_tokens every position inside the answer span.
    image_tokens  every image-token position.
    """

    prompt_last: int
    answer_close: int
    answer_tokens: Sequence[int]
    image_tokens: Sequence[int]


@dataclass(frozen=True)
class SampleFeatures:
    """Per-question states.  No gold label and no confidence token enter here."""

    prompt_state: np.ndarray   # [D]  pre-answer
    answer_close: np.ndarray   # [D]  answer commitment
    answer_mean: np.ndarray    # [D]  mean over answer tokens
    visual_mean: np.ndarray    # [D]  mean over image tokens
    visual_attn: np.ndarray    # [D]  answer-conditioned image pool


@dataclass
class FeatureBatch:
    prompt_state: np.ndarray   # [N, D]
    answer_close: np.ndarray
    answer_mean: np.ndarray
    visual_mean: np.ndarray
    visual_attn: np.ndarray

    @classmethod
    def stack(cls, samples: Iterable[SampleFeatures]) -> "FeatureBatch":
        samples = list(samples)
        if not samples:
            raise ValueError("no samples")
        return cls(**{
            name: np.stack([getattr(s, name) for s in samples]).astype(np.float32)
            for name in ("prompt_state", "answer_close", "answer_mean",
                         "visual_mean", "visual_attn")
        })

    def validate(self) -> tuple[int, int]:
        shapes = {name: getattr(self, name).shape for name in
                  ("prompt_state", "answer_close", "answer_mean",
                   "visual_mean", "visual_attn")}
        first = next(iter(shapes.values()))
        if len(first) != 2:
            raise ValueError("features must have shape [N, D]")
        if any(shape != first for shape in shapes.values()):
            raise ValueError(f"inconsistent feature shapes: {shapes}")
        return first


# Equations (1)–(4) average answer and image states and pool visual evidence.
def pool_answer_visual_states(
    answer_states: np.ndarray | torch.Tensor,
    visual_states: np.ndarray | torch.Tensor,
    *,
    temperature: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Answer mean, image mean, and the answer-conditioned image pool.

    The pooling has no parameters: cosine similarity between the mean answer
    state and each image-token state, softmaxed at a fixed temperature.  It
    summarises the image positions that are representationally aligned with the
    answer.  It is not, and is not claimed to be, pixel-level localization.
    """
    answer = _tensor(answer_states)
    visual = _tensor(visual_states)
    if answer.ndim != 2 or visual.ndim != 2:
        raise ValueError("answer_states and visual_states must be rank 2")
    if answer.shape[0] == 0 or visual.shape[0] == 0:
        raise ValueError("answer_states and visual_states must be non-empty")
    if answer.shape[1] != visual.shape[1]:
        raise ValueError("answer and image states must share a hidden size")
    answer_mean = answer.mean(dim=0)
    visual_mean = visual.mean(dim=0)
    query = torch.nn.functional.normalize(answer_mean, dim=-1)
    keys = torch.nn.functional.normalize(visual, dim=-1)
    weights = torch.softmax((keys @ query) / temperature, dim=0)
    return answer_mean, visual_mean, (weights[:, None] * visual).sum(dim=0)


# Equation (5) builds the four-part visual interaction vector.
def visual_block(
    answer_mean: np.ndarray | torch.Tensor,
    visual_mean: np.ndarray | torch.Tensor,
    visual_attn: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """[ v_mean ; v_attn ; h_ans * v_attn ; |h_ans - v_attn| ], shape [N, 4D].

    The bare answer state is deliberately excluded: the answer enters only
    through its interaction with visual evidence.
    """
    answer, mean, attended = _tensor(answer_mean), _tensor(visual_mean), _tensor(visual_attn)
    if answer.ndim != 2 or answer.shape != mean.shape or answer.shape != attended.shape:
        raise ValueError("inputs must share shape [N, D]")
    return torch.cat([mean, attended, answer * attended, torch.abs(answer - attended)], dim=1)


def extract_features(
    last_hidden_state: np.ndarray | torch.Tensor,
    positions: TokenPositions,
    *,
    attention_temperature: float = 0.1,
) -> SampleFeatures:
    """Pull the five states out of one replayed final-layer sequence [L, D].

    Padding must already be removed.  Everything here is a read: no gold label,
    no verbalized confidence token, and no answer text enters.
    """
    hidden = _tensor(last_hidden_state)
    if hidden.ndim != 2:
        raise ValueError("last_hidden_state must have shape [sequence, hidden]")
    length = int(hidden.shape[0])
    answer_idx = torch.as_tensor(list(positions.answer_tokens), dtype=torch.long,
                                 device=hidden.device)
    image_idx = torch.as_tensor(list(positions.image_tokens), dtype=torch.long,
                                device=hidden.device)
    if answer_idx.numel() == 0 or image_idx.numel() == 0:
        raise ValueError("answer_tokens and image_tokens must be non-empty")
    every = [positions.prompt_last, positions.answer_close,
             *answer_idx.tolist(), *image_idx.tolist()]
    if min(every) < 0 or max(every) >= length:
        raise IndexError("a token position falls outside last_hidden_state")
    answer_mean, visual_mean, visual_attn = pool_answer_visual_states(
        hidden.index_select(0, answer_idx),
        hidden.index_select(0, image_idx),
        temperature=attention_temperature,
    )
    npy = lambda t: t.detach().cpu().numpy().astype(np.float32)  # noqa: E731
    return SampleFeatures(
        prompt_state=npy(hidden[positions.prompt_last]),
        answer_close=npy(hidden[positions.answer_close]),
        answer_mean=npy(answer_mean),
        visual_mean=npy(visual_mean),
        visual_attn=npy(visual_attn),
    )


# --------------------------------------------------------------------- fit/deploy
def is_calibration_image(image_id: str, *, salt: str = "merit-cal-v1", modulus: int = 5) -> bool:
    """Deterministic image-level hold-out.

    Keyed on the image, not the question, so an image never appears in both the
    fitting and the calibration partition.
    """
    digest = hashlib.sha256(f"{salt}|{image_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % modulus == 0


class _PIKHead(nn.Module):
    def __init__(self, hidden_size: int, layers: Sequence[int], dropout: float):
        super().__init__()
        dims = [hidden_size, *layers]
        blocks: list[nn.Module] = []
        for left, right in zip(dims[:-1], dims[1:]):
            blocks.extend([nn.Linear(left, right), nn.ReLU()])
            if dropout > 0:
                blocks.append(nn.Dropout(dropout))
        blocks.append(nn.Linear(dims[-1], 1))
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class DualRead(nn.Module):
    """Fitted heads, feature standardization, and per-branch temperatures."""

    def __init__(self, hidden_size: int, config: DualReadConfig | None = None):
        super().__init__()
        self.config = config or DualReadConfig()
        self.config.validate()
        self.hidden_size = int(hidden_size)

        self.pik = _PIKHead(self.hidden_size, self.config.pik_hidden_layers,
                            self.config.pik_dropout)
        self.state = nn.Linear(self.hidden_size, 1)       # f_state
        self.visual = nn.Linear(4 * self.hidden_size, 1)  # f_evid
        for layer in (self.state, self.visual):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

        for name, size in (("state", self.hidden_size), ("visual", 4 * self.hidden_size)):
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_scale", torch.ones(size))
        for name in ("pik", "post"):
            self.register_buffer(f"{name}_temperature", torch.ones(()))

    # -- inference ---------------------------------------------------------
    # Equation (6) adds the learned visual residual to P-State.
    def logits(self, batch: FeatureBatch, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
        t = _batch_tensors(batch, device)
        state_x = (t["answer_close"] - self.state_mean) / self.state_scale
        visual_x = (
            visual_block(t["answer_mean"], t["visual_mean"], t["visual_attn"]).to(device)
            - self.visual_mean
        ) / self.visual_scale
        post_state = self.state(state_x).squeeze(-1)
        return {
            "pik": self.pik(t["prompt_state"]),
            "p_state": post_state,
            "p_visual": post_state + self.visual(visual_x).squeeze(-1),
        }

    # Equation (7) calibrates PSR and PER separately.
    def predict(self, batch: FeatureBatch, device: str | torch.device = "cpu") -> dict[str, np.ndarray]:
        """Calibrated probabilities.  ``dualread`` is the deployed score."""
        self.eval()
        with torch.inference_mode():
            raw = self.logits(batch, device)
            pik = torch.sigmoid(raw["pik"] / self.pik_temperature)
            post = torch.sigmoid(raw["p_visual"] / self.post_temperature)
            fused = self._fuse(pik, post)
            # p_state is exposed for the ablation reported in the paper; it is
            # calibrated with the post-answer temperature, being its prefix.
            p_state = torch.sigmoid(raw["p_state"] / self.post_temperature)
        return {k: v.float().cpu().numpy() for k, v in
                {"pik": pik, "p_state": p_state, "p_visual": post, "dualread": fused}.items()}

    # Equation (8) averages the calibrated log odds with equal weights.
    def _fuse(self, pik: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        eps, w = self.config.probability_epsilon, self.config.fusion_visual_weight
        return torch.sigmoid(
            (1.0 - w) * torch.logit(torch.clamp(pik, eps, 1 - eps))
            + w * torch.logit(torch.clamp(post, eps, 1 - eps))
        )

    # -- fitting -----------------------------------------------------------
    @classmethod
    def fit(
        cls,
        batch: FeatureBatch,
        labels: np.ndarray,
        image_ids: Sequence[str],
        *,
        config: DualReadConfig | None = None,
        device: str | torch.device = "cpu",
    ) -> tuple["DualRead", dict[str, Any]]:
        """Fit on training questions only.

        ``labels`` is 1 if the actor's natural answer was graded correct.  The
        image-disjoint calibration partition is derived internally from
        ``image_ids``; the caller must not pass validation or test rows.
        """
        config = config or DualReadConfig()
        config.validate()
        n, hidden_size = batch.validate()
        labels = np.asarray(labels, dtype=np.int64)
        if len(labels) != n or len(image_ids) != n:
            raise ValueError("labels, image_ids and features must agree in length")

        flags = np.asarray([
            is_calibration_image(str(i), salt=config.split_salt,
                                 modulus=config.calibration_modulus)
            for i in image_ids
        ])
        fit_idx, cal_idx = np.flatnonzero(~flags), np.flatnonzero(flags)
        if len(fit_idx) == 0 or len(cal_idx) == 0:
            raise ValueError("the split produced an empty partition")
        if len(np.unique(labels[fit_idx])) < 2 or len(np.unique(labels[cal_idx])) < 2:
            raise ValueError("both partitions need correct and incorrect answers")

        _seed_everything(config.seed)
        model = cls(hidden_size, config).to(device)
        fit_t = _batch_tensors(_subset(batch, fit_idx), device)
        cal_t = _batch_tensors(_subset(batch, cal_idx), device)
        fit_y = torch.as_tensor(labels[fit_idx], dtype=torch.float32, device=device)

        # Standardization statistics come from the fitting partition only.
        visual_fit_raw = visual_block(
            fit_t["answer_mean"], fit_t["visual_mean"], fit_t["visual_attn"]
        ).to(device)
        with torch.no_grad():
            for name, source in (("state", fit_t["answer_close"]), ("visual", visual_fit_raw)):
                mean, scale = _standardizer(source)
                getattr(model, f"{name}_mean").copy_(mean)
                getattr(model, f"{name}_scale").copy_(scale)
        state_fit = (fit_t["answer_close"] - model.state_mean) / model.state_scale
        visual_fit = (visual_fit_raw - model.visual_mean) / model.visual_scale

        history: dict[str, Any] = {}
        # 1. answer-commitment term, fitted against a zero offset.
        history["p_state"] = _fit_residual(
            model.state, state_fit, fit_y, torch.zeros_like(fit_y),
            steps=config.residual_steps, lr=config.residual_learning_rate,
            l2=config.state_l2,
        )
        with torch.no_grad():
            offset = model.state(state_fit).squeeze(-1).detach()
        # 2. visual residual, fitted on top of the frozen answer-state logit.
        history["p_visual"] = _fit_residual(
            model.visual, visual_fit, fit_y, offset,
            steps=config.residual_steps, lr=config.residual_learning_rate,
            l2=config.visual_l2,
        )
        # 3. pre-answer head; the calibration images choose the epoch.
        history["pik"] = _fit_pik(model, fit_t, cal_t, fit_y,
                                  np.asarray(labels[cal_idx]), config, device)

        # 4. one scalar temperature per branch, on calibration images only.
        with torch.inference_mode():
            cal_logits = model.logits(_subset(batch, cal_idx), device)
        target = labels[cal_idx].astype(np.float64)
        temperatures = {}
        for branch, buffer in (("pik", "pik_temperature"), ("p_visual", "post_temperature")):
            value, audit = _fit_temperature(cal_logits[branch].float().cpu().numpy(), target)
            getattr(model, buffer).fill_(value)
            temperatures[branch] = audit

        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        report = {
            "recipe_id": RECIPE_ID,
            "rows": int(n),
            "hidden_size": int(hidden_size),
            "fit_rows": int(len(fit_idx)),
            "calibration_rows": int(len(cal_idx)),
            "fit_images": len({str(image_ids[i]) for i in fit_idx}),
            "calibration_images": len({str(image_ids[i]) for i in cal_idx}),
            "temperatures": temperatures,
            "history": history,
        }
        return model, report


# ------------------------------------------------------------------------ helpers
def _tensor(value: np.ndarray | torch.Tensor) -> torch.Tensor:
    return value.float() if isinstance(value, torch.Tensor) else torch.as_tensor(
        np.asarray(value, dtype=np.float32)
    )


def _subset(batch: FeatureBatch, index: np.ndarray) -> FeatureBatch:
    return FeatureBatch(**{
        name: getattr(batch, name)[index] for name in
        ("prompt_state", "answer_close", "answer_mean", "visual_mean", "visual_attn")
    })


def _batch_tensors(batch: FeatureBatch, device: str | torch.device) -> dict[str, torch.Tensor]:
    return {
        name: torch.as_tensor(getattr(batch, name), dtype=torch.float32, device=device)
        for name in ("prompt_state", "answer_close", "answer_mean",
                     "visual_mean", "visual_attn")
    }


def _standardizer(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = x.mean(dim=0)
    scale = x.std(dim=0)
    scale = torch.where(scale < 1e-6, torch.ones_like(scale), scale)
    return mean, scale


def _seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fit_residual(layer, features, targets, offset, *, steps, lr, l2) -> list[dict[str, float]]:
    """Full-batch Adam on a linear residual added to a frozen offset logit."""
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    optimizer = torch.optim.Adam(layer.parameters(), lr=lr)
    history: list[dict[str, float]] = []
    marks = {0, steps // 2, steps - 1}
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = offset + layer(features).squeeze(-1)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        loss = bce + 0.5 * l2 * layer.weight.square().sum()
        loss.backward()
        optimizer.step()
        if step in marks:
            history.append({"step": float(step + 1), "loss": float(loss.detach().cpu())})
    return history


def _fit_pik(model, fit_t, cal_t, fit_y, cal_y, config, device) -> dict[str, Any]:
    """Class-weighted BCE; the calibration images select the epoch."""
    _seed_everything(config.seed)
    model.pik = _PIKHead(model.hidden_size, config.pik_hidden_layers,
                         config.pik_dropout).to(device)
    optimizer = torch.optim.Adam(model.pik.parameters(), lr=config.pik_learning_rate,
                                 weight_decay=config.pik_weight_decay)
    positives = float((fit_y == 1).sum().item())
    negatives = float((fit_y == 0).sum().item())
    pos_weight = torch.as_tensor([negatives / max(positives, 1.0)], device=device)

    best_score, best_epoch, best_state, patience = -math.inf, -1, None, 0
    for epoch in range(config.pik_max_epochs):
        model.pik.train()
        order = torch.randperm(len(fit_y), device=device)
        for start in range(0, len(fit_y), config.pik_batch_size):
            index = order[start:start + config.pik_batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model.pik(fit_t["prompt_state"][index]), fit_y[index], pos_weight=pos_weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.pik.parameters(), 1.0)
            optimizer.step()
        model.pik.eval()
        with torch.inference_mode():
            probability = _sigmoid(model.pik(cal_t["prompt_state"]).float().cpu().numpy())
        # Selection balances ranking against calibration so neither is sacrificed.
        score = 0.6 * _auroc(probability, cal_y) + 0.4 * (1.0 - _ece(probability, cal_y))
        if score > best_score:
            best_score, best_epoch, patience = score, epoch + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.pik.state_dict().items()}
        else:
            patience += 1
            if patience >= config.pik_patience:
                break
    if best_state is None:
        raise RuntimeError("PIK training produced no checkpoint")
    model.pik.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "best_selection_score": float(best_score),
            "selection": "0.6*AUROC + 0.4*(1-ECE10) on held-out calibration images"}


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
    }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _auroc(confidence: np.ndarray, targets: np.ndarray) -> float:
    """Rank AUROC with ties counted as one half."""
    targets = np.asarray(targets, dtype=np.int64)
    positives, negatives = int((targets == 1).sum()), int((targets == 0).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(confidence, kind="mergesort")
    ranks = np.empty(len(confidence), dtype=np.float64)
    sorted_values, i = confidence[order], 0
    while i < len(sorted_values):
        j = i
        while j + 1 < len(sorted_values) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[targets == 1].sum() - positives * (positives + 1) / 2.0)
                 / (positives * negatives))


def _ece(confidence: np.ndarray, targets: np.ndarray, bins: int = 10) -> float:
    """Equal-width expected calibration error; empty bins are skipped."""
    confidence, targets = np.asarray(confidence), np.asarray(targets, dtype=np.float64)
    edges, total = np.linspace(0.0, 1.0, bins + 1), 0.0
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (confidence >= lo) & (confidence < hi) if b < bins - 1 else (confidence >= lo)
        if not mask.any():
            continue
        total += mask.mean() * abs(targets[mask].mean() - confidence[mask].mean())
    return float(total)
