"""Loader-side wiring for the frozen schedule (PROTOCOL_v2 E0 integration, CPU logic).

The verl dataset must consume the registry-located per-seed schedule DIRECTLY (not read a plain
train manifest and try to re-match). This module is the CPU-complete, unit-tested logic the
fork's ``create_dataloader`` / ``RLHFDataset`` wraps:

  * :func:`build_schedule_examples` -> the ordered list of per-slot example dicts (joined to the
    source QA content by qa_id; padding slots reuse content but their identity is
    ``schedule_row_id``), carrying every META key so ``collate_fn`` puts them on non_tensor_batch;
  * :func:`assign_rollout_seeds` -> AFTER the trainer's G-interleaved repeat, the per-rollout
    ``request_seed = h(seed, epoch, qa_id, rollout_idx)``;
  * :func:`per_rollout_sampling_plan` -> the G separate ``n=1`` seeded requests the rollout
    worker MUST issue (a single ``n=8`` request cannot carry 8 distinct seeds — see the freeze
    doc's fork-integration spec);
  * :func:`masked_mean_loss` / :func:`expand_loss_weight` -> the loss-weight masking (padding
    weight 0) in the correct masked-mean form so padding never shrinks real gradients.

The order is fixed (shuffle=false, SequentialSampler); consumption is verified against the
schedule hash via :mod:`schedule_loader`. Torch-free.
"""

from __future__ import annotations

import numpy as np

from .dataproto_contract import META_KEYS, row_meta_from_schedule
from .schedule_loader import read_schedule, verify_schedule_integrity, load_registry, locate_schedule
from .seed_derivation import prompt_request_seed
from ..data.schema import read_manifest


class ScheduleDatasetError(RuntimeError):
    """Fail-closed error for schedule-dataset construction."""


def build_schedule_examples(schedule_rows: list[dict], train_records: list[dict],
                            experiment_seed: int) -> list[dict]:
    """Ordered per-slot example dicts. Real slots join the source QA by qa_id; padding slots
    reuse a real image/prompt for batch shape but are marked inert with a unique schedule_row_id.
    Each example carries META_KEYS (-> non_tensor_batch) plus prompt/image content + ground_truth."""
    by_qa = {r["qa_id"]: r for r in train_records}
    if not train_records:
        raise ScheduleDatasetError("empty train manifest")
    filler = train_records[0]                          # deterministic content filler for padding
    examples = []
    for row in schedule_rows:
        is_pad = bool(row["is_padding"])
        src = by_qa.get(row["qa_id"]) if not is_pad else filler
        if not is_pad and src is None:
            raise ScheduleDatasetError(f"schedule qa_id {row['qa_id']!r} absent from train manifest")
        meta = row_meta_from_schedule(
            row, uid=None,                              # uid assigned by the trainer per prompt
            answer_type=(src["answer_type"] if src else None),
            request_seed=None)                          # per-rollout; assigned after G-expansion
        ex = {k: meta[k] for k in META_KEYS}
        ex.update({
            "epoch": row["epoch"],                     # for per-prompt seed (also in schedule_row_id)
            "prompt": src["question_raw"] if src else filler["question_raw"],
            "image_path": src["image_path"] if src else filler["image_path"],
            "ground_truth": src["gold_raw"] if src else filler["gold_raw"],
        })
        examples.append(ex)
    return examples


def load_schedule_for_run(registry_path, experiment_seed, *, root, train_manifest_path,
                          train_manifest_sha256, pair_edges_sha256) -> list[dict]:
    """Locate + integrity-verify the frozen schedule for a run, then build its examples."""
    registry = load_registry(registry_path)
    sched_path = locate_schedule(registry, experiment_seed, root=root)
    rows = read_schedule(sched_path)
    verify_schedule_integrity(registry, experiment_seed, rows,
                              train_manifest_sha256=train_manifest_sha256,
                              pair_edges_sha256=pair_edges_sha256)
    train = [r.to_json_dict() for r in read_manifest(train_manifest_path)]
    return build_schedule_examples(rows, train, experiment_seed)


def assign_prompt_seeds(prompt_metas: list[dict], experiment_seed: int) -> list[dict]:
    """Per-PROMPT request seed (E3 seed amendment): s_request = h(protocol, seed, epoch,
    schedule_row_id), used with a single n=G request. Padding also gets a seed keyed by its own
    schedule_row_id (harmless; its rollouts are masked). Returns per-prompt dicts with
    request_seed. rollout_idx 0..G-1 are the ordered outputs of that one controlled stream."""
    out = []
    for pm in prompt_metas:
        rm = dict(pm)
        rm["request_seed"] = prompt_request_seed(experiment_seed, pm["epoch"], pm["schedule_row_id"])
        out.append(rm)
    return out


def prompt_sampling_plan(prompt_metas: list[dict], base_sampling: dict, G: int,
                         experiment_seed: int) -> list[dict]:
    """One ``SamplingParams(seed=s_request, n=G)`` per prompt (NOT G x n=1 — that would repeat
    prefill/vision encode G times and lose shared-prefix/KV throughput). The G completions are
    the ordered output of the single controlled RNG stream. Different prompts in a batch get
    DIFFERENT per-prompt seeds; the rollout worker must build one SamplingParams per prompt (it
    must accept per-prompt seeds, else fail closed -- never fall back to a global fixed seed)."""
    seeded = assign_prompt_seeds(prompt_metas, experiment_seed)
    return [{"schedule_row_id": pm["schedule_row_id"], "qa_id": pm.get("qa_id"),
             "sampling": {**base_sampling, "n": G, "seed": pm["request_seed"]}} for pm in seeded]


def expand_loss_weight(prompt_loss_weights, G: int) -> np.ndarray:
    """Per-prompt loss_weight -> per-rollout (interleaved repeat), matching assign_rollout_seeds."""
    return np.repeat(np.asarray(prompt_loss_weights, dtype=np.float64), G)


def masked_mean_loss(per_token_loss, token_mask, row_weight) -> float:
    """Correct masked-mean: L = sum_{i,t} w_i m_it l_it / sum_{i,t} w_i m_it. Padding rows have
    w_i=0 so they contribute nothing to numerator OR denominator (never shrink real gradients)."""
    l = np.asarray(per_token_loss, dtype=np.float64)
    m = np.asarray(token_mask, dtype=np.float64)
    w = np.asarray(row_weight, dtype=np.float64)[:, None]
    num = float((w * m * l).sum())
    den = float((w * m).sum())
    if den == 0.0:
        raise ScheduleDatasetError("masked-mean denominator is 0 (all rows padding?)")
    return num / den


def effective_prompt_weight(prompt_loss_weights) -> float:
    """Sum of real (non-padding) prompt weights in a batch (read from schedule, not hardcoded)."""
    return float(np.asarray(prompt_loss_weights, dtype=np.float64).sum())
