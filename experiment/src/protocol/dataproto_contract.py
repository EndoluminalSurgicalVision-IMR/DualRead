"""DataProto metadata contract (PROTOCOL E0 common integration).

Defines the exact per-row metadata that must ride on ``DataProto.non_tensor_batch`` from the
frozen schedule loader all the way to ``compute_score``, and the functions the verl loader /
reward manager use to attach, forward and validate it. Keeping this in one place means the
loader, the reward manager and the adapter cannot silently disagree about field names.

The fork's ``BatchFunctionRewardManager`` copies ``non_tensor_batch[k][i]`` into each
``reward_input``; it must forward every key in :data:`META_KEYS`. A fake DataProto here lets us
prove metadata survives serialize -> scatter -> rollout -> gather -> reward without a GPU.

Torch-free; the real ``DataProto`` is duck-compatible (``.non_tensor_batch`` dict of per-row
lists/arrays).
"""

from __future__ import annotations

import json

# Per-row metadata threaded from the schedule to the reward. ``uid`` = the prompt group used
# to keep a prompt's G rollouts together; PAIR matches partners across two uids sharing a pair_id.
META_KEYS = (
    "protocol_phase",   # explicit loader role: train / validation (never inferred from metadata)
    "schedule_row_id",   # unique per schedule slot (never collapses recurring QAs / padding)
    "epoch",             # materialised epoch identity (also seeds per-prompt rollout sampling)
    "uid",               # prompt-group id (G=8 rollouts of one prompt share this)
    "qa_id",
    "image_id",
    "family_id",
    "answer_type",       # open / closed (per-row; drives correct_v2 canonicalisation)
    "pair_id",           # matched-edge id (None if unpaired / padding)
    "partner_id",        # partner qa_id (None if unpaired / padding)
    "loss_weight",       # 1.0 real, 0.0 padding
    "is_padding",
    "pair_eligible",     # bool: real & has a pair_id
    "pair_objective",    # paired-edge centered auxiliary objective identity, else None
    "candidate_answer",  # frozen original-gold candidate shared by edge endpoints
    "candidate_correct", # deterministic candidate correctness at this endpoint
    "confidence_only",   # localise policy credit to the confidence span for this row
    "request_seed",      # per-rollout derived sampling seed (recorded for audit)
)

# ``qa_id`` / ``image_id`` / ``answer_type`` are legitimate validation fields, so they cannot
# be used to infer whether a batch is training.  These keys are exclusive to the materialised
# training schedule and therefore MUST all be absent on validation batches.
TRAIN_ONLY_META_KEYS = (
    "schedule_row_id",
    "uid",
    "pair_id",
    "partner_id",
    "loss_weight",
    "is_padding",
    "pair_eligible",
    "epoch",
)

# A training row must carry both the schedule-only identity above and the common fields needed
# by PAIR grading.  Presence is the contract: nullable values are valid for unpaired/padding
# rows and are checked semantically elsewhere.
TRAIN_REQUIRED_META_KEYS = TRAIN_ONLY_META_KEYS + (
    "qa_id",
    "image_id",
    "family_id",
    "answer_type",
)

VALID_PROTOCOL_PHASES = frozenset({"train", "validation"})


class ContractError(RuntimeError):
    """Fail-closed error for DataProto metadata-contract violations."""


def row_meta_from_schedule(schedule_row: dict, *, uid, answer_type, request_seed) -> dict:
    """Build the per-row metadata dict for one rollout from its schedule slot. ``uid`` and
    ``request_seed`` come from the loader's prompt-group + seed derivation; ``answer_type``
    from the source manifest."""
    is_pad = bool(schedule_row.get("is_padding"))
    pair_id = None if is_pad else schedule_row.get("pair_id")
    return {
        "protocol_phase": "train",
        "schedule_row_id": schedule_row_id(schedule_row),
        "epoch": schedule_row.get("epoch"),
        "uid": uid,
        "qa_id": schedule_row.get("qa_id"),
        "image_id": schedule_row.get("image_id"),
        "family_id": schedule_row.get("family_id"),
        "answer_type": None if is_pad else answer_type,
        "pair_id": pair_id,
        "partner_id": None if is_pad else schedule_row.get("pair_partner_qa_id"),
        "loss_weight": 0.0 if is_pad else float(schedule_row.get("loss_weight", 1.0)),
        "is_padding": is_pad,
        "pair_eligible": (not is_pad) and pair_id is not None,
        "pair_objective": None if is_pad else schedule_row.get("pair_objective"),
        "candidate_answer": None if is_pad else schedule_row.get("candidate_answer"),
        "candidate_correct": None if is_pad else schedule_row.get("candidate_correct"),
        "confidence_only": False if is_pad else bool(schedule_row.get("confidence_only", False)),
        "request_seed": request_seed,
    }


def schedule_row_id(record: dict) -> str:
    return f"s{record['experiment_seed']}:e{record['epoch']}:g{record['global_step']}:p{record['batch_position']}"


def attach_to_non_tensor_batch(non_tensor_batch: dict, row_metas: list[dict]) -> dict:
    """Write the metadata columns into a ``non_tensor_batch`` dict (loader side)."""
    for key in META_KEYS:
        non_tensor_batch[key] = [rm.get(key) for rm in row_metas]
    return non_tensor_batch


def forward_meta(non_tensor_batch: dict, i: int) -> dict:
    """Extract one row's metadata for the reward manager to merge into ``reward_input``.
    Only forwards keys actually present (backward compatible with non-v2 runs)."""
    return {k: non_tensor_batch[k][i] for k in META_KEYS if k in non_tensor_batch}


def validate_meta_present(reward_inputs: list[dict], *, require: bool = True) -> bool:
    """Fail-closed check that every reward_input carries the v2 metadata (used by a v2 run to
    refuse silent RLCR degradation). Returns True if fully present."""
    need = ("uid", "pair_id", "qa_id", "loss_weight", "is_padding")
    missing_counts = {k: sum(1 for ri in reward_inputs if k not in ri) for k in need}
    ok = all(v == 0 for v in missing_counts.values())
    if require and not ok:
        sample_keys = sorted(reward_inputs[0].keys()) if reward_inputs else []
        raise ContractError(
            "protocol-v2 metadata missing from reward_inputs (loader+reward-manager forwarding "
            f"not wired). n_rows={len(reward_inputs)} missing_per_key={missing_counts} "
            f"sample_row_keys={sample_keys}")
    return ok


def _normalise_phase(value, *, key: str, row_index: int) -> str | None:
    if value is None:
        return None
    phase = str(value).strip().lower()
    if phase not in VALID_PROTOCOL_PHASES:
        raise ContractError(
            f"unknown {key}={value!r} at reward row {row_index}; "
            f"expected one of {sorted(VALID_PROTOCOL_PHASES)}")
    return phase


def validate_pair_batch_identity(reward_inputs: list[dict]) -> str:
    """Resolve an explicit PAIR batch identity and enforce its metadata state.

    Identity comes only from per-row ``protocol_phase`` or ``split``.  Metadata presence is
    deliberately *not* an identity signal: otherwise a loader bug that drops every schedule
    field can silently turn formal PAIR training into pointwise RLCR.

    ``train`` requires the complete schedule/pair contract on every row.  ``validation``
    permits the common QA/grading fields but rejects *any* training-only schedule field,
    including a fully populated or partially populated mixed state.
    """
    if not reward_inputs:
        raise ContractError("PAIR reward received an empty batch; protocol phase is undefined")

    phases: list[str] = []
    for i, row in enumerate(reward_inputs):
        protocol_phase = _normalise_phase(row.get("protocol_phase"), key="protocol_phase", row_index=i)
        split = _normalise_phase(row.get("split"), key="split", row_index=i)
        if protocol_phase is None and split is None:
            raise ContractError(
                f"PAIR reward row {i} has no explicit protocol_phase or split; "
                "refusing to infer train/validation from metadata presence")
        if protocol_phase is not None and split is not None and protocol_phase != split:
            raise ContractError(
                f"PAIR reward row {i} has conflicting protocol_phase={protocol_phase!r} "
                f"and split={split!r}")
        phases.append(protocol_phase or split)  # at least one is non-None above

    phase_set = set(phases)
    if len(phase_set) != 1:
        raise ContractError(f"mixed protocol phases in one PAIR reward batch: {sorted(phase_set)}")
    phase = phases[0]

    if phase == "train":
        missing_counts = {
            key: sum(1 for row in reward_inputs if key not in row)
            for key in TRAIN_REQUIRED_META_KEYS
        }
        missing_counts = {key: count for key, count in missing_counts.items() if count}
        if missing_counts:
            sample_keys = sorted(reward_inputs[0].keys())
            raise ContractError(
                "PAIR train batch is missing required schedule/pair metadata; refusing "
                f"pointwise fallback. n_rows={len(reward_inputs)} "
                f"missing_per_key={missing_counts} sample_row_keys={sample_keys}")
        return phase

    # Validation is pointwise-only.  Any train-only key is a mixed/ambiguous state, even if
    # every training key happens to be present.
    present_counts = {
        key: sum(1 for row in reward_inputs if key in row)
        for key in TRAIN_ONLY_META_KEYS
    }
    present_counts = {key: count for key, count in present_counts.items() if count}
    if present_counts:
        raise ContractError(
            "PAIR validation batch contains training-only schedule/pair metadata; refusing "
            f"mixed state. n_rows={len(reward_inputs)} present_per_key={present_counts}")
    return phase


# --------------------------------------------------------------------------- #
# Fake DataProto for CPU metadata-survival tests (duck-compatible subset).
# --------------------------------------------------------------------------- #

class FakeDataProto:
    """Minimal stand-in exercising the stages that can drop non-tensor metadata."""

    def __init__(self, non_tensor_batch: dict, batch: dict | None = None):
        self.non_tensor_batch = {k: list(v) for k, v in non_tensor_batch.items()}
        self.batch = batch or {}

    def __len__(self):
        any_col = next(iter(self.non_tensor_batch.values()), [])
        return len(any_col)

    def serialize(self) -> str:
        return json.dumps({"non_tensor_batch": self.non_tensor_batch, "batch": self.batch},
                          sort_keys=True)

    @classmethod
    def deserialize(cls, blob: str) -> "FakeDataProto":
        d = json.loads(blob)
        return cls(d["non_tensor_batch"], d["batch"])

    def scatter(self, n_shards: int) -> list["FakeDataProto"]:
        rows = len(self)
        out = []
        for s in range(n_shards):
            idx = list(range(s, rows, n_shards))
            out.append(FakeDataProto({k: [v[i] for i in idx] for k, v in self.non_tensor_batch.items()}))
        return out

    @staticmethod
    def gather(shards: list["FakeDataProto"], order: list[int]) -> "FakeDataProto":
        """Re-interleave scattered shards back to original order (round-robin scatter)."""
        n = sum(len(s) for s in shards)
        cols = {k: [None] * n for k in shards[0].non_tensor_batch}
        ns = len(shards)
        for s, shard in enumerate(shards):
            for j in range(len(shard)):
                cols_i = s + j * ns
                for k in cols:
                    cols[k][cols_i] = shard.non_tensor_batch[k][j]
        return FakeDataProto(cols)
