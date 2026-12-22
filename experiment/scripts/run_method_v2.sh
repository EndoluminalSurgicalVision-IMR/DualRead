#!/usr/bin/env bash
# PROTOCOL launcher.  This file owns orchestration and launch provenance only; runtime
# scientific certification remains a separate, fail-closed gate.
#
# Usage: run_method_v2.sh METHOD SEED [SMOKE]
#   METHOD in {rlvr,rlcr,lambda_pair_zero,pair,correctness_offset,
#              remove_same_answer,random_pair,no_nuisance,same_gold,paired_fixed,paired_hinge}
#   SMOKE=1 writes below runs_protocol/smoke and is never eligible for formal selection.
#
# Supported, audited overrides:
#   RUN_ID_OVERRIDE                  safe basename for a unique attempt
#   RESUME_CHECKPOINT_PATH           infrastructure-recovery only: resume an existing
#                                    formal run from one of its own saved global_step_*
#                                    checkpoints, preserving world size and optimizer state
#   SMOKE_MAX_STEPS                  number of steps for SMOKE=1 (default: 1)
#   V2_TRAIN_OVERRIDE                materialized train JSONL
#   PROTOCOL_V2_SCHEDULE_OVERRIDE    protocol schedule JSONL
#   ROBUSTNESS_TWO_GPU=1             run a non-selector two-GPU robustness family on an
#                                    explicitly authorized pair: 0,1; 4,5; or 6,7
#
# A run directory is append-never unless RESUME_CHECKPOINT_PATH explicitly requests a
# fail-closed infrastructure recovery from that run's own checkpoint.  The caller must
# archive interrupted logs/evidence before recovery; this script never removes them.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP="$REPO/experiment"
export REPO EXP   # the embedded python blocks below read these
cd "$EXP"

METHOD="${1:?method}"
SEED="${2:?seed}"
SMOKE="${3:-0}"
RESUME_CHECKPOINT_PATH="${RESUME_CHECKPOINT_PATH:-}"
case "$METHOD" in
  rlvr|rlcr|lambda_pair_zero|pair|correctness_offset|remove_same_answer|random_pair|no_nuisance|same_gold|paired_fixed|paired_hinge) ;;
  vl_calibration|dcpo) ;;   # Track B, faithful-adapted: native dual-confidence + token-shaping + vision-KL, KL 1e-4
  *) echo "ERROR: unknown METHOD=$METHOD; refusing silent fallback" >&2; exit 2 ;;
esac
case "$SMOKE" in
  0|1) ;;
  *) echo "ERROR: SMOKE must be 0 or 1, got $SMOKE" >&2; exit 2 ;;
esac
case "$SEED" in
  ''|*[!0-9-]*) echo "ERROR: SEED must be an integer, got $SEED" >&2; exit 2 ;;
esac

BACK="${DUALREAD_BACKEND_PYTHON:?set DUALREAD_BACKEND_PYTHON to the verl/vLLM env python}"
FORK="${VLCAL_FORK:-$EXP/third_party/vlcal_protocolv2}"   # pinned VL-Calibration verl fork
# Apply the backbone patch described in experiment/backend/README.md before use.
export PYTHONPATH="$FORK:$EXP:${PYTHONPATH:-}"
ADAPTER="$EXP/src/rewards/verl_adapter_reward.py:compute_score"
ADAPTER_FILE="$EXP/src/rewards/verl_adapter_reward.py"
REGISTRY="$EXP/manifests/schedules/schedule_registry.json"
if [ "$METHOD" = "paired_fixed" ]; then
  DEFAULT_V2_TRAIN="$EXP/manifests/paired_fixed/fixed_candidate_train_seed${SEED}.jsonl"
else
  DEFAULT_V2_TRAIN="$EXP/manifests/schedules/v2_train_seed${SEED}.jsonl"
fi
DEFAULT_SCHEDULE="$EXP/manifests/schedules/schedule_seed${SEED}.jsonl"
V2_TRAIN="${V2_TRAIN_OVERRIDE:-$DEFAULT_V2_TRAIN}"
SCHEDULE="${PROTOCOL_V2_SCHEDULE_OVERRIDE:-$DEFAULT_SCHEDULE}"
MODEL="${QWEN_MODEL_PATH:?set QWEN_MODEL_PATH to the Qwen3-VL-2B-Instruct checkpoint}"
FMT="$EXP/configs/prompts/shared_prompt_verl.jinja"
# Track B keeps each method's native output contract. VL-Calibration uses its native dual
# (vision/reasoning) confidence prompt; the shared correct_v2 grader + harmonic aggregation
# still produce z and the reliability metrics.
if [ "$METHOD" = "vl_calibration" ]; then
  FMT="$EXP/configs/prompts/vl_calibration_native.jinja"
fi
# Track-B constitutive optimizer knobs are decided here (before preflight) so the recorded
# launcher pins and the postflight resolved-config assertion check the value this method is
# actually SUPPOSED to use, instead of a hardcoded Track-A 0.2.
CLIP_HIGH=0.2
RESP_LEN=256
case "$METHOD" in
  vl_calibration) RESP_LEN=512 ;;    # native format needs its upstream budget (see prompt notes)
  dcpo)           CLIP_HIGH=0.28 ;;  # DCPO's asymmetric clip is constitutive
esac
export PV2_CLIP_HIGH="$CLIP_HIGH"
VAL_FILES="$EXP/manifests/schedules/v2_val.jsonl"   # carries protocol_phase=validation (PAIR pointwise)
BASE_CONFIG="$FORK/examples/config.yaml"
GMU="${GMU:-0.75}"
GPU_IDS="${GPU_IDS:-4,5,6,7}"
ROBUSTNESS_TWO_GPU="${ROBUSTNESS_TWO_GPU:-0}"
case "$ROBUSTNESS_TWO_GPU" in
  0)
    N_GPUS_PER_NODE=4
    PARALLELISM_FAMILY="protocol_exact_world_size4"
    ;;
  1)
    case "$GPU_IDS" in
      0,1|4,5|6,7) ;;
      *)
        echo "ERROR: ROBUSTNESS_TWO_GPU=1 requires an authorized GPU pair (0,1; 4,5; or 6,7); got $GPU_IDS" >&2
        exit 2
        ;;
    esac
    N_GPUS_PER_NODE=2
    PARALLELISM_FAMILY="protocol_two_gpu_robustness_nonselector"
    ;;
  *)
    echo "ERROR: ROBUSTNESS_TWO_GPU must be 0 or 1, got $ROBUSTNESS_TWO_GPU" >&2
    exit 2
    ;;
esac

if [ "$SMOKE" = "1" ]; then
  if [ "$ROBUSTNESS_TWO_GPU" = "1" ]; then
    ROOT="runs_robustness_2gpu/smoke"
  else
    ROOT="runs_protocol/smoke"
  fi
  MAX_STEPS="${SMOKE_MAX_STEPS:-1}"
  DEFAULT_RUNID="smoke__${METHOD}__seed${SEED}"
else
  if [ "$ROBUSTNESS_TWO_GPU" = "1" ]; then
    ROOT="runs_robustness_2gpu"
  else
    ROOT="runs_protocol"
  fi
  MAX_STEPS=117
  if [ "$ROBUSTNESS_TWO_GPU" = "1" ]; then
    DEFAULT_RUNID="stage2__${METHOD}__seed${SEED}"
  else
    DEFAULT_RUNID="v2__${METHOD}__seed${SEED}"
  fi
fi
case "$MAX_STEPS" in
  ''|*[!0-9]*) echo "ERROR: max steps must be a positive integer, got $MAX_STEPS" >&2; exit 2 ;;
esac
if [ "$MAX_STEPS" -lt 1 ]; then
  echo "ERROR: max steps must be >=1, got $MAX_STEPS" >&2
  exit 2
fi

RUNID="${RUN_ID_OVERRIDE:-$DEFAULT_RUNID}"
if [[ ! "$RUNID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "ERROR: RUN_ID_OVERRIDE must be a safe basename, got $RUNID" >&2
  exit 2
fi
RUNDIR="$EXP/$ROOT/$RUNID"
if [ -e "$RUNDIR" ]; then
  if [ ! -d "$RUNDIR" ]; then
    echo "ERROR: run path exists and is not a directory: $RUNDIR" >&2
    exit 4
  fi
  if [ -z "$RESUME_CHECKPOINT_PATH" ] && \
     [ -n "$(find "$RUNDIR" -mindepth 1 -print -quit 2>/dev/null)" ]; then
    echo "ERROR: run directory already exists and is non-empty; refusing overwrite: $RUNDIR" >&2
    exit 4
  fi
fi
mkdir -p "$RUNDIR/ckpt" "$RUNDIR/evidence"
EVIDENCE_DIR="$RUNDIR/evidence"
COMPLIANCE="$RUNDIR/protocol_compliance.json"

if [ -n "$RESUME_CHECKPOINT_PATH" ]; then
  if [ "$SMOKE" != "0" ]; then
    echo "ERROR: checkpoint recovery is restricted to formal runs" >&2
    exit 4
  fi
  RESUME_CHECKPOINT_PATH=$(realpath -e "$RESUME_CHECKPOINT_PATH") || exit 4
  case "$RESUME_CHECKPOINT_PATH" in
    "$RUNDIR"/ckpt/global_step_*) ;;
    *)
      echo "ERROR: recovery checkpoint must belong to this run: $RESUME_CHECKPOINT_PATH" >&2
      exit 4
      ;;
  esac
  if [ ! -f "$RESUME_CHECKPOINT_PATH/dataloader.pt" ]; then
    echo "ERROR: recovery checkpoint lacks dataloader state: $RESUME_CHECKPOINT_PATH" >&2
    exit 4
  fi
  for rank in $(seq 0 $((N_GPUS_PER_NODE - 1))); do
    for kind in model optim extra_state; do
      shard="$RESUME_CHECKPOINT_PATH/actor/${kind}_world_size_${N_GPUS_PER_NODE}_rank_${rank}.pt"
      if [ ! -s "$shard" ]; then
        echo "ERROR: incomplete recovery checkpoint shard: $shard" >&2
        exit 4
      fi
    done
  done
  echo "[$(date -Is)] audited infrastructure recovery from $RESUME_CHECKPOINT_PATH"
fi

for required in "$BACK" "$REGISTRY" "$V2_TRAIN" "$SCHEDULE" "$FMT" "$VAL_FILES" \
                "$BASE_CONFIG" "$ADAPTER_FILE"; do
  if [ ! -e "$required" ]; then
    echo "ERROR: required launch input does not exist: $required" >&2
    exit 5
  fi
done
if [ ! -d "$MODEL" ]; then
  echo "ERROR: base checkpoint does not exist: $MODEL" >&2
  exit 5
fi

# Reward identity is explicit.  lambda_pair_zero can never be converted into an active PAIR
# run by a leaked environment variable.
case "$METHOD" in
  rlvr|rlcr|vl_calibration|dcpo)
    EFFECTIVE_LAMBDA_PAIR=0.0
    ;;
  lambda_pair_zero)
    if [ -n "${PAIRED_LAMBDA_PAIR:-}" ] && ! "$BACK" -c \
      'import sys; raise SystemExit(0 if float(sys.argv[1]) == 0.0 else 1)' \
      "$PAIRED_LAMBDA_PAIR"; then
      echo "ERROR: lambda_pair_zero forbids non-zero PAIRED_LAMBDA_PAIR=$PAIRED_LAMBDA_PAIR" >&2
      exit 2
    fi
    EFFECTIVE_LAMBDA_PAIR=0.0
    ;;
  *)
    if [ "$METHOD" = "paired_fixed" ]; then
      EFFECTIVE_LAMBDA_PAIR="${PAIRED_LAMBDA_PAIR:-1.0}"
    else
      EFFECTIVE_LAMBDA_PAIR="${PAIRED_LAMBDA_PAIR:-0.5}"
    fi
    if ! "$BACK" -c \
      'import math,sys; x=float(sys.argv[1]); raise SystemExit(0 if math.isfinite(x) and x >= 0 else 1)' \
      "$EFFECTIVE_LAMBDA_PAIR"; then
      echo "ERROR: PAIRED_LAMBDA_PAIR must be finite and non-negative" >&2
      exit 2
    fi
    ;;
esac

# Derive every process-level seed from the experiment seed before Python/Ray workers start.
if ! read -r PV2_PYTHONHASH_SEED PV2_PYTHON_SEED PV2_NUMPY_SEED PV2_TORCH_CPU_SEED \
               PV2_TORCH_CUDA_SEED PV2_VLLM_SEED < <(
  "$BACK" - "$SEED" <<'PY'
import sys
from src.protocol.seed_derivation import global_rng_seeds
s = global_rng_seeds(int(sys.argv[1]))
print(s["pythonhashseed"], s["python"], s["numpy"], s["torch_cpu"],
      s["torch_cuda"], s["vllm_engine"])
PY
); then
  echo "ERROR: could not derive protocol-v2 seeds" >&2
  exit 5
fi
export PYTHONHASHSEED="$PV2_PYTHONHASH_SEED"
export PROTOCOL_V2_PYTHON_SEED="$PV2_PYTHON_SEED"
export PROTOCOL_V2_NUMPY_SEED="$PV2_NUMPY_SEED"
export PROTOCOL_V2_TORCH_CPU_SEED="$PV2_TORCH_CPU_SEED"
export PROTOCOL_V2_TORCH_CUDA_SEED="$PV2_TORCH_CUDA_SEED"
export PROTOCOL_V2_VLLM_SEED="$PV2_VLLM_SEED"

export PROTOCOL_VERSION=protocol_v2
export PROTOCOL_V2_RUN_ID="$RUNID"
export PROTOCOL_V2_SMOKE="$SMOKE"
if [ "$SMOKE" = "1" ]; then
  export PROTOCOL_V2_SKIP_CHECKPOINT=1
else
  # Formal runs always retain their frozen 39/78/117 checkpoints, even if a caller leaked a
  # smoke environment into this shell.
  export PROTOCOL_V2_SKIP_CHECKPOINT=0
fi
export PROTOCOL_V2_EXPERIMENT_SEED="$SEED"
export PROTOCOL_V2_SCHEDULE="$SCHEDULE"
export PROTOCOL_V2_REGISTRY="$REGISTRY"
export REWARD_METHOD="$METHOD"
export PAIRED_LAMBDA_PAIR="$EFFECTIVE_LAMBDA_PAIR"
export PAIRED_FIXED_MARGIN="${PAIRED_FIXED_MARGIN:-0.5}"
export PAIRED_HINGE_DELTA="${PAIRED_HINGE_DELTA:-0.25}"
export PAIRED_REQUIRE_META=1
export EVIDENCE_DIR
export PROTOCOL_V2_EVIDENCE_DIR="$EVIDENCE_DIR"
export PROTOCOL_V2_RAY_NUM_CPUS=32
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
       TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1
export RAY_OVERRIDE_RESOURCES='{"CPU": 32}'

# A short, unique Ray root prevents reuse while leaving enough room for Ray's long Unix-socket
# suffix (Linux AF_UNIX paths are limited to 107 bytes).  The full run identity remains in the
# compliance record; the temp path uses only its digest plus this launcher PID.
RUNID_DIGEST=$("$BACK" -c \
  'import hashlib,sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:12])' "$RUNID")
RAY_TMPDIR="${RAY_TMPDIR_OVERRIDE:-/tmp/rv2_${RUNID_DIGEST}_$$}"
if [ "${#RAY_TMPDIR}" -gt 40 ]; then
  echo "ERROR: RAY_TMPDIR is too long for Ray AF_UNIX sockets (${#RAY_TMPDIR} > 40): $RAY_TMPDIR" >&2
  exit 4
fi
if [ -e "$RAY_TMPDIR" ] && [ -n "$(find "$RAY_TMPDIR" -mindepth 1 -print -quit 2>/dev/null)" ]; then
  echo "ERROR: RAY_TMPDIR is not unique/empty: $RAY_TMPDIR" >&2
  exit 4
fi
mkdir -p "$RAY_TMPDIR"
export RAY_TMPDIR

echo "[$(date -Is)] run_method_v2 START $RUNID (method=$METHOD seed=$SEED smoke=$SMOKE)"

# Preflight records the real launch inputs and their real hashes.  Formal schedules must match
# the frozen registry; smoke overrides remain clearly labelled and are never selector-eligible.
"$BACK" - "$METHOD" "$SEED" "$REGISTRY" "$RUNDIR" "$V2_TRAIN" "$SCHEDULE" \
  "$FMT" "$VAL_FILES" "$BASE_CONFIG" "$ADAPTER_FILE" "$MODEL" "$EVIDENCE_DIR" \
  "$EFFECTIVE_LAMBDA_PAIR" "$MAX_STEPS" "$SMOKE" "$RUNID" "$RAY_TMPDIR" "$GPU_IDS" \
  "$N_GPUS_PER_NODE" "$PARALLELISM_FAMILY" "$ROBUSTNESS_TWO_GPU" \
  "$RESUME_CHECKPOINT_PATH" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["EXP"])
from src.protocol.seed_derivation import (
    SEED_DERIVATION_VERSION,
    assert_vllm_supports_per_request_seed,
    global_rng_seeds,
)

(method, seed_s, registry_s, rundir_s, train_s, schedule_s, prompt_s, val_s,
 base_config_s, adapter_s, model_s, evidence_s, lambda_s, max_steps_s, smoke_s,
 run_id, ray_tmpdir, gpu_ids, n_gpus_s, parallelism_family, robustness_two_gpu_s,
 resume_checkpoint_s) = sys.argv[1:]
seed, max_steps, smoke = int(seed_s), int(max_steps_s), int(smoke_s)
n_gpus = int(n_gpus_s)
robustness_two_gpu = bool(int(robustness_two_gpu_s))
rundir = Path(rundir_s)

def file_identity(path_s):
    path = Path(path_s).resolve()
    if not path.is_file():
        raise RuntimeError(f"expected regular input file: {path}")
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    st = path.stat()
    return {"path": str(path), "sha256": h.hexdigest(), "size_bytes": st.st_size}

assert_vllm_supports_per_request_seed()
registry = json.loads(Path(registry_s).read_text())
if not registry.get("frozen") or str(seed) not in registry.get("seeds", {}):
    raise RuntimeError(f"seed {seed} absent from frozen schedule registry")

inputs = {
    "schedule_registry": file_identity(registry_s),
    "train_manifest": file_identity(train_s),
    "protocol_schedule": file_identity(schedule_s),
    "prompt_template": file_identity(prompt_s),
    "validation_manifest": file_identity(val_s),
    "verl_base_config": file_identity(base_config_s),
    "reward_adapter": file_identity(adapter_s),
}
model = Path(model_s).resolve()
model_config = model / "config.json"
inputs["base_checkpoint"] = {
    "path": str(model),
    "config_identity": file_identity(model_config) if model_config.is_file() else None,
}

schedule_is_override = Path(schedule_s).resolve() != Path(
    os.environ["EXP"] + f"/manifests/schedules/schedule_seed{seed}.jsonl"
).resolve()
# The registry stores the CANONICAL record hash (sha256_records over RECORD_FIELDS), not the
# raw file-bytes hash. Compare like-for-like using the same function that produced the registry
# value; the raw file_identity above is kept only as byte-level provenance.
from src.protocol.schedule_loader import sha256_records, read_schedule
canonical_schedule_hash = sha256_records(read_schedule(schedule_s))
inputs["protocol_schedule"]["canonical_records_sha256"] = canonical_schedule_hash
if smoke == 0:
    expected_schedule_hash = registry["seeds"][str(seed)]["sha256"]
    if schedule_is_override:
        raise RuntimeError("formal run forbids PROTOCOL_V2_SCHEDULE_OVERRIDE")
    if canonical_schedule_hash != expected_schedule_hash:
        raise RuntimeError(
            f"formal schedule hash mismatch: expected={expected_schedule_hash} got={canonical_schedule_hash}")

seeds = global_rng_seeds(seed)
comp = {
    "schema": "protocol_compliance_v2",
    "protocol_version": "protocol_v2",
    "status": "PENDING_RUNTIME",
    "certification_scope": "launcher_inputs_and_selected_resolved_config_pins",
    "method": method,
    "effective_lambda_pair": float(lambda_s),
    "experiment_seed": seed,
    "seed_derivation_version": SEED_DERIVATION_VERSION,
    "global_rng_seeds": seeds,
    "run_id": run_id,
    "run_dir": str(rundir.resolve()),
    "smoke": bool(smoke),
    "selector_eligible": False if (
        smoke or robustness_two_gpu or method in ("paired_fixed", "paired_hinge")
    ) else "PENDING_EXTENDED_CERTIFICATION",
    "scientific_role": (
        "parallelism_robustness_only_not_exact_replication"
        if robustness_two_gpu else "protocol_exact_parallelism"
    ),
    "parallelism_family": parallelism_family,
    "n_gpus_per_node": n_gpus,
    "max_steps": max_steps,
    "gpu_ids": gpu_ids,
    "ray_tmpdir": ray_tmpdir,
    "infrastructure_recovery": {
        "resumed": bool(resume_checkpoint_s),
        "checkpoint_path": str(Path(resume_checkpoint_s).resolve()) if resume_checkpoint_s else None,
        "scientific_configuration_changed": False,
    },
    "evidence_dir": str(Path(evidence_s).resolve()),
    "inputs": inputs,
    "runtime_evidence_contract": {
        "PROTOCOL_V2_EVIDENCE_DIR": str(Path(evidence_s).resolve()),
        "PROTOCOL_V2_SCHEDULE_SHA256": inputs["protocol_schedule"]["sha256"],
    },
    "checkpoint_policy": {
        "mode": "smoke_skip_all" if smoke else "formal_save_39_78_117",
        "PROTOCOL_V2_SKIP_CHECKPOINT": 1 if smoke else 0,
        "checkpoint_saved_expected": not bool(smoke),
        "loadability_claimed": not bool(smoke),
    },
    "schedule_override": schedule_is_override,
    "launcher_pins": {
        "worker.actor.clip_ratio_low": 0.2,
        "worker.actor.clip_ratio_high": float(os.environ.get("PV2_CLIP_HIGH", "0.2")),
        "worker.actor.clip_ratio_dual": None,
        "worker.actor.optim.betas": [0.9, 0.95],
        "worker.rollout.seed": seeds["vllm_engine"],
        "trainer.total_epochs": 3,
        "trainer.max_steps": max_steps,
        "trainer.n_gpus_per_node": n_gpus,
        "data.shuffle": False,
        "data.filter_overlong_prompts_workers": 1,
        "paired_fixed_margin": 0.5 if method == "paired_fixed" else None,
        "paired_fixed_credit": "confidence_span_only_on_candidate_rows" if method == "paired_fixed" else None,
        "paired_hinge_delta": 0.25 if method == "paired_hinge" else None,
        "paired_hinge_credit": "separate_answer_and_confidence_group_advantages" if method == "paired_hinge" else None,
        "paired_hinge_lambda_schedule": "0@1:39;linear_to_0.5@40:78;0.5@79:117" if method == "paired_hinge" else None,
    },
    "preflight": "PASS_INPUT_IDENTITY",
}
(rundir / "protocol_compliance.json").write_text(
    json.dumps(comp, indent=2, sort_keys=True) + "\n")
print("preflight PASS_INPUT_IDENTITY; pending runtime compliance written")
PY
if [ $? -ne 0 ]; then
  echo "[$(date -Is)] PREFLIGHT FAILED -> not launching $RUNID"
  exit 6
fi

PROTOCOL_V2_SCHEDULE_SHA256=$("$BACK" - "$COMPLIANCE" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))["inputs"]["protocol_schedule"]["sha256"])
PY
)
if [[ ! "$PROTOCOL_V2_SCHEDULE_SHA256" =~ ^[0-9a-f]{64}$ ]]; then
  echo "ERROR: invalid computed PROTOCOL_V2_SCHEDULE_SHA256" >&2
  exit 6
fi
export PROTOCOL_V2_SCHEDULE_SHA256

LOG="$RUNDIR/train.log"
"$BACK" - "$COMPLIANCE" "$RESUME_CHECKPOINT_PATH" > "$LOG" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
print("[pv2-launch] " + json.dumps({
    "run_id": c["run_id"], "method": c["method"],
    "effective_lambda_pair": c["effective_lambda_pair"],
    "train_manifest": c["inputs"]["train_manifest"],
    "protocol_schedule": c["inputs"]["protocol_schedule"],
    "protocol_schedule_runtime_sha256": c["runtime_evidence_contract"]["PROTOCOL_V2_SCHEDULE_SHA256"],
    "checkpoint_policy": c["checkpoint_policy"],
    "evidence_dir": c["evidence_dir"], "ray_tmpdir": c["ray_tmpdir"],
    "resume_checkpoint_path": sys.argv[2] or None,
}, sort_keys=True))
PY

# Last read-only safety check immediately before Ray.  It never kills broad process classes;
# a red snapshot simply prevents this attempt from starting GPU workers.
"$BACK" scripts/process_safety_gate.py \
  --label "run_method_v2:$RUNID" \
  --zombie-scope "${PROTOCOL_V2_PROCESS_ZOMBIE_SCOPE:-user}" \
  --output "$EVIDENCE_DIR/process_safety_prelaunch.json" >> "$LOG" 2>&1
if [ $? -ne 0 ]; then
  echo "[$(date -Is)] PROCESS SAFETY GATE FAILED -> not launching $RUNID"
  exit 9
fi

T0=$(date +%s)
RESUME_TRAINER_ARGS=()
if [ -n "$RESUME_CHECKPOINT_PATH" ]; then
  RESUME_TRAINER_ARGS+=("trainer.load_checkpoint_path=$RESUME_CHECKPOINT_PATH")
fi
# --- Optimizer/algorithm identity ------------------------------------------------------------
# Track A (rlvr/rlcr/paired-edge family) keeps the frozen GRPO defaults: no KL, symmetric clip 0.2/0.2.
# Track B keeps each method's CONSTITUTIVE mechanism: VL-Calibration adds native
# policy KL 1e-4 + token-shaping (0.9-1.1) + on-perception token filtering + clean/augmented
# vision reverse-KL. The augmented forward is a constitutive cost, metered separately.
# Everything else (model/data/exposure/rollout/lr/clip-low/betas/seed) stays shared and frozen.
ALGO_ARGS=(algorithm.adv_estimator=grpo algorithm.disable_kl=true algorithm.use_kl_loss=false algorithm.kl_coef=0)
# Shared completion budget is 256 (frozen; fits the short Track-A format). VL-Calibration's
# constitutive native output (think+vision+reasoning+\boxed+analysis+dual-confidence) does not
# fit in 256 and yields 0% valid answers there, so it gets its upstream default 512 purely as a
# functionality floor (NOT tuning). Reported as a Track-B constitutive cost (extra tokens/FLOPs,
#), like its augmented vision forward. Everything else (exposure/passes/batch/G/lr/
# updates/grader) stays shared. Postflight does not assert response length.
case "$METHOD" in
  vl_calibration)
    ALGO_ARGS=(algorithm.adv_estimator=grpo algorithm.disable_kl=false algorithm.use_kl_loss=true algorithm.kl_coef=1e-4
               algorithm.use_token_shaping=true algorithm.token_shaping_weight_min=0.9 algorithm.token_shaping_weight_max=1.1
               algorithm.use_on_perception=true algorithm.compute_vision_kl=true)
    ;;
  dcpo)
    # calibration-DCPO (icip-cas/DCPO), faithful-adapted. Constitutive mechanism:
    # segmented accuracy/confidence credit via adv_estimator=confidence, the gamma=0.5 hybrid
    # group target, ASYMMETRIC clip 0.2/0.28 and native policy KL 1e-3. Shared output contract,
    # so completion budget stays at the frozen 256.
    ALGO_ARGS=(algorithm.adv_estimator=confidence algorithm.disable_kl=false
               algorithm.use_kl_loss=true algorithm.kl_coef=1e-3)
    ;;
esac

CUDA_VISIBLE_DEVICES="$GPU_IDS" RAY_TMPDIR="$RAY_TMPDIR" \
  timeout "${TRAIN_TIMEOUT_SECONDS:-30000}" "$BACK" -m verl.trainer.main config="$BASE_CONFIG" \
  data.train_files="$V2_TRAIN@train" data.val_files="$VAL_FILES@train" \
  data.prompt_key=prompt data.answer_key=answer data.image_key=images \
  data.max_prompt_length=4096 data.max_response_length=$RESP_LEN \
  data.rollout_batch_size=128 data.val_batch_size=256 data.format_prompt="$FMT" \
  data.shuffle=false data.seed="$SEED" data.filter_overlong_prompts_workers=1 \
  data.min_pixels=262144 data.max_pixels=1048576 \
  "${ALGO_ARGS[@]}" \
  worker.actor.global_batch_size=128 \
  worker.actor.micro_batch_size_per_device_for_update=4 \
  worker.actor.micro_batch_size_per_device_for_experience=8 \
  worker.actor.model.model_path="$MODEL" \
  worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false \
  worker.actor.padding_free=false worker.ref.padding_free=false worker.actor.dynamic_batching=false \
  worker.actor.optim.lr=1.0e-6 worker.actor.optim.weight_decay=1.0e-2 worker.actor.optim.lr_warmup_ratio=0.05 \
  worker.actor.optim.betas="[0.9,0.95]" \
  worker.actor.clip_ratio_low=0.2 worker.actor.clip_ratio_high=$CLIP_HIGH worker.actor.clip_ratio_dual=null \
  worker.rollout.n=8 worker.rollout.temperature=1.0 worker.rollout.top_p=1.0 \
  worker.rollout.seed="$PV2_VLLM_SEED" \
  worker.rollout.gpu_memory_utilization="$GMU" worker.rollout.tensor_parallel_size=1 \
  worker.reward.reward_type=batch worker.reward.reward_function="$ADAPTER" \
  trainer.n_gpus_per_node="$N_GPUS_PER_NODE" trainer.nnodes=1 trainer.total_epochs=3 trainer.max_steps="$MAX_STEPS" \
  trainer.val_before_train=false trainer.save_freq=$([ "$SMOKE" = "1" ] && echo 1 || echo 39) \
  trainer.val_freq=-1 trainer.save_limit=5 trainer.logger='["file"]' \
  trainer.save_checkpoint_path="$RUNDIR/ckpt" trainer.experiment_name="$RUNID" \
  "${RESUME_TRAINER_ARGS[@]}" \
  >> "$LOG" 2>&1
TRAIN_RC=$?
T1=$(date +%s)

CHECKPOINT_FINAL=$(find "$RUNDIR/ckpt" -mindepth 1 -maxdepth 1 -type d -name 'global_step_*' \
  -printf '%f\n' 2>/dev/null | sed -n 's/^global_step_//p' | sort -n | tail -1)
CHECKPOINT_FINAL=${CHECKPOINT_FINAL:-0}

# Honest postflight: final-step completion comes from the training log plus a complete E3
# evidence artifact.  Smoke checkpoint absence is an explicit storage policy, not a missing-run
# heuristic.  This is not the extended exposure/runtime/padding certificate.
"$BACK" - "$RUNDIR" "$TRAIN_RC" "$CHECKPOINT_FINAL" "$MAX_STEPS" "$SMOKE" "$PV2_VLLM_SEED" \
  "$T0" "$T1" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

rundir = Path(sys.argv[1])
train_rc, checkpoint_final, expected_steps = map(int, sys.argv[2:5])
smoke, expected_vllm_seed = int(sys.argv[5]), int(sys.argv[6])
t0, t1 = int(sys.argv[7]), int(sys.argv[8])
comp_path = rundir / "protocol_compliance.json"
comp = json.loads(comp_path.read_text())
cfg_path = rundir / "ckpt" / "experiment_config.json"
log_path = rundir / "ckpt" / "experiment_log.jsonl"
errors = []
checks = []

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def at(obj, dotted):
    for key in dotted.split("."):
        obj = obj[key]
    return obj

expected = {
    "worker.actor.clip_ratio_low": 0.2,
    "worker.actor.clip_ratio_high": float(os.environ.get("PV2_CLIP_HIGH", "0.2")),
    "worker.actor.clip_ratio_dual": None,
    "worker.actor.optim.betas": [0.9, 0.95],
    "worker.rollout.seed": expected_vllm_seed,
    "trainer.total_epochs": 3,
    "trainer.max_steps": expected_steps,
    "trainer.n_gpus_per_node": comp["n_gpus_per_node"],
    "data.shuffle": False,
    "data.filter_overlong_prompts_workers": 1,
}
if not cfg_path.is_file():
    errors.append(f"missing actual resolved config: {cfg_path}")
else:
    cfg = json.loads(cfg_path.read_text())
    for key, want in expected.items():
        try:
            got = at(cfg, key)
        except (KeyError, TypeError):
            got = "<MISSING>"
        ok = got == want
        checks.append({"key": key, "expected": want, "got": got, "ok": ok})
        if not ok:
            errors.append(f"resolved config mismatch: {key}: expected={want!r} got={got!r}")

# A training step has both reward and actor summaries; a validation row has a `val` object.
# Parse every line fail-closed so a truncated log cannot masquerade as completion.
train_steps, validation_steps = [], []
if not log_path.is_file():
    errors.append(f"missing experiment log: {log_path}")
else:
    for line_no, line in enumerate(log_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"invalid experiment log JSON at line {line_no}: {exc}")
            continue
        step = row.get("step")
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            errors.append(f"invalid experiment log step at line {line_no}: {step!r}")
            continue
        if isinstance(row.get("reward"), dict) and isinstance(row.get("actor"), dict):
            train_steps.append(step)
        if isinstance(row.get("val"), dict):
            validation_steps.append(step)

final = max(train_steps) if train_steps else 0
if final != expected_steps:
    errors.append(f"logged final training step={final}, expected={expected_steps}")
if expected_steps not in validation_steps:
    errors.append(
        f"final validation row missing at step {expected_steps}; validation_steps={validation_steps}")

# The artifact is only published complete after completion/reward/advantage/actor sections and
# their hashes agree.  It is therefore the checkpoint-free proof that the requested update ran.
evidence_path = rundir / "evidence" / f"e3_evidence_step_{final:06d}.json"
evidence_complete = False
evidence_sha256 = None
evidence_section_hashes = None
if final > 0:
    try:
        sys.path.insert(0, os.environ["EXP"])
        from src.protocol.e3_evidence import load_evidence
        evidence = load_evidence(evidence_path, require_complete=True)
        if evidence.get("step") != final:
            raise RuntimeError(
                f"evidence step={evidence.get('step')!r} differs from logged final={final}")
        identity = evidence.get("run_identity", {})
        if str(identity.get("experiment_seed")) != str(comp["experiment_seed"]):
            raise RuntimeError("evidence experiment_seed differs from compliance")
        expected_schedule_hash = comp["inputs"]["protocol_schedule"]["sha256"]
        if identity.get("schedule_sha256") != expected_schedule_hash:
            raise RuntimeError("evidence schedule_sha256 differs from compliance")
        evidence_complete = True
        evidence_sha256 = sha256_file(evidence_path)
        evidence_section_hashes = evidence.get("section_hashes")
    except Exception as exc:  # fail-closed boundary: schema/hash/identity errors are fatal
        errors.append(f"final-step evidence is absent or incomplete: {exc}")
else:
    errors.append("cannot locate final-step evidence because no completed training step was logged")

checkpoint_steps = sorted(
    int(path.name.removeprefix("global_step_"))
    for path in (rundir / "ckpt").glob("global_step_*")
    if path.is_dir() and path.name.removeprefix("global_step_").isdigit()
)
checkpoint_saved = bool(checkpoint_steps)
if smoke:
    if checkpoint_saved or checkpoint_final != 0:
        errors.append(
            f"smoke checkpoint policy violated; checkpoint_steps={checkpoint_steps}")
else:
    required_formal_steps = {39, 78, 117}
    missing_formal = sorted(required_formal_steps - set(checkpoint_steps))
    if missing_formal:
        errors.append(f"formal checkpoint set incomplete; missing={missing_formal}")

runtime_ok = train_rc == 0 and final == expected_steps and evidence_complete
if not runtime_ok:
    errors.append(
        f"training did not complete requested evidence-bearing steps: "
        f"exit={train_rc} final={final} expected={expected_steps} evidence_complete={evidence_complete}")
comp["actual_resolved_config_path"] = str(cfg_path.resolve()) if cfg_path.exists() else str(cfg_path)
comp["resolved_config_checks"] = checks
comp["runtime_exit_code"] = train_rc
comp["final_step"] = final
comp["final_step_source"] = "experiment_log_plus_complete_e3_evidence"
comp["experiment_log_sha256"] = sha256_file(log_path) if log_path.is_file() else None
comp["final_evidence_path"] = str(evidence_path.resolve())
comp["final_evidence_sha256"] = evidence_sha256
comp["final_evidence_section_hashes"] = evidence_section_hashes
comp["final_evidence_complete"] = evidence_complete
comp["final_validation_logged"] = expected_steps in validation_steps
comp["checkpoint_saved"] = checkpoint_saved
comp["checkpoint_steps"] = checkpoint_steps
comp["checkpoint_policy"]["observed"] = (
    "no_checkpoint_saved_as_expected" if smoke and not checkpoint_saved
    else "formal_checkpoints_saved" if not smoke and not ({39, 78, 117} - set(checkpoint_steps))
    else "POLICY_VIOLATION"
)
comp["walltime_seconds"] = t1 - t0
comp["status"] = "PASS_LAUNCHER_SCOPE" if not errors else "FAIL"
comp["postflight_errors"] = errors
comp_path.write_text(json.dumps(comp, indent=2, sort_keys=True) + "\n")
comp_hash = hashlib.sha256(comp_path.read_bytes()).hexdigest()

if errors:
    status = "FAILED"
elif smoke:
    status = "SMOKE_OK_NO_CHECKPOINT"
else:
    status = "TRAINING_COMPLETE_PENDING_EXTENDED_CERT"
cert = {
    "schema": "run_completion_v2",
    "protocol_version": "protocol_v2",
    "status": status,
    "training_exit_code": train_rc,
    "final_step": final,
    "expected_step": expected_steps,
    "final_step_source": "experiment_log_plus_complete_e3_evidence",
    "final_evidence_complete": evidence_complete,
    "final_evidence_sha256": evidence_sha256,
    "checkpoint_saved": checkpoint_saved,
    "checkpoint_steps": checkpoint_steps,
    "checkpoint_policy": comp["checkpoint_policy"],
    "checkpoint_loadable": False if smoke else checkpoint_saved,
    "compliance_sha256": comp_hash,
    "certification_scope": "launcher_inputs_and_selected_resolved_config_pins",
    "extended_runtime_certificate": "NOT_RUN",
    "errors": errors,
}
(rundir / "run_completion.json").write_text(json.dumps(cert, indent=2, sort_keys=True) + "\n")
print(f"postflight: {status} (exit={train_rc} step={final}/{expected_steps})")
raise SystemExit(0 if not errors else 7)
PY
CERT_RC=$?

FINAL_RC=$TRAIN_RC
if [ "$FINAL_RC" -eq 0 ] && [ "$CERT_RC" -ne 0 ]; then
  FINAL_RC=$CERT_RC
fi
echo "[$(date -Is)] run_method_v2 END $RUNID exit=$FINAL_RC walltime_s=$((T1-T0))"
exit "$FINAL_RC"
