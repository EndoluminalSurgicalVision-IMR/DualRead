#!/usr/bin/env bash
# MedGemma uses a separate Gemma3-aware training checkout and run directory.
# It mirrors the shared Qwen data/exposure/optimizer numerics via an isolated verl fork.
# Track-B methods retain their constitutive optimizer, output, and reward mechanisms; those
# deviations are recorded explicitly below and must not be described as equal-reward runs.
#
# Usage: run_grpo_medgemma.sh MODE
#   MODE=smoke   -> 1 step, batch 16, 2 GPUs, no checkpoint  (fast Gemma3 shakeout)
#   MODE=aligned -> MedGemma robustness setting: batch 128, G=8, N steps; world size is
#                   derived from GPU_IDS (the published MedGemma block uses two GPUs).
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP="$REPO/experiment"
cd "$EXP"

MODE="${1:?mode: smoke|aligned}"
BACK="${DUALREAD_BACKEND_PYTHON:?set DUALREAD_BACKEND_PYTHON to the verl/vLLM env python}"
FORK="${VLCAL_FORK_MEDGEMMA:-$EXP/third_party/vlcal_medgemma}"   # gemma3-aware copy of the
# pinned VL-Calibration verl fork; see experiment/backend/README.md for setup.
ADAPTER="$EXP/src/rewards/verl_adapter_reward.py:compute_score"
MODEL="${MEDGEMMA_MODEL_PATH:?set MEDGEMMA_MODEL_PATH to the MedGemma-1.5-4B checkpoint}"
FMT="$EXP/configs/prompts/shared_prompt_verl.jinja"
BASE_CONFIG="$FORK/examples/config.yaml"

# ---- FROZEN MedGemma-internal setting (do NOT change per-method; RLVR & RLCR must share) ----
# max_prompt_length is fixed at 512 for ALL MedGemma runs as a pure COMPUTE optimization.
# Justification (recorded 2026-07-18): the SLAKE-train prompts tokenize to max 358 tokens under
# the MedGemma/Gemma3 processor (min 344 / median 348 / p99 357 / MAX 358; image=256 tokens,
# pan_and_scan off). 512 > 358, so the overlong filter drops the SAME rows as 4096 (none), no
# prompt is truncated, and — because left-pad is attention-masked and real-token position_ids
# come from the mask cumsum — the forward/loss/gradients are BIT-IDENTICAL to 4096. Only wasted
# padding compute is removed (~11x). This value is NUMERICALLY EQUIVALENT to Qwen's 4096; every
# other knob stays exactly as the Qwen frozen setting. Never vary this between MedGemma methods.
MEDGEMMA_MAX_PROMPT_LEN=512
MEDGEMMA_MAX_PROMPT_LEN_EQUIV_TO=4096
MEDGEMMA_MEASURED_MAX_PROMPT=358

case "$MODE" in
  smoke)
    TRAIN="$EXP/medgemma_probe/manifests/smoke_train_32.jsonl"
    VAL="$EXP/medgemma_probe/manifests/smoke_val_16.jsonl"
    ROLLOUT_BS=16; GLOBAL_BS=16; VAL_BS=16
    GPU_IDS="${GPU_IDS:-5,6}"; N_GPUS=2
    MAX_STEPS="${MAX_STEPS:-1}"; SAVE_FREQ=-1
    GMU="${GMU:-0.5}"
    RUNID="${RUN_ID_OVERRIDE:-smoke_rlvr}"
    ;;
  aligned)
    SEED="${SEED:-43}"    # MedGemma multi-seed: uses the same per-seed SLAKE-train manifest as Qwen
    TRAIN="${TRAIN_OVERRIDE:-$EXP/manifests/schedules/v2_train_seed${SEED}.jsonl}"
    VAL="$EXP/manifests/schedules/v2_val.jsonl"
    ROLLOUT_BS=128; GLOBAL_BS=128; VAL_BS=256
    GPU_IDS="${GPU_IDS:-4,5,6,7}"
    N_GPUS=$(echo "$GPU_IDS" | awk -F, '{print NF}')   # derive from GPU_IDS (numerics unchanged)
    MAX_STEPS="${MAX_STEPS:-5}"; SAVE_FREQ="${SAVE_FREQ:--1}"
    GMU="${GMU:-0.6}"
    RUNID="${RUN_ID_OVERRIDE:-aligned_rlvr}"
    ;;
  *) echo "ERROR: MODE must be smoke|aligned" >&2; exit 2 ;;
esac

METHOD="${REWARD_METHOD:-rlvr}"          # plain GRPO
# Track-B constitutive optimizer knobs. calibration-DCPO keeps its segmented
# credit (adv_estimator=confidence), asymmetric clip 0.2/0.28 and native KL 1e-3. Everything
# else (global batch / G / exposure / lr / updates / grader / output contract) is unchanged,
# so this stays comparable to the MedGemma RLVR/RLCR runs on the same 2-GPU protocol.
ALGO_ARGS=(algorithm.adv_estimator=grpo algorithm.disable_kl=true algorithm.use_kl_loss=false algorithm.kl_coef=0)
CLIP_HIGH=0.2
RESP_LEN=256
ADV_ESTIMATOR=grpo
KL_COEF=0
METHOD_CONSTITUTIVE="shared RLVR/RLCR-style optimizer; method-specific reward selected by REWARD_METHOD"
case "$METHOD" in
  dcpo)
    ALGO_ARGS=(algorithm.adv_estimator=confidence algorithm.disable_kl=false
               algorithm.use_kl_loss=true algorithm.kl_coef=1e-3)
    CLIP_HIGH=0.28
    ADV_ESTIMATOR=confidence
    KL_COEF=0.001
    METHOD_CONSTITUTIVE="paper-semantics DCPO segmented credit; hybrid group target; clip 0.2/0.28; policy KL 1e-3"
    ;;
  vl_calibration)
    # VL-Calibration: native dual confidence + token shaping + clean/augmented
    # vision reverse-KL + native policy KL 1e-4. Its verbose native format does not fit the
    # shared 256 budget (0% valid answers there), so it keeps its upstream 512 -- a Track-B
    # constitutive cost, reported separately. Everything else stays shared.
    ALGO_ARGS=(algorithm.adv_estimator=grpo algorithm.disable_kl=false algorithm.use_kl_loss=true
               algorithm.kl_coef=1e-4 algorithm.use_token_shaping=true
               algorithm.token_shaping_weight_min=0.9 algorithm.token_shaping_weight_max=1.1
               algorithm.use_on_perception=true algorithm.compute_vision_kl=true)
    RESP_LEN=512
    # VL's native prompt tokenizes to ~514 (image 256 + ~258 instruction) and would be dropped
    # by the overlong filter at 512, emptying the dataloader. Its budget is raised to 1024 (still
    # far above the actual max, so nothing is truncated -- lossless, like the shared 512 is for
    # the short prompt). Track-B constitutive accommodation for the verbose native format.
    MEDGEMMA_MAX_PROMPT_LEN=1024
    MEDGEMMA_MEASURED_MAX_PROMPT=514
    FMT="$EXP/configs/prompts/vl_calibration_native.jinja"
    KL_COEF=0.0001
    METHOD_CONSTITUTIVE="VL-Calibration dual confidence; batch visual soft label from entropy/reverse-KL; token shaping; augmented-image forward; policy KL 1e-4; native 512-token response"
    ;;
esac
RUNDIR="$EXP/medgemma_probe/runs/$RUNID"
RESUME_CHECKPOINT_PATH="${RESUME_CHECKPOINT_PATH:-}"
if [ -e "$RUNDIR" ] && [ -n "$(find "$RUNDIR" -mindepth 1 -print -quit 2>/dev/null)" ] \
    && [ -z "$RESUME_CHECKPOINT_PATH" ]; then
  echo "ERROR: run dir exists and non-empty: $RUNDIR" >&2; exit 4
fi
mkdir -p "$RUNDIR/ckpt"
LOG="$RUNDIR/train.log"

RESUME_ARGS=()
if [ -n "$RESUME_CHECKPOINT_PATH" ]; then
  RESUME_CHECKPOINT_PATH="$(realpath "$RESUME_CHECKPOINT_PATH")"
  case "$RESUME_CHECKPOINT_PATH" in
    "$(realpath "$RUNDIR")"/ckpt/global_step_*) ;;
    *)
      echo "ERROR: recovery checkpoint must belong to this run: $RESUME_CHECKPOINT_PATH" >&2
      exit 5
      ;;
  esac
  [ -f "$RESUME_CHECKPOINT_PATH/dataloader.pt" ] || {
    echo "ERROR: recovery checkpoint lacks dataloader state: $RESUME_CHECKPOINT_PATH" >&2
    exit 5
  }
  for rank in 0 1; do
    for kind in model optim extra_state; do
      [ -s "$RESUME_CHECKPOINT_PATH/actor/${kind}_world_size_2_rank_${rank}.pt" ] || {
        echo "ERROR: incomplete recovery checkpoint: ${kind} rank ${rank}" >&2
        exit 5
      }
    done
  done
  RESUME_ARGS=("trainer.load_checkpoint_path=$RESUME_CHECKPOINT_PATH")
fi

export PYTHONPATH="$FORK:$EXP:${PYTHONPATH:-}"
export REWARD_METHOD="$METHOD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
       TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1
export RAY_OVERRIDE_RESOURCES='{"CPU": 32}'
RUNID_DIGEST=$("$BACK" -c 'import hashlib,sys;print(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:10])' "$RUNID")
export RAY_TMPDIR="/tmp/mgm_${RUNID_DIGEST}_$$"
mkdir -p "$RAY_TMPDIR"
RESUME_JSON=null
if [ -n "$RESUME_CHECKPOINT_PATH" ]; then
  RESUME_JSON="\"$RESUME_CHECKPOINT_PATH\""
fi

# Per-run provenance: freeze exactly which knobs match Qwen and which is the documented deviation.
cat > "$RUNDIR/setting_provenance.json" <<JSON
{
  "run_id": "$RUNID",
  "method": "$METHOD",
  "mode": "$MODE",
  "model": "medgemma (Gemma3, 4B)",
  "train_manifest": "$TRAIN",
  "shared_protocol_with_qwen": "same per-seed SLAKE schedule, batch 128, G 8, lr 1e-6, temperature/top_p 1.0, AdamW betas [0.9,0.95], warmup 0.05, 117 steps, correct_v2 grader, and greedy evaluation; Track-B constitutive settings are excluded from this equality claim",
  "constitutive_method_settings": {
    "adv_estimator": "$ADV_ESTIMATOR",
    "clip_ratio_low": 0.2,
    "clip_ratio_high": $CLIP_HIGH,
    "policy_kl_coef": $KL_COEF,
    "max_response_length": $RESP_LEN,
    "prompt_template": "$FMT",
    "description": "$METHOD_CONSTITUTIVE"
  },
  "documented_deviation": {
    "knob": "data.max_prompt_length",
    "qwen_value": $MEDGEMMA_MAX_PROMPT_LEN_EQUIV_TO,
    "medgemma_value": $MEDGEMMA_MAX_PROMPT_LEN,
    "reason": "pure compute optimization; NUMERICALLY EQUIVALENT to $MEDGEMMA_MAX_PROMPT_LEN_EQUIV_TO",
    "evidence": "the selected method prompt tokenizes to at most $MEDGEMMA_MEASURED_MAX_PROMPT tokens under the Gemma3 processor; $MEDGEMMA_MAX_PROMPT_LEN is above that maximum, so the overlong filter drops zero rows and no prompt is truncated",
    "fixed": "512 for shared-format MedGemma methods; VL-Calibration uses 1024 solely for its longer native prompt and records that constitutive accommodation"
  },
  "gpus": "$GPU_IDS",
  "n_gpus_per_node": $N_GPUS,
  "resume_checkpoint_path": $RESUME_JSON,
  "note_on_gpu_count": "system knob only; Qwen protocol used 4 GPUs, this probe uses $N_GPUS due to shared-box availability; does not affect global batch/G/exposure/lr/updates"
}
JSON

if [ -n "$RESUME_CHECKPOINT_PATH" ]; then
  echo "[$(date -Is)] MedGemma GRPO probe RESUME mode=$MODE method=$METHOD runid=$RUNID gpus=$GPU_IDS steps=$MAX_STEPS checkpoint=$RESUME_CHECKPOINT_PATH max_prompt_len=$MEDGEMMA_MAX_PROMPT_LEN(=$MEDGEMMA_MAX_PROMPT_LEN_EQUIV_TO)" | tee -a "$LOG"
else
  echo "[$(date -Is)] MedGemma GRPO probe START mode=$MODE method=$METHOD runid=$RUNID gpus=$GPU_IDS steps=$MAX_STEPS max_prompt_len=$MEDGEMMA_MAX_PROMPT_LEN(=$MEDGEMMA_MAX_PROMPT_LEN_EQUIV_TO)" | tee "$LOG"
fi

CUDA_VISIBLE_DEVICES="$GPU_IDS" RAY_TMPDIR="$RAY_TMPDIR" \
  timeout "${TRAIN_TIMEOUT_SECONDS:-30000}" "$BACK" -m verl.trainer.main config="$BASE_CONFIG" \
  data.train_files="$TRAIN@train" data.val_files="$VAL@train" \
  data.prompt_key=prompt data.answer_key=answer data.image_key=images \
  data.max_prompt_length=$MEDGEMMA_MAX_PROMPT_LEN data.max_response_length=$RESP_LEN \
  data.rollout_batch_size=$ROLLOUT_BS data.val_batch_size=$VAL_BS data.format_prompt="$FMT" \
  data.shuffle=false data.seed=${SEED:-43} data.filter_overlong_prompts_workers=1 \
  data.min_pixels=262144 data.max_pixels=1048576 \
  "${ALGO_ARGS[@]}" \
  worker.actor.global_batch_size=$GLOBAL_BS \
  worker.actor.micro_batch_size_per_device_for_update=4 \
  worker.actor.micro_batch_size_per_device_for_experience=8 \
  worker.actor.model.model_path="$MODEL" \
  worker.actor.model.freeze_vision_tower=false \
  worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false \
  worker.actor.padding_free=false worker.ref.padding_free=false worker.actor.dynamic_batching=false \
  worker.actor.optim.lr=1.0e-6 worker.actor.optim.weight_decay=1.0e-2 worker.actor.optim.lr_warmup_ratio=0.05 \
  worker.actor.optim.betas="[0.9,0.95]" \
  worker.actor.clip_ratio_low=0.2 worker.actor.clip_ratio_high=$CLIP_HIGH worker.actor.clip_ratio_dual=null \
  worker.rollout.n=8 worker.rollout.temperature=1.0 worker.rollout.top_p=1.0 \
  worker.rollout.seed=${SEED:-43} \
  worker.rollout.gpu_memory_utilization="$GMU" worker.rollout.tensor_parallel_size=1 \
  worker.reward.reward_type=batch worker.reward.reward_function="$ADAPTER" \
  trainer.n_gpus_per_node="$N_GPUS" trainer.nnodes=1 trainer.total_epochs=3 trainer.max_steps="$MAX_STEPS" \
  trainer.val_before_train=false trainer.val_freq=-1 trainer.save_freq="$SAVE_FREQ" trainer.save_limit=3 \
  trainer.logger='["file"]' \
  "${RESUME_ARGS[@]}" \
  trainer.save_checkpoint_path="$RUNDIR/ckpt" trainer.experiment_name="$RUNID" \
  >> "$LOG" 2>&1
RC=$?
echo "[$(date -Is)] MedGemma GRPO probe END rc=$RC (log: $LOG)" | tee -a "$LOG"
if [[ "$MODE" == "aligned" ]]; then
  FINAL_STEP=0
  [[ -d "$RUNDIR/ckpt/global_step_117" ]] && FINAL_STEP=117
  STATUS=FAILED
  [[ "$RC" -eq 0 && "$FINAL_STEP" -eq 117 ]] && STATUS=SUCCESS
  cat > "$RUNDIR/run_completion.json" <<JSON
{
  "schema": "medgemma_trackb_completion_v1",
  "status": "$STATUS",
  "exit_code": $RC,
  "global_step": $FINAL_STEP,
  "method": "$METHOD",
  "run_id": "$RUNID",
  "required_checkpoint_steps": [39, 78, 117],
  "all_required_checkpoints_present": $([[ -d "$RUNDIR/ckpt/global_step_39" && -d "$RUNDIR/ckpt/global_step_78" && -d "$RUNDIR/ckpt/global_step_117" ]] && echo true || echo false)
}
JSON
fi
exit $RC
