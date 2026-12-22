#!/usr/bin/env bash
# MedGemma port of the Qwen seed17_stage2_dualread_posttrain_pipeline.sh.
#
# Usage:
#   run_dualread_medgemma.sh smoke  # base MedGemma, 4 rows/split, adapter + fit smoke
#   run_dualread_medgemma.sh full   # RLVR actor (train or override), full four-split run
set -euo pipefail

mode="${1:?mode: smoke|full}"
case "$mode" in smoke|full) ;; *) echo "mode must be smoke or full" >&2; exit 2;; esac

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exp="$root/experiment"
base_model="$root/model/medgemma"
backend_python="${DUALREAD_BACKEND_PYTHON:?set DUALREAD_BACKEND_PYTHON to the verl/vLLM env python}"
merger="$exp/third_party/vlcal_medgemma/scripts/model_merger.py"
analysis_python="${ANALYSIS_PYTHON:-${DUALREAD_ANALYSIS_PYTHON:-python3}}"
run_id="${RUN_ID_OVERRIDE:-medgemma_dualread_${mode}_seed43}"
if [[ ! "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "RUN_ID_OVERRIDE must be a safe basename" >&2
  exit 2
fi
run_dir="$exp/medgemma_probe/dualread_runs/$run_id"
if [[ -e "$run_dir" ]] && [[ -n "$(find "$run_dir" -mindepth 1 -print -quit 2>/dev/null)" ]]; then
  echo "run directory exists and is non-empty: $run_dir" >&2
  exit 4
fi
mkdir -p "$run_dir/logs"

actor_model="${ACTOR_OVERRIDE:-}"
if [[ "$mode" == "full" && -z "$actor_model" ]]; then
  grpo_run_id="${GRPO_RUN_ID_OVERRIDE:-${run_id}__rlvr_actor}"
  echo "[$(date -Is)] training MedGemma RLVR actor: $grpo_run_id" | tee -a "$run_dir/logs/pipeline.log"
  REWARD_METHOD=rlvr RUN_ID_OVERRIDE="$grpo_run_id" MAX_STEPS=117 SAVE_FREQ=39 \
    GPU_IDS="${GRPO_GPU_IDS:-4,5,6,7}" \
    bash "$exp/medgemma_probe/run_grpo_medgemma.sh" aligned \
    >"$run_dir/logs/grpo.log" 2>&1
  actor_model="$exp/medgemma_probe/runs/$grpo_run_id/ckpt/global_step_117/actor/huggingface"
elif [[ -z "$actor_model" ]]; then
  # Smoke validates the architecture adapter without spending a full GRPO run.
  actor_model="$base_model"
fi

# verl checkpoints initially contain FSDP shards plus tokenizer/config files in
# actor/huggingface.  Qwen's completed DualRead actor had already been merged;
# perform the same standard merge here when the selected MedGemma actor is still
# shard-only.  This runs only when the pipeline itself is explicitly launched.
if [[ -s "$actor_model/config.json" ]] && ! compgen -G "$actor_model/*.safetensors" >/dev/null; then
  actor_dir="$(dirname "$actor_model")"
  if compgen -G "$actor_dir/model_world_size_*_rank_0.pt" >/dev/null; then
    echo "[$(date -Is)] merging MedGemma FSDP actor into Hugging Face weights" \
      | tee -a "$run_dir/logs/pipeline.log"
    "$backend_python" "$merger" --local_dir "$actor_dir" \
      >"$run_dir/logs/merge_actor.log" 2>&1
  fi
fi

if [[ ! -s "$actor_model/config.json" ]] || ! compgen -G "$actor_model/*.safetensors" >/dev/null; then
  echo "incomplete MedGemma actor: $actor_model" >&2
  exit 5
fi

feature_root="$run_dir/features"
export ACTOR_MODEL="$actor_model" FEATURE_ROOT="$feature_root"
export NUM_SHARDS="${NUM_SHARDS:-2}"
if [[ "$mode" == "smoke" ]]; then
  # Portable fitting needs both labels on both sides of the deterministic
  # image-level fit/calibration split.  64 rows per shard is still a small
  # adapter run while avoiding the structurally invalid four-row smoke.
  export FEATURE_LIMIT="${FEATURE_LIMIT:-64}"
else
  export FEATURE_LIMIT=0
fi

IFS=',' read -r -a feature_gpus <<< "${FEATURE_GPU_IDS:-0,1}"
if [[ ${#feature_gpus[@]} -ne $NUM_SHARDS ]]; then
  echo "FEATURE_GPU_IDS count must equal NUM_SHARDS ($NUM_SHARDS)" >&2
  exit 2
fi

echo "[$(date -Is)] extracting MedGemma DualRead states actor=$actor_model" \
  | tee -a "$run_dir/logs/pipeline.log"
pids=()
for (( shard=0; shard<NUM_SHARDS; shard++ )); do
  bash "$exp/medgemma_probe/run_dualread_medgemma_feature_shard.sh" \
    "${feature_gpus[$shard]}" "$shard" \
    >"$run_dir/logs/features_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

echo "[$(date -Is)] fitting frozen DualRead-v1 heads" | tee -a "$run_dir/logs/pipeline.log"
CUDA_VISIBLE_DEVICES="${HEAD_GPU_ID:-${feature_gpus[0]}}" \
  "$analysis_python" "$exp/medgemma_probe/fit_eval_dualread_medgemma.py" \
  --train-features "$feature_root/train" \
  --validation-features "$feature_root/validation" \
  --test-features "$feature_root/slake_test" \
  --vqarad-features "$feature_root/vqa_rad_600" \
  --model "$actor_model" \
  --output "$run_dir/dualread" \
  --device cuda >"$run_dir/logs/fit_eval.log" 2>&1

sha256sum \
  "$exp/dualread_portable.py" \
  "$exp/medgemma_probe/extract_dualread_features_medgemma.py" \
  "$exp/medgemma_probe/fit_eval_dualread_medgemma.py" \
  "$run_dir/dualread/dualread_actor_specific.pt" \
  "$run_dir/dualread/result.json" >"$run_dir/artifact_sha256.txt"

cat >"$run_dir/run_completion.json" <<JSON
{
  "status": "COMPLETE",
  "run_id": "$run_id",
  "mode": "$mode",
  "actor": "$actor_model",
  "dualread_bundle": "$run_dir/dualread/dualread_actor_specific.pt",
  "result": "$run_dir/dualread/result.json"
}
JSON
echo "[$(date -Is)] MedGemma DualRead COMPLETE: $run_dir" | tee -a "$run_dir/logs/pipeline.log"
