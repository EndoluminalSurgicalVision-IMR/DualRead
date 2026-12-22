#!/usr/bin/env bash
# Complete the paper's 10-method CCG roster on the paired OOD manifest.
#
# Each proxy reads the exact frozen RLVR answer already stored in the DualRead
# feature cache.  Three lanes run independently; each handles one seed for Qwen
# and then the same seed for MedGemma.  The script is restart-safe.
set -uo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exp=$root/experiment
py="${DUALREAD_BACKEND_PYTHON:?set DUALREAD_BACKEND_PYTHON to the verl/vLLM env python}"
ccg=${CCG_ARTIFACT:-$exp/artifacts/natural_visual_verifier/ccg_ood_v1}
manifest=${CCG_MANIFEST:-$ccg/manifests/combined_paired_evaluation.jsonl}
eval_root=$ccg/paired
probe_root=$ccg/probes
sap_root=$exp/artifacts/natural_visual_verifier/saplma_states_v1
tag=${CCG_TAG:-ood_ccg_paired_v1}
expected=${CCG_EXPECTED:-1668}

mkdir -p "$probe_root"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

say() {
  printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$probe_root/run.log"
}

actor() {
  case "$1/$2" in
    qwen/43)
      printf '%s\n' "$exp/runs_protocol/v2__rlvr__seed43/ckpt/global_step_117/actor/huggingface"
      ;;
    qwen/*)
      printf '%s\n' "$exp/runs_protocol/v2__rlvr__seed$2__fourgpu_confirm1/ckpt/global_step_117/actor/huggingface"
      ;;
    medgemma/43)
      printf '%s\n' "$exp/medgemma_probe/runs/medgemma_rlvr_seed43_2gpu/ckpt/global_step_117/actor/huggingface"
      ;;
    medgemma/*)
      printf '%s\n' "$exp/medgemma_probe/runs/medgemma_rlvr_seed$2_2gpu_prospective1/ckpt/global_step_117/actor/huggingface"
      ;;
  esac
}

features() {
  printf '%s\n' "$eval_root/$1/main/seed$2/dualread"
}

answers() {
  printf '%s\n' "$probe_root/$1/seed$2/frozen_answers.jsonl"
}

line_count_is_complete() {
  [ -s "$1" ] && [ "$(wc -l < "$1")" -eq "$expected" ]
}

wait_for_features() {
  local bb=$1 seed=$2 cache
  cache=$(features "$bb" "$seed")
  while true; do
    local rows
    rows=$(find "$cache" -type f -path '*/chunk_*.jsonl' -print0 2>/dev/null \
      | xargs -0 -r cat 2>/dev/null | wc -l)
    [ "$rows" -eq "$expected" ] && return 0
    sleep 60
  done
}

freeze_answers() {
  local bb=$1 seed=$2 dest
  dest=$(answers "$bb" "$seed")
  if line_count_is_complete "$dest"; then
    return 0
  fi
  "$py" "$exp/scripts/freeze_ood_ccg_feature_answers.py" \
    --features "$(features "$bb" "$seed")" \
    --output "$dest" --expected-rows "$expected"
}

run_one() {
  local gpu=$1 bb=$2 seed=$3 model dest sap ptrue
  model=$(actor "$bb" "$seed")
  dest=$probe_root/$bb/seed$seed
  sap=$sap_root/$bb/seed$seed/$tag.npz
  mkdir -p "$dest" "$(dirname "$sap")"

  wait_for_features "$bb" "$seed"
  freeze_answers "$bb" "$seed" >"$dest/freeze.log" 2>&1 || {
    say "gpu$gpu $bb/seed$seed freeze FAILED"
    return 1
  }

  if [ ! -s "$sap" ]; then
    say "gpu$gpu $bb/seed$seed SAPLMA start"
    CUDA_VISIBLE_DEVICES=$gpu "$py" "$exp/scripts/extract_saplma_states.py" \
      --model "$model" --features "$(features "$bb" "$seed")" \
      --repo-root "$root" --output "$sap" --device cuda \
      >"$dest/saplma.log" 2>&1 || {
        say "gpu$gpu $bb/seed$seed SAPLMA FAILED"
        return 1
      }
    say "gpu$gpu $bb/seed$seed SAPLMA done"
  fi

  if [ "$bb" = qwen ]; then
    ptrue=$exp/artifacts/natural_visual_verifier/ptrue_seed${seed}_v1/${tag}_predictions.jsonl
  else
    ptrue=$exp/medgemma_probe/ptrue_medgemma_seed${seed}_v1/${tag}_predictions.jsonl
  fi
  if ! line_count_is_complete "$ptrue"; then
    say "gpu$gpu $bb/seed$seed P(True) start"
    if [ "$bb" = qwen ]; then
      "$py" "$exp/scripts/ptrue_eval_v2.py" \
        --seed "$seed" --gpu "$gpu" --only-extra \
        --extra-split "$tag" "$manifest" "$(answers "$bb" "$seed")" \
        >"$dest/ptrue.log" 2>&1
    else
      "$py" "$exp/medgemma_probe/ptrue_eval_medgemma.py" \
        --seed "$seed" --gpu "$gpu" --only-extra \
        --extra-split "$tag" "$manifest" "$(answers "$bb" "$seed")" \
        >"$dest/ptrue.log" 2>&1
    fi
    if ! line_count_is_complete "$ptrue"; then
      say "gpu$gpu $bb/seed$seed P(True) FAILED"
      return 1
    fi
    say "gpu$gpu $bb/seed$seed P(True) done"
  fi

  if ! line_count_is_complete "$dest/prompted.jsonl"; then
    say "gpu$gpu $bb/seed$seed prompted start"
    CUDA_VISIBLE_DEVICES=$gpu "$py" \
      "$exp/scripts/eval_prompted_confidence_baselines.py" \
      --model "$model" --answers "$(answers "$bb" "$seed")" \
      --manifest "$manifest" --repo-root "$root" \
      --output "$dest/prompted.jsonl" --device cuda \
      >"$dest/prompted.log" 2>&1 || {
        say "gpu$gpu $bb/seed$seed prompted FAILED"
        return 1
      }
    if ! line_count_is_complete "$dest/prompted.jsonl"; then
      say "gpu$gpu $bb/seed$seed prompted row-count FAILED"
      return 1
    fi
    say "gpu$gpu $bb/seed$seed prompted done"
  fi

  touch "$dest/PROBES_COMPLETE"
  say "gpu$gpu $bb/seed$seed COMPLETE"
}

lane() {
  local gpu=$1 seed=$2
  run_one "$gpu" qwen "$seed" || return 1
  run_one "$gpu" medgemma "$seed" || return 1
}

say "starting three full-roster lanes"
lane 1 43 &
pid43=$!
lane 4 17 &
pid17=$!
lane 6 29 &
pid29=$!

status=0
wait "$pid43" || status=1
wait "$pid17" || status=1
wait "$pid29" || status=1
if [ "$status" -eq 0 ]; then
  touch "$probe_root/ALL_PROBES_COMPLETE"
  say "ALL_OOD_CCG_PROBES_COMPLETE"
else
  say "OOD CCG probe roster FAILED"
fi
exit "$status"
