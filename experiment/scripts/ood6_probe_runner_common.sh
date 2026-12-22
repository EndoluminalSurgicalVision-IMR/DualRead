#!/usr/bin/env bash
# Shared, source-only helpers for the frozen option-visible OOD6 probe runners.
# shellcheck shell=bash

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  printf 'This file is a helper and must be sourced by an OOD6 runner.\n' >&2
  exit 2
fi

ood6_project_root="${DUALREAD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ood6_experiment_root=$ood6_project_root/experiment
ood6_nv_root=$ood6_experiment_root/artifacts/natural_visual_verifier
ood6_output_root=${OOD6_OUTPUT_ROOT:-$ood6_nv_root/ood6_reliability_probes_v1}
ood6_model_python="${DUALREAD_BACKEND_PYTHON:?set DUALREAD_BACKEND_PYTHON to the verl/vLLM env python}"
ood6_analysis_python="${DUALREAD_ANALYSIS_PYTHON:-python3}"
ood6_artifact_tool=$ood6_experiment_root/scripts/ood6_probe_artifacts.py
ood6_datasets=(pathvqa pmcvqa omnimedvqa rexvqa vqamed2019)
ood6_seeds=(43 17 29)

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

ood6_die() {
  printf '[error] %s\n' "$*" >&2
  return 1
}

ood6_dataset_slug() {
  case "$1" in
    pathvqa) echo pathvqa_1000 ;;
    pmcvqa) echo pmcvqa_mc_text_1000 ;;
    omnimedvqa) echo omnimedvqa_mc_text_920 ;;
    rexvqa) echo rexvqa_mc_text_1000 ;;
    vqamed2019) echo vqamed2019_full496 ;;
    *) ood6_die "unknown dataset key: $1" ;;
  esac
}

ood6_split_tag() {
  case "$1" in
    pathvqa) echo ood6ov_pathvqa_1000 ;;
    pmcvqa) echo ood6ov_pmcvqa_mc_text_1000 ;;
    omnimedvqa) echo ood6ov_omnimedvqa_mc_text_920 ;;
    rexvqa) echo ood6ov_rexvqa_mc_text_1000 ;;
    vqamed2019) echo ood6ov_vqamed2019_full496 ;;
    *) ood6_die "unknown dataset key: $1" ;;
  esac
}

ood6_manifest() {
  case "$1" in
    pathvqa) echo "$ood6_experiment_root/manifests/pathvqa_1000.jsonl" ;;
    pmcvqa) echo "$ood6_experiment_root/manifests/pmcvqa_mc_text_1000.jsonl" ;;
    omnimedvqa) echo "$ood6_experiment_root/manifests/omnimedvqa_mc_text_920.jsonl" ;;
    rexvqa) echo "$ood6_experiment_root/manifests/rexvqa_mc_text_1000.jsonl" ;;
    vqamed2019)
      echo "$ood6_project_root/data/VQA-Med-2019/annotations/test_vqarad_dedup.jsonl"
      ;;
    *) ood6_die "unknown dataset key: $1" ;;
  esac
}

ood6_manifest_sha256() {
  case "$1" in
    pathvqa) echo d3e3bbbc816a5ced00fc5ec82302d83f84d3448678e6825feab017e55b16c944 ;;
    pmcvqa) echo 7a18022d4f1d77848864668c746f16fa701a44a8206b693e6da35fd074b65c6c ;;
    omnimedvqa) echo e4d507fec9fad2c560333a45d435e4e63fd85e7d8c1e66c9d5b3a534cc2a922c ;;
    rexvqa) echo aa359e4ca0ee6f989fa020f775826375226b12d3568db6d0600638572c7677ca ;;
    vqamed2019) echo 1a809bc4fe63978169f819b6758025042a9302118fd7cac4ab8b17cac2601933 ;;
    *) ood6_die "unknown dataset key: $1" ;;
  esac
}

ood6_expected_rows() {
  case "$1" in
    pathvqa | pmcvqa | rexvqa) echo 1000 ;;
    omnimedvqa) echo 920 ;;
    vqamed2019) echo 496 ;;
    *) ood6_die "unknown dataset key: $1" ;;
  esac
}

ood6_protocol() {
  case "$1" in
    pmcvqa | omnimedvqa | rexvqa) echo option-visible ;;
    pathvqa | vqamed2019) echo free-form ;;
    *) ood6_die "unknown dataset key: $1" ;;
  esac
}

ood6_feature_dir() {
  local dataset=$1
  local backbone=$2
  local seed=$3
  case "$dataset" in
    pathvqa)
      echo "$ood6_nv_root/pathvqa_v1/$backbone/main/seed$seed/dualread"
      ;;
    pmcvqa)
      echo "$ood6_nv_root/option_visible_pmcvqa_mc_text_v1/$backbone/factual/seed$seed/dualread"
      ;;
    omnimedvqa)
      echo "$ood6_nv_root/option_visible_omnimedvqa_mc_text_v1/$backbone/factual/seed$seed/dualread"
      ;;
    rexvqa)
      echo "$ood6_nv_root/option_visible_rexvqa_mc_text_v1/$backbone/factual/seed$seed/dualread"
      ;;
    vqamed2019)
      echo "$ood6_nv_root/vqamed2019_v1/$backbone/main/seed$seed/dualread"
      ;;
    *) ood6_die "unknown dataset key: $dataset" ;;
  esac
}

ood6_actor_path() {
  case "$1/$2" in
    qwen/43)
      echo "$ood6_experiment_root/runs_protocol/v2__rlvr__seed43/ckpt/global_step_117/actor/huggingface"
      ;;
    qwen/17 | qwen/29)
      echo "$ood6_experiment_root/runs_protocol/v2__rlvr__seed$2__fourgpu_confirm1/ckpt/global_step_117/actor/huggingface"
      ;;
    medgemma/43)
      echo "$ood6_experiment_root/medgemma_probe/runs/medgemma_rlvr_seed43_2gpu/ckpt/global_step_117/actor/huggingface"
      ;;
    medgemma/17 | medgemma/29)
      echo "$ood6_experiment_root/medgemma_probe/runs/medgemma_rlvr_seed$2_2gpu_prospective1/ckpt/global_step_117/actor/huggingface"
      ;;
    *) ood6_die "unsupported backbone/seed: $1/$2" ;;
  esac
}

ood6_job_dir() {
  local slug
  slug=$(ood6_dataset_slug "$1") || return
  echo "$ood6_output_root/$slug/$2/seed$3"
}

ood6_preflight() {
  local dataset=$1
  local backbone=$2
  local seed=$3
  local manifest features actor expected manifest_sha protocol
  manifest=$(ood6_manifest "$dataset") || return
  features=$(ood6_feature_dir "$dataset" "$backbone" "$seed") || return
  actor=$(ood6_actor_path "$backbone" "$seed") || return
  expected=$(ood6_expected_rows "$dataset") || return
  manifest_sha=$(ood6_manifest_sha256 "$dataset") || return
  protocol=$(ood6_protocol "$dataset") || return
  [[ -d "$actor" ]] || ood6_die "actor missing: $actor" || return
  "$ood6_analysis_python" "$ood6_artifact_tool" preflight \
    --manifest "$manifest" \
    --features "$features" \
    --expected-manifest-rows "$expected" \
    --expected-sha256 "$manifest_sha" \
    --protocol "$protocol"
}

ood6_inspect_jsonl() {
  local dataset=$1
  local input=$2
  local expected_rows=$3
  shift 3
  local manifest manifest_sha manifest_rows
  manifest=$(ood6_manifest "$dataset") || return
  manifest_sha=$(ood6_manifest_sha256 "$dataset") || return
  manifest_rows=$(ood6_expected_rows "$dataset") || return
  "$ood6_analysis_python" "$ood6_artifact_tool" inspect-jsonl \
    --manifest "$manifest" \
    --expected-manifest-rows "$manifest_rows" \
    --expected-sha256 "$manifest_sha" \
    --input "$input" \
    --expected-rows "$expected_rows" \
    "$@"
}

ood6_archive_partial() {
  local label=$1
  shift
  local recovery_dir=
  local path
  for path in "$@"; do
    [[ -e "$path" ]] || continue
    if [[ -z "$recovery_dir" ]]; then
      recovery_dir=$ood6_output_root/recovery/$(date +%Y%m%dT%H%M%S)_$$_$label
      mkdir -p "$recovery_dir"
    fi
    mv -- "$path" "$recovery_dir/"
  done
  if [[ -n "$recovery_dir" ]]; then
    printf '[recover] moved partial %s artifacts to %s\n' "$label" "$recovery_dir"
  fi
}

ood6_ensure_frozen_answers() {
  local dataset=$1
  local backbone=$2
  local seed=$3
  local destination manifest features expected manifest_sha protocol
  destination=$(ood6_job_dir "$dataset" "$backbone" "$seed") || return
  manifest=$(ood6_manifest "$dataset") || return
  features=$(ood6_feature_dir "$dataset" "$backbone" "$seed") || return
  expected=$(ood6_expected_rows "$dataset") || return
  manifest_sha=$(ood6_manifest_sha256 "$dataset") || return
  protocol=$(ood6_protocol "$dataset") || return
  mkdir -p "$destination"
  if [[ -e "$destination/frozen_answers.jsonl" ]]; then
    if ood6_inspect_jsonl "$dataset" "$destination/frozen_answers.jsonl" "$expected" \
        --required-field parsed_answer --required-field raw_completion \
        --required-field z >/dev/null; then
      return 0
    fi
    ood6_archive_partial \
      "$(ood6_dataset_slug "$dataset")_${backbone}_seed${seed}_frozen" \
      "$destination/frozen_answers.jsonl" || return
  fi
  "$ood6_analysis_python" "$ood6_artifact_tool" freeze \
    --manifest "$manifest" \
    --features "$features" \
    --expected-manifest-rows "$expected" \
    --expected-sha256 "$manifest_sha" \
    --protocol "$protocol" \
    --output "$destination/frozen_answers.jsonl" \
    >"$destination/freeze.log" 2>&1 || return
  ood6_inspect_jsonl "$dataset" "$destination/frozen_answers.jsonl" "$expected" \
    --required-field parsed_answer --required-field raw_completion \
    --required-field z >/dev/null
}

ood6_filter_closed_jsonl() {
  local dataset=$1
  local input=$2
  local output=$3
  shift 3
  local manifest manifest_sha manifest_rows
  [[ "$dataset" == vqamed2019 ]] \
    || ood6_die "closed64 filtering is only defined for vqamed2019" || return
  manifest=$(ood6_manifest "$dataset") || return
  manifest_sha=$(ood6_manifest_sha256 "$dataset") || return
  manifest_rows=$(ood6_expected_rows "$dataset") || return
  if [[ -e "$output" ]]; then
    if ood6_inspect_jsonl "$dataset" "$output" 64 \
        --answer-type closed "$@" >/dev/null; then
      return 0
    fi
    ood6_archive_partial "vqamed2019_closed_jsonl" "$output" || return
  fi
  "$ood6_analysis_python" "$ood6_artifact_tool" filter-jsonl \
    --manifest "$manifest" \
    --expected-manifest-rows "$manifest_rows" \
    --expected-sha256 "$manifest_sha" \
    --input "$input" \
    --output "$output" \
    --answer-type closed \
    --expected-selected-rows 64 \
    "$@"
}

ood6_inspect_saplma() {
  local dataset=$1
  local input_npz=$2
  local input_jsonl=$3
  local expected_rows=$4
  shift 4
  local manifest manifest_sha manifest_rows
  manifest=$(ood6_manifest "$dataset") || return
  manifest_sha=$(ood6_manifest_sha256 "$dataset") || return
  manifest_rows=$(ood6_expected_rows "$dataset") || return
  "$ood6_analysis_python" "$ood6_artifact_tool" inspect-saplma \
    --manifest "$manifest" \
    --expected-manifest-rows "$manifest_rows" \
    --expected-sha256 "$manifest_sha" \
    --input-npz "$input_npz" \
    --input-jsonl "$input_jsonl" \
    --expected-rows "$expected_rows" \
    "$@"
}

ood6_filter_closed_saplma() {
  local input_npz=$1
  local input_jsonl=$2
  local output_npz=$3
  local output_jsonl=$4
  local manifest manifest_sha manifest_rows
  manifest=$(ood6_manifest vqamed2019) || return
  manifest_sha=$(ood6_manifest_sha256 vqamed2019) || return
  manifest_rows=$(ood6_expected_rows vqamed2019) || return
  if [[ -e "$output_npz" || -e "$output_jsonl" ]]; then
    if ood6_inspect_saplma \
        vqamed2019 "$output_npz" "$output_jsonl" 64 \
        --answer-type closed >/dev/null; then
      return 0
    fi
    ood6_archive_partial \
      vqamed2019_closed_saplma "$output_npz" "$output_jsonl" || return
  fi
  "$ood6_analysis_python" "$ood6_artifact_tool" filter-saplma \
    --manifest "$manifest" \
    --expected-manifest-rows "$manifest_rows" \
    --expected-sha256 "$manifest_sha" \
    --input-npz "$input_npz" \
    --input-jsonl "$input_jsonl" \
    --output-npz "$output_npz" \
    --output-jsonl "$output_jsonl" \
    --answer-type closed \
    --expected-selected-rows 64
}

ood6_parse_gpus() {
  local raw=${OOD6_GPUS:-0,1,2,3,4,5,6,7}
  raw=${raw//,/ }
  read -r -a ood6_gpus <<<"$raw"
  ((${#ood6_gpus[@]} > 0)) || ood6_die "OOD6_GPUS resolved to an empty list" || return
  local gpu
  local seen=" "
  for gpu in "${ood6_gpus[@]}"; do
    [[ "$gpu" =~ ^[0-9]+$ ]] || ood6_die "invalid GPU id: $gpu" || return
    [[ "$seen" != *" $gpu "* ]] || ood6_die "duplicate GPU id: $gpu" || return
    seen+="$gpu "
  done
}

ood6_print_command() {
  printf '[dry-run]'
  printf ' %q' "$@"
  printf '\n'
}

ood6_prompted_dry_run() {
  local gpu=$1
  local backbone=$2
  local dataset=$3
  local seed=$4
  local actor manifest destination
  actor=$(ood6_actor_path "$backbone" "$seed") || return
  manifest=$(ood6_manifest "$dataset") || return
  destination=$(ood6_job_dir "$dataset" "$backbone" "$seed") || return
  ood6_preflight "$dataset" "$backbone" "$seed" >/dev/null || return
  ood6_print_command \
    env "CUDA_VISIBLE_DEVICES=$gpu" \
    "$ood6_model_python" \
    "$ood6_experiment_root/scripts/eval_prompted_confidence_baselines.py" \
    --model "$actor" \
    --answers "$destination/frozen_answers.jsonl" \
    --manifest "$manifest" \
    --repo-root "$ood6_project_root" \
    --output "$destination/prompted.jsonl" \
    --device cuda
}

ood6_prompted_job() {
  local gpu=$1
  local backbone=$2
  local dataset=$3
  local seed=$4
  local actor manifest destination output audit expected
  actor=$(ood6_actor_path "$backbone" "$seed") || return
  manifest=$(ood6_manifest "$dataset") || return
  destination=$(ood6_job_dir "$dataset" "$backbone" "$seed") || return
  expected=$(ood6_expected_rows "$dataset") || return
  output=$destination/prompted.jsonl
  audit=$destination/prompted.audit.json

  ood6_preflight "$dataset" "$backbone" "$seed" >/dev/null || return
  ood6_ensure_frozen_answers "$dataset" "$backbone" "$seed" || return

  if [[ -e "$output" || -e "$audit" ]]; then
    if [[ -s "$audit" ]] \
        && ood6_inspect_jsonl "$dataset" "$output" "$expected" \
          --required-field self_probing --required-field prompt_ensemble \
          --required-field z >/dev/null; then
      if [[ "$dataset" == vqamed2019 ]]; then
        ood6_filter_closed_jsonl \
          "$dataset" "$output" "$destination/prompted.closed64.jsonl" \
          --required-field self_probing --required-field prompt_ensemble \
          --required-field z >/dev/null || return
      fi
      printf '[skip] prompted %s/%s/seed%s is complete\n' \
        "$dataset" "$backbone" "$seed"
      return 0
    fi
    ood6_archive_partial \
      "$(ood6_dataset_slug "$dataset")_${backbone}_seed${seed}_prompted" \
      "$output" "$audit" "$destination/prompted.closed64.jsonl" || return
  fi

  printf '[start] prompted gpu=%s dataset=%s backbone=%s seed=%s\n' \
    "$gpu" "$dataset" "$backbone" "$seed"
  CUDA_VISIBLE_DEVICES=$gpu "$ood6_model_python" \
    "$ood6_experiment_root/scripts/eval_prompted_confidence_baselines.py" \
    --model "$actor" \
    --answers "$destination/frozen_answers.jsonl" \
    --manifest "$manifest" \
    --repo-root "$ood6_project_root" \
    --output "$output" \
    --device cuda \
    >"$destination/prompted.log" 2>&1 || return
  [[ -s "$audit" ]] || ood6_die "prompted audit missing: $audit" || return
  ood6_inspect_jsonl "$dataset" "$output" "$expected" \
    --required-field self_probing --required-field prompt_ensemble \
    --required-field z >/dev/null || return
  if [[ "$dataset" == vqamed2019 ]]; then
    ood6_filter_closed_jsonl \
      "$dataset" "$output" "$destination/prompted.closed64.jsonl" \
      --required-field self_probing --required-field prompt_ensemble \
      --required-field z >/dev/null || return
  fi
  printf '[done] prompted gpu=%s dataset=%s backbone=%s seed=%s rows=%s\n' \
    "$gpu" "$dataset" "$backbone" "$seed" "$expected"
}

ood6_parse_runner_args() {
  ood6_dry_run=0
  if (($# == 1)) && [[ "$1" == --dry-run ]]; then
    ood6_dry_run=1
  elif (($# != 0)); then
    printf 'Usage: %s [--dry-run]\n' "$0" >&2
    return 2
  fi
  ood6_parse_gpus
}
