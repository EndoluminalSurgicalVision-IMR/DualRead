#!/usr/bin/env bash
# SAPLMA hidden-state extraction and frozen SLAKE-head evaluation for the five
# new OOD domains, both backbones, three actor seeds.
#
# VQA-Med 2019 is replayed on all 496 rows first.  A manifest-keyed closed64
# state file is then materialized for the table metric.  The option-visible
# PMC/Omni/ReX split names carry an "ood6ov" prefix so legacy choice-hidden
# states can never be selected accidentally by fit_saplma_probe.py.
set -uo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/ood6_probe_runner_common.sh"
ood6_parse_runner_args "$@" || exit $?

saplma_root=$ood6_nv_root/saplma_states_v1
saplma_closed_tag=ood6ov_vqamed2019_closed64

saplma_paths() {
  local backbone=$1
  local seed=$2
  local dataset=$3
  local tag
  tag=$(ood6_split_tag "$dataset") || return
  saplma_dir=$saplma_root/$backbone/seed$seed
  saplma_npz=$saplma_dir/$tag.npz
  saplma_jsonl=$saplma_dir/$tag.jsonl
  saplma_audit=$saplma_dir/$tag.audit.json
}

saplma_filter_closed() {
  local backbone=$1
  local seed=$2
  saplma_paths "$backbone" "$seed" vqamed2019 || return
  ood6_filter_closed_saplma \
    "$saplma_npz" \
    "$saplma_jsonl" \
    "$saplma_dir/$saplma_closed_tag.npz" \
    "$saplma_dir/$saplma_closed_tag.jsonl" >/dev/null
}

saplma_dry_run_job() {
  local gpu=$1
  local backbone=$2
  local seed=$3
  local dataset=$4
  local actor features
  actor=$(ood6_actor_path "$backbone" "$seed") || return
  features=$(ood6_feature_dir "$dataset" "$backbone" "$seed") || return
  saplma_paths "$backbone" "$seed" "$dataset" || return
  ood6_preflight "$dataset" "$backbone" "$seed" >/dev/null || return
  ood6_print_command \
    env "CUDA_VISIBLE_DEVICES=$gpu" \
    "$ood6_model_python" \
    "$ood6_experiment_root/scripts/extract_saplma_states.py" \
    --model "$actor" \
    --features "$features" \
    --repo-root "$ood6_project_root" \
    --output "$saplma_npz" \
    --device cuda
}

saplma_job() {
  local gpu=$1
  local backbone=$2
  local seed=$3
  local dataset=$4
  local actor features expected
  actor=$(ood6_actor_path "$backbone" "$seed") || return
  features=$(ood6_feature_dir "$dataset" "$backbone" "$seed") || return
  expected=$(ood6_expected_rows "$dataset") || return
  saplma_paths "$backbone" "$seed" "$dataset" || return
  ood6_preflight "$dataset" "$backbone" "$seed" >/dev/null || return

  if [[ -e "$saplma_npz" || -e "$saplma_jsonl" || -e "$saplma_audit" ]]; then
    if [[ -s "$saplma_audit" ]] \
        && ood6_inspect_saplma \
          "$dataset" "$saplma_npz" "$saplma_jsonl" "$expected" >/dev/null; then
      if [[ "$dataset" == vqamed2019 ]]; then
        saplma_filter_closed "$backbone" "$seed" || return
      fi
      printf '[skip] SAPLMA %s/%s/seed%s is complete\n' \
        "$dataset" "$backbone" "$seed"
      return 0
    fi
    if [[ "$dataset" == vqamed2019 ]]; then
      ood6_archive_partial \
        "$(ood6_dataset_slug "$dataset")_${backbone}_seed${seed}_saplma" \
        "$saplma_npz" "$saplma_jsonl" "$saplma_audit" \
        "$saplma_dir/$saplma_closed_tag.npz" \
        "$saplma_dir/$saplma_closed_tag.jsonl" || return
    else
      ood6_archive_partial \
        "$(ood6_dataset_slug "$dataset")_${backbone}_seed${seed}_saplma" \
        "$saplma_npz" "$saplma_jsonl" "$saplma_audit" || return
    fi
  fi

  mkdir -p "$saplma_dir"
  local log_dir
  log_dir=$(ood6_job_dir "$dataset" "$backbone" "$seed") || return
  mkdir -p "$log_dir"
  printf '[start] SAPLMA gpu=%s dataset=%s backbone=%s seed=%s\n' \
    "$gpu" "$dataset" "$backbone" "$seed"
  CUDA_VISIBLE_DEVICES=$gpu "$ood6_model_python" \
    "$ood6_experiment_root/scripts/extract_saplma_states.py" \
    --model "$actor" \
    --features "$features" \
    --repo-root "$ood6_project_root" \
    --output "$saplma_npz" \
    --device cuda \
    >"$log_dir/saplma.log" 2>&1 || return
  [[ -s "$saplma_audit" ]] || ood6_die "SAPLMA audit missing: $saplma_audit" || return
  ood6_inspect_saplma \
    "$dataset" "$saplma_npz" "$saplma_jsonl" "$expected" >/dev/null || return
  if [[ "$dataset" == vqamed2019 ]]; then
    saplma_filter_closed "$backbone" "$seed" || return
  fi
  printf '[done] SAPLMA dataset=%s backbone=%s seed=%s rows=%s\n' \
    "$dataset" "$backbone" "$seed" "$expected"
}

saplma_fit_prerequisites() {
  local backbone seed split
  for backbone in qwen medgemma; do
    for seed in "${ood6_seeds[@]}"; do
      for split in train; do
        [[ -s "$saplma_root/$backbone/seed$seed/$split.npz" ]] \
          || ood6_die "SAPLMA fit state missing: $saplma_root/$backbone/seed$seed/$split.npz" \
          || return
        [[ -s "$saplma_root/$backbone/seed$seed/$split.jsonl" ]] \
          || ood6_die "SAPLMA fit metadata missing: $saplma_root/$backbone/seed$seed/$split.jsonl" \
          || return
      done
    done
  done
}

saplma_fit() {
  local fit_output=$ood6_output_root/saplma/ood6_probe_result.json
  local fit_gpu=${OOD6_FIT_GPU:-${ood6_gpus[0]}}
  local backbone seed dataset destination expected
  local pending=0
  saplma_fit_prerequisites || return

  # The six-domain aggregator consumes per-question calibrated scores, not just
  # a metric summary.  Validate every expected destination before deciding
  # whether the fit/eval pass can be skipped.
  for backbone in qwen medgemma; do
    for seed in "${ood6_seeds[@]}"; do
      for dataset in "${ood6_datasets[@]}"; do
        destination=$(ood6_job_dir "$dataset" "$backbone" "$seed") || return
        expected=$(ood6_expected_rows "$dataset") || return
        if [[ -e "$destination/saplma.jsonl" ]]; then
          if ! ood6_inspect_jsonl \
              "$dataset" "$destination/saplma.jsonl" "$expected" \
              --required-field saplma --required-field z >/dev/null; then
            ood6_archive_partial \
              "$(ood6_dataset_slug "$dataset")_${backbone}_seed${seed}_saplma_scores" \
              "$destination/saplma.jsonl" \
              "$destination/saplma.closed64.jsonl" || return
            pending=1
          elif [[ "$dataset" == vqamed2019 ]]; then
            ood6_filter_closed_jsonl \
              "$dataset" \
              "$destination/saplma.jsonl" \
              "$destination/saplma.closed64.jsonl" \
              --required-field saplma --required-field z >/dev/null || return
          fi
        else
          pending=1
        fi
      done
    done
  done

  if ((pending == 0)) \
      && [[ -s "$fit_output" ]] \
      && rg -q '"schema": "ood6_saplma_predictions_v1"' "$fit_output"; then
    printf '[skip] SAPLMA OOD6 fit result exists: %s\n' "$fit_output"
    return 0
  fi
  if [[ -e "$fit_output" ]]; then
    ood6_archive_partial saplma_ood6_fit_summary "$fit_output" || return
  fi
  mkdir -p "$(dirname "$fit_output")"
  printf '[start] SAPLMA frozen-head fit/eval on gpu=%s\n' "$fit_gpu"
  CUDA_VISIBLE_DEVICES=$fit_gpu "$ood6_analysis_python" \
    "$ood6_experiment_root/scripts/fit_eval_ood6_saplma.py" \
    --state-root "$saplma_root" \
    --output-root "$ood6_output_root" \
    --summary-output "$fit_output" \
    --device cuda \
    >"$ood6_output_root/saplma/fit.log" 2>&1 || return
  [[ -s "$fit_output" ]] || ood6_die "SAPLMA fit result missing: $fit_output" || return
  for backbone in qwen medgemma; do
    for seed in "${ood6_seeds[@]}"; do
      for dataset in "${ood6_datasets[@]}"; do
        destination=$(ood6_job_dir "$dataset" "$backbone" "$seed") || return
        expected=$(ood6_expected_rows "$dataset") || return
        ood6_inspect_jsonl \
          "$dataset" "$destination/saplma.jsonl" "$expected" \
          --required-field saplma --required-field z >/dev/null || return
        if [[ "$dataset" == vqamed2019 ]]; then
          ood6_filter_closed_jsonl \
            "$dataset" \
            "$destination/saplma.jsonl" \
            "$destination/saplma.closed64.jsonl" \
            --required-field saplma --required-field z >/dev/null || return
        fi
      done
    done
  done
  printf '[done] SAPLMA frozen-head result: %s\n' "$fit_output"
}

jobs=()
for backbone in qwen medgemma; do
  for dataset in "${ood6_datasets[@]}"; do
    for seed in "${ood6_seeds[@]}"; do
      jobs+=("$backbone:$dataset:$seed")
    done
  done
done

if ((ood6_dry_run)); then
  saplma_fit_prerequisites || exit 1
  for index in "${!jobs[@]}"; do
    IFS=: read -r backbone dataset seed <<<"${jobs[$index]}"
    gpu=${ood6_gpus[$((index % ${#ood6_gpus[@]}))]}
    saplma_dry_run_job "$gpu" "$backbone" "$seed" "$dataset" || exit 1
  done
  fit_output=$ood6_output_root/saplma/ood6_probe_result.json
  fit_gpu=${OOD6_FIT_GPU:-${ood6_gpus[0]}}
  ood6_print_command \
    env "CUDA_VISIBLE_DEVICES=$fit_gpu" \
    "$ood6_analysis_python" \
    "$ood6_experiment_root/scripts/fit_eval_ood6_saplma.py" \
    --state-root "$saplma_root" \
    --output-root "$ood6_output_root" \
    --summary-output "$fit_output" \
    --device cuda
  printf '[dry-run] validated 30 SAPLMA extraction cells and the fit inputs; no output was written\n'
  exit 0
fi

mkdir -p "$ood6_output_root"
worker_pids=()
worker_names=()
for lane in "${!ood6_gpus[@]}"; do
  ((lane < ${#jobs[@]})) || break
  gpu=${ood6_gpus[$lane]}
  (
    lane_status=0
    for ((index = lane; index < ${#jobs[@]}; index += ${#ood6_gpus[@]})); do
      IFS=: read -r backbone dataset seed <<<"${jobs[$index]}"
      saplma_job "$gpu" "$backbone" "$seed" "$dataset" || lane_status=1
    done
    exit "$lane_status"
  ) &
  worker_pids+=("$!")
  worker_names+=("gpu$gpu")
done

status=0
for index in "${!worker_pids[@]}"; do
  if ! wait "${worker_pids[$index]}"; then
    printf '[failed] SAPLMA worker %s\n' "${worker_names[$index]}" >&2
    status=1
  fi
done
if ((status == 0)); then
  saplma_fit || status=1
fi
exit "$status"
