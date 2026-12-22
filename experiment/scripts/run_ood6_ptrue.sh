#!/usr/bin/env bash
# P(True) for both frozen RLVR backbones, three seeds, five new OOD domains.
#
# One process is launched per (backbone, seed), with all still-missing domains
# passed as repeated --extra-split arguments.  This loads each actor once rather
# than five times.  The evaluator's fixed temporary filenames use an OOD6-only
# tag and are moved into ood6_reliability_probes_v1 after validation.
set -uo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/ood6_probe_runner_common.sh"
ood6_parse_runner_args "$@" || exit $?

ptrue_evaluator() {
  case "$1" in
    qwen) echo "$ood6_experiment_root/scripts/ptrue_eval_v2.py" ;;
    medgemma) echo "$ood6_experiment_root/medgemma_probe/ptrue_eval_medgemma.py" ;;
    *) ood6_die "unknown backbone: $1" ;;
  esac
}

ptrue_raw_output() {
  local backbone=$1
  local seed=$2
  local tag=$3
  case "$backbone" in
    qwen)
      echo "$ood6_nv_root/ptrue_seed${seed}_v1/${tag}_predictions.jsonl"
      ;;
    medgemma)
      echo "$ood6_experiment_root/medgemma_probe/ptrue_medgemma_seed${seed}_v1/${tag}_predictions.jsonl"
      ;;
    *) ood6_die "unknown backbone: $backbone" ;;
  esac
}

ptrue_filter_closed() {
  local destination=$1
  ood6_filter_closed_jsonl \
    vqamed2019 \
    "$destination/ptrue.jsonl" \
    "$destination/ptrue.closed64.jsonl" \
    --required-field p_true --required-field z >/dev/null
}

# Sets ptrue_needs_run=1 when neither a validated destination nor a validated
# recoverable evaluator output exists.
ptrue_prepare_dataset() {
  local backbone=$1
  local seed=$2
  local dataset=$3
  local destination expected tag raw
  destination=$(ood6_job_dir "$dataset" "$backbone" "$seed") || return
  expected=$(ood6_expected_rows "$dataset") || return
  tag=$(ood6_split_tag "$dataset") || return
  raw=$(ptrue_raw_output "$backbone" "$seed" "$tag") || return
  ptrue_needs_run=0

  ood6_preflight "$dataset" "$backbone" "$seed" >/dev/null || return
  ood6_ensure_frozen_answers "$dataset" "$backbone" "$seed" || return
  if [[ -e "$destination/ptrue.jsonl" ]]; then
    if ood6_inspect_jsonl "$dataset" "$destination/ptrue.jsonl" "$expected" \
        --required-field p_true --required-field z >/dev/null; then
      if [[ "$dataset" == vqamed2019 ]]; then
        ptrue_filter_closed "$destination" || return
      fi
      printf '[skip] P(True) %s/%s/seed%s is complete\n' \
        "$dataset" "$backbone" "$seed"
      return 0
    fi
    ood6_archive_partial \
      "$(ood6_dataset_slug "$dataset")_${backbone}_seed${seed}_ptrue" \
      "$destination/ptrue.jsonl" "$destination/ptrue.closed64.jsonl" || return
  fi

  # A prior interrupted grouped run may have completed this domain before a
  # later domain failed.  Adopt that validated output instead of recomputing it.
  if [[ -e "$raw" ]]; then
    if ood6_inspect_jsonl "$dataset" "$raw" "$expected" \
        --required-field p_true --required-field z >/dev/null; then
      mkdir -p "$destination"
      mv -- "$raw" "$destination/ptrue.jsonl" || return
      if [[ "$dataset" == vqamed2019 ]]; then
        ptrue_filter_closed "$destination" || return
      fi
      printf '[recover] adopted complete P(True) %s/%s/seed%s\n' \
        "$dataset" "$backbone" "$seed"
      return 0
    fi
    ood6_archive_partial \
      "$(ood6_dataset_slug "$dataset")_${backbone}_seed${seed}_ptrue_raw" \
      "$raw" || return
  fi
  ptrue_needs_run=1
}

ptrue_finalize_dataset() {
  local backbone=$1
  local seed=$2
  local dataset=$3
  local destination expected tag raw
  destination=$(ood6_job_dir "$dataset" "$backbone" "$seed") || return
  expected=$(ood6_expected_rows "$dataset") || return
  tag=$(ood6_split_tag "$dataset") || return
  raw=$(ptrue_raw_output "$backbone" "$seed" "$tag") || return
  ood6_inspect_jsonl "$dataset" "$raw" "$expected" \
    --required-field p_true --required-field z >/dev/null || return
  mv -- "$raw" "$destination/ptrue.jsonl" || return
  if [[ "$dataset" == vqamed2019 ]]; then
    ptrue_filter_closed "$destination" || return
  fi
  printf '[done] P(True) dataset=%s backbone=%s seed=%s rows=%s\n' \
    "$dataset" "$backbone" "$seed" "$expected"
}

ptrue_command() {
  local gpu=$1
  local backbone=$2
  local seed=$3
  shift 3
  local evaluator dataset tag manifest destination
  evaluator=$(ptrue_evaluator "$backbone") || return
  ptrue_cmd=(
    "$ood6_model_python"
    "$evaluator"
    --seed "$seed"
    --gpu "$gpu"
    --only-extra
  )
  for dataset in "$@"; do
    tag=$(ood6_split_tag "$dataset") || return
    manifest=$(ood6_manifest "$dataset") || return
    destination=$(ood6_job_dir "$dataset" "$backbone" "$seed") || return
    ptrue_cmd+=(
      --extra-split "$tag" "$manifest" "$destination/frozen_answers.jsonl"
    )
  done
}

ptrue_dry_run_job() {
  local gpu=$1
  local backbone=$2
  local seed=$3
  local dataset
  for dataset in "${ood6_datasets[@]}"; do
    ood6_preflight "$dataset" "$backbone" "$seed" >/dev/null || return
  done
  ptrue_command "$gpu" "$backbone" "$seed" "${ood6_datasets[@]}" || return
  ood6_print_command "${ptrue_cmd[@]}"
}

ptrue_job() {
  local gpu=$1
  local backbone=$2
  local seed=$3
  local dataset
  local pending=()
  for dataset in "${ood6_datasets[@]}"; do
    ptrue_prepare_dataset "$backbone" "$seed" "$dataset" || return
    if ((ptrue_needs_run)); then
      pending+=("$dataset")
    fi
  done
  if ((${#pending[@]} == 0)); then
    return 0
  fi
  ptrue_command "$gpu" "$backbone" "$seed" "${pending[@]}" || return
  local log_dir=$ood6_output_root/ptrue_logs/$backbone
  mkdir -p "$log_dir"
  printf '[start] P(True) gpu=%s backbone=%s seed=%s domains=%s\n' \
    "$gpu" "$backbone" "$seed" "${pending[*]}"
  "${ptrue_cmd[@]}" >"$log_dir/seed${seed}.log" 2>&1 || return
  for dataset in "${pending[@]}"; do
    ptrue_finalize_dataset "$backbone" "$seed" "$dataset" || return
  done
}

jobs=()
for backbone in qwen medgemma; do
  for seed in "${ood6_seeds[@]}"; do
    jobs+=("$backbone:$seed")
  done
done

if ((ood6_dry_run)); then
  for index in "${!jobs[@]}"; do
    IFS=: read -r backbone seed <<<"${jobs[$index]}"
    gpu=${ood6_gpus[$((index % ${#ood6_gpus[@]}))]}
    ptrue_dry_run_job "$gpu" "$backbone" "$seed" || exit 1
  done
  printf '[dry-run] validated 30 P(True) domain/seed/backbone cells; no output was written\n'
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
      IFS=: read -r backbone seed <<<"${jobs[$index]}"
      ptrue_job "$gpu" "$backbone" "$seed" || lane_status=1
    done
    exit "$lane_status"
  ) &
  worker_pids+=("$!")
  worker_names+=("gpu$gpu")
done

status=0
for index in "${!worker_pids[@]}"; do
  if ! wait "${worker_pids[$index]}"; then
    printf '[failed] P(True) worker %s\n' "${worker_names[$index]}" >&2
    status=1
  fi
done
exit "$status"
