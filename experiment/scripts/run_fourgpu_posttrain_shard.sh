#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 6 ]]; then
  echo "usage: $0 MODE(natural|prompt|sc) EXPERIMENT_SEED RUN_ID PHYSICAL_GPU SHARD(0|1) ARTIFACT_TAG" >&2
  exit 2
fi
mode="$1"
seed="$2"
run_id="$3"
gpu="$4"
shard="$5"
tag="$6"

case "$mode" in natural|prompt|sc) ;; *) echo "invalid mode: $mode" >&2; exit 2 ;; esac
[[ "$seed" =~ ^[0-9]+$ ]] || { echo "invalid seed" >&2; exit 2; }
[[ "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "invalid run ID" >&2; exit 2; }
[[ "$tag" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "invalid artifact tag" >&2; exit 2; }
case "$gpu" in 0|1|2|3|4|5|6|7) ;; *) echo "invalid physical GPU" >&2; exit 2 ;; esac
case "$shard" in 0|1) ;; *) echo "shard must be 0 or 1" >&2; exit 2 ;; esac

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exp="$root/experiment"
python_bin="${DUALREAD_MAIN_PYTHON:?set DUALREAD_MAIN_PYTHON to the transformers-only env python}"
model="$exp/runs_protocol/$run_id/ckpt/global_step_117/actor/huggingface"
features="$exp/artifacts/natural_visual_verifier/features_${tag}"
prompt_features="$exp/artifacts/natural_visual_verifier/prompt_features_${tag}"
sc_samples="$exp/artifacts/natural_visual_verifier/self_consistency_${tag}/samples"

if [[ ! -s "$model/config.json" ]] || ! compgen -G "$model/*.safetensors" >/dev/null; then
  echo "missing merged exact-four-GPU actor: $model" >&2
  exit 5
fi

export CUDA_VISIBLE_DEVICES="$gpu"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

if [[ "$mode" == "natural" ]]; then
  specifications=(
    "train|$exp/manifests/slake_train.jsonl"
    "validation|$exp/manifests/slake_validation.jsonl"
    "slake_test|$exp/manifests/slake_test.jsonl"
    "vqa_rad_600|$exp/manifests/vqa_rad_600.jsonl"
  )
  for specification in "${specifications[@]}"; do
    IFS='|' read -r split manifest <<< "$specification"
    "$python_bin" "$exp/scripts/extract_natural_visual_features.py" \
      --manifest "$manifest" --model "$model" --repo-root "$root" \
      --out-root "$features/$split" --shard "$shard" --num-shards 2 \
      --chunk-size 32 --max-new-tokens 256 --attention-temperature 0.1 --device cuda
  done
elif [[ "$mode" == "prompt" ]]; then
  specifications=(
    "train|$exp/manifests/slake_train.jsonl"
    "validation|$exp/manifests/slake_validation.jsonl"
    "slake_test|$exp/manifests/slake_test.jsonl"
    "vqa_rad_600|$exp/manifests/vqa_rad_600.jsonl"
  )
  for specification in "${specifications[@]}"; do
    IFS='|' read -r split manifest <<< "$specification"
    "$python_bin" "$exp/scripts/extract_bicr_prompt_features.py" \
      --manifest "$manifest" --natural-features "$features/$split" \
      --model "$model" --repo-root "$root" --out-root "$prompt_features/$split" \
      --shard "$shard" --num-shards 2 --batch-qa 4 --chunk-size 32 --device cuda
  done
else
  mkdir -p "$sc_samples"
  for split in slake_validation slake_test vqa_rad_600; do
    "$python_bin" "$exp/scripts/base_infer_worker.py" \
      --manifest "$exp/manifests/${split}.jsonl" --repo-root "$root" \
      --model "$model" --out "$sc_samples/${split}.shard${shard}.jsonl" \
      --mode sampled --n 8 --seed 20260717 --shard "$shard" --num-shards 2 \
      --max-new-tokens 256
  done
fi
