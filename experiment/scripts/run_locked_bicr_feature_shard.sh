#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 PHYSICAL_GPU SHARD(0|1)" >&2
  exit 2
fi

physical_gpu="$1"
shard="$2"
if [[ "$physical_gpu" != "0" && "$physical_gpu" != "1" ]]; then
  echo "Only user-authorized physical GPUs 0 and 1 are allowed" >&2
  exit 2
fi
if [[ "$shard" != "0" && "$shard" != "1" ]]; then
  echo "Shard must be 0 or 1" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="$physical_gpu"
export TOKENIZERS_PARALLELISM=false

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exp="$root/experiment"
python_bin="${DUALREAD_MAIN_PYTHON:?set DUALREAD_MAIN_PYTHON to the transformers-only env python}"
model="$exp/runs_protocol/v2__rlvr__seed43/ckpt/global_step_117/actor/huggingface"
output="$exp/artifacts/natural_visual_verifier/bicr_features_v1"

specifications=(
  "train|$exp/manifests/slake_train.jsonl|$exp/artifacts/natural_visual_verifier/features_v1_1/train"
  "validation|$exp/manifests/slake_validation.jsonl|$exp/artifacts/natural_visual_verifier/features_v1_1/validation"
  "slake_test|$exp/manifests/slake_test.jsonl|$exp/artifacts/natural_visual_verifier/features_v1_1/slake_test"
  "vqa_rad_600|$exp/manifests/vqa_rad_600.jsonl|$exp/artifacts/natural_visual_verifier/features_v1_1/vqa_rad_600"
)

for specification in "${specifications[@]}"; do
  IFS='|' read -r split manifest natural_features <<< "$specification"
  "$python_bin" "$exp/scripts/extract_bicr_prompt_features.py" \
    --manifest "$manifest" \
    --natural-features "$natural_features" \
    --model "$model" \
    --repo-root "$root" \
    --out-root "$output/$split" \
    --shard "$shard" \
    --num-shards 2 \
    --batch-qa 4 \
    --chunk-size 32 \
    --device cuda
done

