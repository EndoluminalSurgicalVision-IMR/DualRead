#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 PHYSICAL_GPU ARM(pik|bicr)" >&2
  exit 2
fi
physical_gpu="$1"
arm="$2"
if [[ "$physical_gpu" != "0" && "$physical_gpu" != "1" ]]; then
  echo "Only user-authorized physical GPUs 0 and 1 are allowed" >&2
  exit 2
fi
if [[ "$arm" != "pik" && "$arm" != "bicr" ]]; then
  echo "Arm must be pik or bicr" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="$physical_gpu"
export TOKENIZERS_PARALLELISM=false

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exp="$root/experiment"
features="$exp/artifacts/natural_visual_verifier/bicr_features_v1"
output="$exp/artifacts/natural_visual_verifier/bicr_baseline_v1/$arm"

"${DUALREAD_ANALYSIS_PYTHON:-python3}" \
  "$exp/scripts/train_eval_bicr_baseline.py" \
  --arm "$arm" \
  --train-features "$features/train" \
  --validation-features "$features/validation" \
  --test-features "$features/slake_test" \
  --vqarad-features "$features/vqa_rad_600" \
  --output "$output" \
  --seed 20260717 \
  --n-trials 50 \
  --batch-size 32 \
  --max-epochs 200 \
  --patience 20 \
  --device cuda

