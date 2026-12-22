#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 PHYSICAL_GPU SHARD" >&2
  exit 2
fi

gpu="$1"
shard="$2"
num_shards="${NUM_SHARDS:-2}"
case "$gpu" in ''|*[!0-9]*) echo "GPU must be a non-negative integer" >&2; exit 2;; esac
case "$shard" in ''|*[!0-9]*) echo "shard must be a non-negative integer" >&2; exit 2;; esac
if (( shard >= num_shards )); then
  echo "shard $shard is outside NUM_SHARDS=$num_shards" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="$gpu"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exp="$root/experiment"
# MedGemma requires the Gemma3-capable transformers + SentencePiece environment
# already used by run_grpo_medgemma.sh.  The historical Qwen dualread-inference environment
# does not contain SentencePiece.
python_bin="${FEATURE_PYTHON:-${DUALREAD_BACKEND_PYTHON:?set DUALREAD_BACKEND_PYTHON or FEATURE_PYTHON}}"
model="${ACTOR_MODEL:?ACTOR_MODEL must point to a complete MedGemma checkpoint}"
output="${FEATURE_ROOT:?FEATURE_ROOT must be set}"
limit="${FEATURE_LIMIT:-0}"

specifications=(
  "train|$exp/manifests/slake_train.jsonl"
  "validation|$exp/manifests/slake_validation.jsonl"
  "slake_test|$exp/manifests/slake_test.jsonl"
  "vqa_rad_600|$exp/manifests/vqa_rad_600.jsonl"
)

for specification in "${specifications[@]}"; do
  IFS='|' read -r split manifest <<< "$specification"
  "$python_bin" "$exp/medgemma_probe/extract_dualread_features_medgemma.py" \
    --manifest "$manifest" \
    --model "$model" \
    --repo-root "$root" \
    --out-root "$output/$split" \
    --shard "$shard" \
    --num-shards "$num_shards" \
    --chunk-size "${CHUNK_SIZE:-32}" \
    --max-new-tokens 256 \
    --attention-temperature 0.1 \
    --limit "$limit" \
    --device cuda
done
