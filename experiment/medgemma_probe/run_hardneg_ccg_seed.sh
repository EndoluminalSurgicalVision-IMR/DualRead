#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 SEED GPU0 GPU1" >&2
  exit 2
fi
seed="$1"; gpu0="$2"; gpu1="$3"
case "$seed" in 43|17|29) ;; *) echo "seed must be 43, 17, or 29" >&2; exit 2;; esac
for gpu in "$gpu0" "$gpu1"; do
  case "$gpu" in 0|1|2|3|4|5|6|7) ;; *) echo "invalid GPU: $gpu" >&2; exit 2;; esac
done

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exp="$root/experiment"
backend="${DUALREAD_BACKEND_PYTHON:?set DUALREAD_BACKEND_PYTHON to the verl/vLLM env python}"
analysis="${DUALREAD_ANALYSIS_PYTHON:-python3}"
base="$exp/medgemma_probe/grounding_hardneg/medgemma_exact2gpu_3seed_v1"
seed_out="$base/seed${seed}"
hard_manifest="$exp/medgemma_probe/grounding_pilot/qwen_seed43/slake_test_hardneg_hashcorrected.jsonl"

if [[ "$seed" == 43 ]]; then
  actor="$exp/medgemma_probe/runs/medgemma_rlvr_seed43_2gpu/ckpt/global_step_117/actor/huggingface"
  dual_run="$exp/medgemma_probe/dualread_runs/medgemma_dualread_existing_rlvr_seed43_gpu23_v2"
else
  actor="$exp/medgemma_probe/runs/medgemma_rlvr_seed${seed}_2gpu_prospective1/ckpt/global_step_117/actor/huggingface"
  dual_run="$exp/medgemma_probe/dualread_runs/medgemma_dualread_seed${seed}_2gpu_prospective1"
fi
bundle="$dual_run/dualread/dualread_actor_specific.pt"
real_features="$dual_run/features/slake_test"
hard_features="$seed_out/features_hardneg"
mkdir -p "$seed_out/logs"

[[ -s "$bundle" ]] || { echo "DualRead bundle missing: $bundle" >&2; exit 5; }
compgen -G "$actor/*.safetensors" >/dev/null || { echo "actor missing: $actor" >&2; exit 5; }
if [[ ! -s "$hard_features/shard_00_of_02/audit.json" || \
      ! -s "$hard_features/shard_01_of_02/audit.json" ]]; then
  CUDA_VISIBLE_DEVICES="$gpu0" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false "$backend" \
    "$exp/medgemma_probe/extract_dualread_features_medgemma.py" \
    --manifest "$hard_manifest" --model "$actor" --repo-root "$root" \
    --out-root "$hard_features" --shard 0 --num-shards 2 --chunk-size 32 \
    --max-new-tokens 256 --attention-temperature 0.1 --device cuda \
    >"$seed_out/logs/hardneg_shard0.log" 2>&1 & p0=$!
  CUDA_VISIBLE_DEVICES="$gpu1" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false "$backend" \
    "$exp/medgemma_probe/extract_dualread_features_medgemma.py" \
    --manifest "$hard_manifest" --model "$actor" --repo-root "$root" \
    --out-root "$hard_features" --shard 1 --num-shards 2 --chunk-size 32 \
    --max-new-tokens 256 --attention-temperature 0.1 --device cuda \
    >"$seed_out/logs/hardneg_shard1.log" 2>&1 & p1=$!
  wait "$p0"; wait "$p1"
fi

"$analysis" "$exp/scripts/score_natural_dualread_portable.py" \
  --features "$real_features" --bundle "$bundle" \
  --output "$seed_out/real_predictions.jsonl" \
  --audit "$seed_out/real_predictions.audit.json" --condition real --device cpu \
  >"$seed_out/logs/score_real.log" 2>&1
"$analysis" "$exp/scripts/score_natural_dualread_portable.py" \
  --features "$hard_features" --bundle "$bundle" \
  --output "$seed_out/hardneg_predictions.jsonl" \
  --audit "$seed_out/hardneg_predictions.audit.json" --condition shuffle --device cpu \
  >"$seed_out/logs/score_hardneg.log" 2>&1

sha256sum "$seed_out/real_predictions.jsonl" "$seed_out/hardneg_predictions.jsonl" \
  "$bundle" >"$seed_out/artifact_sha256.txt"
cat >"$seed_out/pipeline_completion.json" <<JSON
{
  "status": "COMPLETE",
  "schema": "medgemma_hardnegative_ccg_seed_cache_v1",
  "seed": $seed,
  "actor": "$actor",
  "bundle": "$bundle",
  "real_predictions": "$seed_out/real_predictions.jsonl",
  "hardneg_predictions": "$seed_out/hardneg_predictions.jsonl"
}
JSON
echo "[$(date -Is)] MedGemma seed${seed} hard-negative cache COMPLETE"
