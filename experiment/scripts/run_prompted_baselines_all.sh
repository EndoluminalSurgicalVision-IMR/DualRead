#!/usr/bin/env bash
# Self-probing and prompt-ensemble on both backbones, three seeds, ID and OOD.
# Frozen actors, frozen answers, frozen manifests; four probe templates each.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exp="$root/experiment"
py="${DUALREAD_BACKEND_PYTHON:?set DUALREAD_BACKEND_PYTHON to the verl/vLLM env python}"
out="$exp/artifacts/natural_visual_verifier/prompted_baselines_v1"
log="$out/run.log"
mkdir -p "$out"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

say() { printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$log"; }

actor() {   # backbone seed
  case "$1/$2" in
    qwen/43) echo "$exp/runs_protocol/v2__rlvr__seed43/ckpt/global_step_117/actor/huggingface";;
    qwen/17) echo "$exp/runs_protocol/v2__rlvr__seed17__fourgpu_confirm1/ckpt/global_step_117/actor/huggingface";;
    qwen/29) echo "$exp/runs_protocol/v2__rlvr__seed29__fourgpu_confirm1/ckpt/global_step_117/actor/huggingface";;
    medgemma/43) echo "$exp/medgemma_probe/runs/medgemma_rlvr_seed43_2gpu/ckpt/global_step_117/actor/huggingface";;
    medgemma/17) echo "$exp/medgemma_probe/runs/medgemma_rlvr_seed17_2gpu_prospective1/ckpt/global_step_117/actor/huggingface";;
    medgemma/29) echo "$exp/medgemma_probe/runs/medgemma_rlvr_seed29_2gpu_prospective1/ckpt/global_step_117/actor/huggingface";;
  esac
}

answers() {  # backbone seed split
  local nv="$exp/artifacts/natural_visual_verifier"
  case "$1/$2" in
    qwen/43) echo "$nv/final_v1_1/$3/predictions.jsonl";;
    qwen/17) echo "$nv/final_seed17_fourgpu_v1/$3/predictions.jsonl";;
    qwen/29) echo "$nv/final_seed29_fourgpu_v1/$3/predictions.jsonl";;
    medgemma/43) echo "$exp/medgemma_probe/dualread_runs/medgemma_dualread_existing_rlvr_seed43_gpu23_v2/dualread/$3/predictions.jsonl";;
    *) echo "$exp/medgemma_probe/dualread_runs/medgemma_dualread_seed$2_2gpu_prospective1/dualread/$3/predictions.jsonl";;
  esac
}

for backbone in medgemma qwen; do
  for seed in 43 17 29; do
    for split in slake_test vqa_rad_600; do
      dest="$out/$backbone/seed$seed/$split"
      if [[ -s "$dest/predictions.jsonl" ]]; then say "$backbone/$seed/$split done; skip"; continue; fi
      mkdir -p "$dest"
      say "$backbone seed$seed $split (two shards)"
      for shard in 0 1; do
        CUDA_VISIBLE_DEVICES="$shard" "$py" \
          "$exp/scripts/eval_prompted_confidence_baselines.py" \
          --model "$(actor "$backbone" "$seed")" \
          --answers "$(answers "$backbone" "$seed" "$split")" \
          --manifest "$exp/manifests/$split.jsonl" \
          --repo-root "$root" \
          --output "$dest/shard$shard.jsonl" \
          --shard "$shard" --num-shards 2 --device cuda \
          >"$dest/shard$shard.log" 2>&1 &
      done
      wait
      cat "$dest/shard0.jsonl" "$dest/shard1.jsonl" > "$dest/predictions.jsonl"
      say "$backbone seed$seed $split merged ($(wc -l < "$dest/predictions.jsonl") rows)"
    done
  done
done
say ALL_PROMPTED_BASELINES_COMPLETE
