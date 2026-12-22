#!/usr/bin/env bash
# Qwen VL-Calibration: merge FSDP shards, then native dual-confidence CCG on the
# frozen 442-row manifest, three seeds. Runs on GPUs 4-7 (four shards).
set -uo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; exp=$root/experiment
back="${DUALREAD_BACKEND_PYTHON:?set DUALREAD_BACKEND_PYTHON to the verl/vLLM env python}"
apy="${DUALREAD_ANALYSIS_PYTHON:-python3}"
merger=$exp/third_party/vlcal_protocolv2/scripts/model_merger.py
out=$exp/artifacts/natural_visual_verifier/qwen_vl_ccg_v1
log=$out/run.log; mkdir -p "$out"
GPUS=(4 5 6 7); NS=${#GPUS[@]}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
say(){ printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$log"; }
say "starting on GPUs ${GPUS[*]}"
for s in 43 17 29; do
  actor=$exp/runs_protocol/v2__vl_calibration__seed$s/ckpt/global_step_117/actor
  if ls "$actor/huggingface"/*.safetensors >/dev/null 2>&1; then say "seed$s already merged"; continue; fi
  say "merging seed$s"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} "$back" "$merger" --local_dir "$actor" >"$out/merge_seed$s.log" 2>&1
  ls "$actor/huggingface"/*.safetensors >/dev/null 2>&1 || { say "MERGE FAILED seed$s (see merge_seed$s.log)"; exit 5; }
  say "seed$s merged"
done
REAL=$exp/medgemma_probe/trackb_eval/ccg/real_manifest_442.jsonl
HARD=$exp/medgemma_probe/grounding_pilot/qwen_seed43/slake_test_hardneg_hashcorrected.jsonl
for s in 43 17 29; do for cond in real hardneg; do
  d=$out/seed$s/$cond; [ -s "$d/predictions.jsonl" ] && continue
  mkdir -p "$d"; [ "$cond" = real ] && MAN=$REAL || MAN=$HARD
  say "seed$s $cond ($NS shards)"
  for i in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} "$back" $exp/medgemma_probe/generate_trackb_medgemma.py \
      --method vl_calibration \
      --model "$exp/runs_protocol/v2__vl_calibration__seed$s/ckpt/global_step_117/actor/huggingface" \
      --manifest "$MAN" --output "$d/pred.shard$i.jsonl" --repo-root $root \
      --shard $i --num-shards $NS --device cuda >"$d/gen.shard$i.log" 2>&1 &
  done; wait
  "$apy" $exp/medgemma_probe/merge_trackb_predictions.py --manifest "$MAN" \
    --outputs $(for i in "${!GPUS[@]}"; do printf '%s ' "$d/pred.shard$i.jsonl"; done) \
    --output "$d/predictions.jsonl" >"$d/merge.log" 2>&1
  say "seed$s $cond merged"
done; done
"$apy" $exp/medgemma_probe/score_trackb_ccg.py --root "$out" --out "$out/ccg_3seed.json" \
  --n-boot 10000 --seed 20260720 2>&1 | tee -a "$log"
say QWEN_VL_CCG_COMPLETE
