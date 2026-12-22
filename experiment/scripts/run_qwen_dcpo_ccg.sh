#!/usr/bin/env bash
# Qwen DCPO: merge the FSDP shards to HF weights, then verbalized-token CCG on
# the frozen 442-row manifest, three seeds, through the shared Track-B harness.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; exp=$root/experiment
back="${DUALREAD_BACKEND_PYTHON:?set DUALREAD_BACKEND_PYTHON to the verl/vLLM env python}"
apy="${DUALREAD_ANALYSIS_PYTHON:-python3}"
merger=$exp/third_party/vlcal_protocolv2/scripts/model_merger.py
out=$exp/artifacts/natural_visual_verifier/qwen_dcpo_ccg_v1
log=$out/run.log; mkdir -p "$out"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
say(){ printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$log"; }
busy(){ nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader,nounits | awk 'NF&&$1~/^[0-9]+$/{f=1}END{exit !f}'; }
st=0; while (( st < 2 )); do if busy 0 || busy 1; then st=0; else st=$((st+1)); fi; sleep 30; done
say "GPU 0-1 idle"

# 1. merge FSDP shards -> HF safetensors (CPU-bound, one seed at a time)
for s in 43 17 29; do
  actor=$exp/runs_protocol/v2__dcpo__seed$s/ckpt/global_step_117/actor
  if ls "$actor/huggingface"/*.safetensors >/dev/null 2>&1; then say "seed$s already merged"; continue; fi
  say "merging seed$s"
  "$back" "$merger" --local_dir "$actor" >"$out/merge_seed$s.log" 2>&1
  ls "$actor/huggingface"/*.safetensors >/dev/null 2>&1 || { say "MERGE FAILED seed$s"; exit 5; }
  say "seed$s merged"
done

# 2. CCG generation, both conditions
REAL=$exp/medgemma_probe/trackb_eval/ccg/real_manifest_442.jsonl
HARD=$exp/medgemma_probe/grounding_pilot/qwen_seed43/slake_test_hardneg_hashcorrected.jsonl
for s in 43 17 29; do for cond in real hardneg; do
  d=$out/seed$s/$cond; [ -s "$d/predictions.jsonl" ] && continue
  mkdir -p "$d"; [ "$cond" = real ] && MAN=$REAL || MAN=$HARD
  say "seed$s $cond"
  for sh in 0 1; do
    CUDA_VISIBLE_DEVICES=$sh "$back" $exp/medgemma_probe/generate_trackb_medgemma.py \
      --method dcpo \
      --model "$exp/runs_protocol/v2__dcpo__seed$s/ckpt/global_step_117/actor/huggingface" \
      --manifest "$MAN" --output "$d/pred.shard$sh.jsonl" --repo-root $root \
      --shard $sh --num-shards 2 --device cuda >"$d/gen.shard$sh.log" 2>&1 &
  done; wait
  "$apy" $exp/medgemma_probe/merge_trackb_predictions.py --manifest "$MAN" \
    --outputs "$d/pred.shard0.jsonl" "$d/pred.shard1.jsonl" \
    --output "$d/predictions.jsonl" >"$d/merge.log" 2>&1
  say "seed$s $cond merged"
done; done
"$apy" $exp/medgemma_probe/score_trackb_ccg.py --root "$out" --out "$out/ccg_3seed.json" \
  --n-boot 10000 --seed 20260720 2>&1 | tee -a "$log"
say QWEN_DCPO_CCG_COMPLETE
