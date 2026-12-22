#!/usr/bin/env bash
# Qwen RLCR verbalized-token CCG, three seeds, through the shared Track-B harness.
# Waits for GPU 0/1 so it cannot collide with the prompted-CCG job.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; exp=$root/experiment
py="${DUALREAD_BACKEND_PYTHON:?set DUALREAD_BACKEND_PYTHON to the verl/vLLM env python}"
apy="${DUALREAD_ANALYSIS_PYTHON:-python3}"
out=$exp/artifacts/natural_visual_verifier/qwen_rlcr_ccg_v1
log=$out/run.log; mkdir -p "$out"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
say(){ printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$log"; }
busy(){ nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader,nounits | awk 'NF&&$1~/^[0-9]+$/{f=1}END{exit !f}'; }
st=0; while (( st < 2 )); do if busy 0 || busy 1; then st=0; else st=$((st+1)); fi; sleep 30; done
say "GPU 0-1 idle; generating Qwen RLCR CCG predictions"
REAL=$exp/medgemma_probe/trackb_eval/ccg/real_manifest_442.jsonl
HARD=$exp/medgemma_probe/grounding_pilot/qwen_seed43/slake_test_hardneg_hashcorrected.jsonl
act(){ case "$1" in
  43) echo "$exp/runs_protocol/v2__rlcr__seed43/ckpt/global_step_117/actor/huggingface";;
  17) echo "$exp/runs_protocol/v2__rlcr__seed17__fourgpu_confirm1/ckpt/global_step_117/actor/huggingface";;
  29) echo "$exp/runs_protocol/v2__rlcr__seed29__fourgpu_confirm1/ckpt/global_step_117/actor/huggingface";; esac }
for s in 43 17 29; do for cond in real hardneg; do
  d=$out/seed$s/$cond; [ -s "$d/predictions.jsonl" ] && continue
  mkdir -p "$d"; [ "$cond" = real ] && MAN=$REAL || MAN=$HARD
  say "seed$s $cond"
  for sh in 0 1; do
    CUDA_VISIBLE_DEVICES=$sh $py $exp/medgemma_probe/generate_trackb_medgemma.py \
      --method rlcr --model "$(act $s)" --manifest "$MAN" \
      --output "$d/pred.shard$sh.jsonl" --repo-root $root \
      --shard $sh --num-shards 2 --device cuda >"$d/gen.shard$sh.log" 2>&1 &
  done; wait
  $apy $exp/medgemma_probe/merge_trackb_predictions.py --manifest "$MAN" \
    --outputs "$d/pred.shard0.jsonl" "$d/pred.shard1.jsonl" \
    --output "$d/predictions.jsonl" >"$d/merge.log" 2>&1
  say "seed$s $cond merged"
done; done
$apy $exp/medgemma_probe/score_trackb_ccg.py --root "$out" --out "$out/ccg_3seed.json" \
  --n-boot 10000 --seed 20260720 2>&1 | tee -a "$log"
say QWEN_RLCR_CCG_COMPLETE
