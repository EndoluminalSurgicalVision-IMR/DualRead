#!/usr/bin/env bash
# Self-probing and prompt-ensemble on the frozen CCG manifest, both conditions.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; exp=$root/experiment
py="${DUALREAD_BACKEND_PYTHON:?set DUALREAD_BACKEND_PYTHON to the verl/vLLM env python}"
out=$exp/artifacts/natural_visual_verifier/prompted_ccg_v1
log=$out/run.log; mkdir -p "$out"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
say(){ printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$log"; }
REAL=$exp/medgemma_probe/trackb_eval/ccg/real_manifest_442.jsonl
HARD=$exp/medgemma_probe/grounding_pilot/qwen_seed43/slake_test_hardneg_hashcorrected.jsonl
act(){ case "$1/$2" in
  qwen/43) echo "$exp/runs_protocol/v2__rlvr__seed43/ckpt/global_step_117/actor/huggingface";;
  qwen/17) echo "$exp/runs_protocol/v2__rlvr__seed17__fourgpu_confirm1/ckpt/global_step_117/actor/huggingface";;
  qwen/29) echo "$exp/runs_protocol/v2__rlvr__seed29__fourgpu_confirm1/ckpt/global_step_117/actor/huggingface";;
  medgemma/43) echo "$exp/medgemma_probe/runs/medgemma_rlvr_seed43_2gpu/ckpt/global_step_117/actor/huggingface";;
  medgemma/17) echo "$exp/medgemma_probe/runs/medgemma_rlvr_seed17_2gpu_prospective1/ckpt/global_step_117/actor/huggingface";;
  medgemma/29) echo "$exp/medgemma_probe/runs/medgemma_rlvr_seed29_2gpu_prospective1/ckpt/global_step_117/actor/huggingface";; esac }
ans(){ case "$1" in
  qwen) echo "$exp/artifacts/natural_visual_verifier/qwen_hardneg_ccg_fourgpu_3seed_v1/seed$2_$3.jsonl";;
  *)    if [ "$3" = real ]; then echo "$exp/medgemma_probe/grounding_hardneg/medgemma_exact2gpu_3seed_v1/seed$2/real_predictions.jsonl";
        else echo "$exp/medgemma_probe/grounding_hardneg/medgemma_exact2gpu_3seed_v1/seed$2/hardneg_predictions.jsonl"; fi;; esac }
for bb in qwen medgemma; do for s in 43 17 29; do for cond in real hardneg; do
  d=$out/$bb/seed$s/$cond; [ -s "$d/predictions.jsonl" ] && { say "$bb/$s/$cond skip"; continue; }
  mkdir -p "$d"; [ "$cond" = real ] && MAN=$REAL || MAN=$HARD
  say "$bb seed$s $cond"
  for sh in 0 1; do
    CUDA_VISIBLE_DEVICES=$sh $py $exp/scripts/eval_prompted_confidence_baselines.py \
      --model "$(act $bb $s)" --answers "$(ans $bb $s $cond)" --manifest "$MAN" \
      --repo-root $root --output "$d/shard$sh.jsonl" --shard $sh --num-shards 2 --device cuda \
      >"$d/shard$sh.log" 2>&1 &
  done; wait
  cat "$d/shard0.jsonl" "$d/shard1.jsonl" > "$d/predictions.jsonl"
  say "$bb seed$s $cond merged ($(wc -l < "$d/predictions.jsonl"))"
done; done; done
say ALL_PROMPTED_CCG_COMPLETE
