#!/usr/bin/env bash
# Offline validation-based checkpoint selection -- ORCHESTRATION ONLY.
# All merge/eval/metrics/selection logic lives in the unit-tested Python module
# src/evaluation/checkpoint_eval.py; this script only sets the environment, schedules
# work across GPUs, tracks state, and writes a ledger. It NEVER globs runs/* -- the set
# of runs is the frozen allowlist manifests/offline_selection_runs.tsv.
#
# Flow (metrics are independent, so no RLVR-first ordering is needed for eval):
#   * up to --max-eval-workers single-GPU evaluators run in parallel;
#   * merges are serialized inside the worker by an flock (shared-disk I/O), so only a
#     few merged models exist at once and each is deleted right after its eval;
#   * once a run's 3 checkpoints AND its same-seed RLVR run are VERIFIED, the frozen
#     selector runs and the tracker is rewritten atomically.
#
# Usage:
#   scripts/offline_select.sh [--dry-run] [--seeds 17,29,43] [--methods rlvr,rlcr,...]
#                             [--resume] [--max-eval-workers 4] [--gpus 4,5,6,7]
#                             [--require-all] [--allow-busy-gpu]
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP="$REPO/experiment"
cd "$EXP"

MANIFEST_RUNS="$EXP/manifests/offline_selection_runs.tsv"
VAL_MANIFEST="$EXP/manifests/slake_validation.jsonl"
FORK="${VLCAL_FORK:-$EXP/third_party/vlcal_protocolv2}"
MERGER="$FORK/scripts/model_merger.py"
# MAIN_PY = greedy-inference env (HFQwen3VLEngine; transformers 4.57), the env used by
# base_infer_worker.  BACK_PY = the verl/backend env that runs the FSDP->HF model_merger.
MAIN_PY="${MAIN_PY:-${DUALREAD_MAIN_PYTHON:-python3}}"
BACK_PY="${BACK_PY:-${DUALREAD_BACKEND_PYTHON:?set DUALREAD_BACKEND_PYTHON or BACK_PY}}"
WORK_ROOT="${WORK_ROOT:-/tmp/offline_select_$$}"
LEDGER="$EXP/reports/overnight/offline_selection_ledger.tsv"
MERGE_LOCK="$WORK_ROOT/merge.lock"
STEPS=(39 78 117)

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
       TOKENIZERS_PARALLELISM=false

DRY=0; RESUME=0; REQUIRE_ALL=0; ALLOW_BUSY=0
SEEDS=""; METHODS=""; GPUS="4,5,6,7"; MAXW=4

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1;;
    --resume) RESUME=1;;
    --require-all) REQUIRE_ALL=1;;
    --allow-busy-gpu) ALLOW_BUSY=1;;
    --seeds) SEEDS="$2"; shift;;
    --methods) METHODS="$2"; shift;;
    --gpus) GPUS="$2"; shift;;
    --max-eval-workers) MAXW="$2"; shift;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
  shift
done

IFS=',' read -ra GPU_ARR <<< "$GPUS"
[ "$MAXW" -gt "${#GPU_ARR[@]}" ] && MAXW="${#GPU_ARR[@]}"
mkdir -p "$WORK_ROOT" "$(dirname "$LEDGER")"

log(){ echo "[$(date +%H:%M:%S)] $*"; }

# Cleanup deletes ONLY the temp dir this script created; never original shards.
cleanup(){
  if [ -n "${WORK_ROOT:-}" ] && [[ "$WORK_ROOT" == /tmp/offline_select_* ]]; then
    rm -rf "$WORK_ROOT"
  fi
}
trap cleanup EXIT INT TERM

# --------------------------------------------------------------------------- #
# Load the frozen allowlist (never globs runs/*).
# --------------------------------------------------------------------------- #
declare -A M_method M_seed M_parser M_prompt M_ref
ALL_RUNS=()
in_csv(){ [ -z "$2" ] && return 0; local IFS=','; for x in $2; do [ "$x" = "$1" ] && return 0; done; return 1; }

while IFS=$'\t' read -r run_id method seed group parser prompt refseed; do
  [[ -z "${run_id:-}" || "$run_id" == \#* ]] && continue
  M_method[$run_id]="$method"; M_seed[$run_id]="$seed"
  M_parser[$run_id]="$parser"; M_prompt[$run_id]="$prompt"; M_ref[$run_id]="$refseed"
  ALL_RUNS+=("$run_id")
done < "$MANIFEST_RUNS"
log "allowlist: ${#ALL_RUNS[@]} runs from $(basename "$MANIFEST_RUNS")"

# Filter targets by --seeds/--methods.
SELECT_RUNS=()
for id in "${ALL_RUNS[@]}"; do
  in_csv "${M_method[$id]}" "$METHODS" || continue
  in_csv "${M_seed[$id]}" "$SEEDS" || continue
  SELECT_RUNS+=("$id")
done

trained(){ # run_id -> 0 if dir + 3 checkpoints (4 shards each) present
  local rd="$EXP/runs/$1" t n
  [ -d "$rd" ] || return 1
  for t in "${STEPS[@]}"; do
    n=$(find "$rd/ckpt/global_step_$t/actor" -maxdepth 1 -name 'model_world_size_*_rank_*.pt' 2>/dev/null | wc -l)
    [ "$n" -eq 4 ] || return 1
  done
  return 0
}
state_of(){ cat "$EXP/runs/$1/offline_eval/step_$2/state" 2>/dev/null || echo "-"; }
all_verified(){ local t s; for t in "${STEPS[@]}"; do s=$(state_of "$1" "$t"); [ "$s" = "VERIFIED" ] || [ "$s" = "CLEANED" ] || return 1; done; return 0; }

# EVAL set = targets + the same-seed RLVR run each target needs for its guard.
declare -A INEVAL
EVAL_RUNS=()
add_eval(){ if [ -z "${INEVAL[$1]:-}" ]; then INEVAL[$1]=1; EVAL_RUNS+=("$1"); fi; }
for id in "${SELECT_RUNS[@]}"; do
  add_eval "$id"
  add_eval "medicalvqa__rlvr__seed${M_seed[$id]}__steps117"
done

# Trained vs not-trained.
TRAINED=(); UNTRAINED=()
for id in "${EVAL_RUNS[@]}"; do
  if trained "$id"; then TRAINED+=("$id"); else UNTRAINED+=("$id"); fi
done
log "targets=${#SELECT_RUNS[@]}  eval-set=${#EVAL_RUNS[@]}  trained=${#TRAINED[@]}  not-trained=${#UNTRAINED[@]}"
if [ "$REQUIRE_ALL" = 1 ] && [ "${#UNTRAINED[@]}" -gt 0 ]; then
  log "ERROR --require-all: not trained: ${UNTRAINED[*]}"; exit 4
fi

# --------------------------------------------------------------------------- #
# Preflight (env / manifest hash / code hash / checkpoints) + GPU-free check.
# --------------------------------------------------------------------------- #
[ -x "$MAIN_PY" ] || { log "ERROR main env python missing: $MAIN_PY"; [ "$DRY" = 1 ] || exit 5; }
[ -x "$BACK_PY" ] || { log "ERROR backend python missing: $BACK_PY"; [ "$DRY" = 1 ] || exit 5; }
[ -f "$MERGER" ] || { log "ERROR merger missing: $MERGER"; [ "$DRY" = 1 ] || exit 5; }

PF_ARGS=(); for id in "${TRAINED[@]}"; do PF_ARGS+=(--run "$id=$EXP/runs/$id"); done
if [ "${#TRAINED[@]}" -gt 0 ]; then
  log "preflight (torch-free: manifest+code+checkpoint hashes)"
  "$MAIN_PY" -m src.evaluation.checkpoint_eval preflight --manifest "$VAL_MANIFEST" "${PF_ARGS[@]}" \
    || { log "PREFLIGHT FAILED"; [ "$DRY" = 1 ] || exit 6; }
fi

log "GPU-free check for {$GPUS}:"
GPU_BUSY=0
for g in "${GPU_ARR[@]}"; do
  apps=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')
  if [ -n "$apps" ]; then GPU_BUSY=1; log "  GPU $g BUSY (pids: $(echo "$apps" | tr '\n' ',' ))"; else log "  GPU $g free"; fi
done
if [ "$GPU_BUSY" = 1 ] && [ "$DRY" = 0 ] && [ "$ALLOW_BUSY" = 0 ]; then
  log "ERROR GPUs busy (external process). Refusing real eval; pass --allow-busy-gpu to override."; exit 7
fi

# --------------------------------------------------------------------------- #
# DRY-RUN: print the plan and exit. No merge, no eval, no metrics.
# --------------------------------------------------------------------------- #
if [ "$DRY" = 1 ]; then
  log "DRY-RUN plan (no validation inference, no metrics):"
  gi=0
  for id in "${TRAINED[@]}"; do
    for t in "${STEPS[@]}"; do
      gpu="${GPU_ARR[$((gi % ${#GPU_ARR[@]}))]}"; gi=$((gi+1))
      echo "  EVAL  $id step $t  gpu=$gpu  parser=${M_parser[$id]}  state=$(state_of "$id" "$t")"
    done
  done
  for id in "${SELECT_RUNS[@]}"; do
    rlvr="medicalvqa__rlvr__seed${M_seed[$id]}__steps117"
    echo "  SELECT $id  method=${M_method[$id]} seed=${M_seed[$id]}  rlvr_ref=$rlvr  trained=$(trained "$id" && echo yes || echo no)"
  done
  [ "${#UNTRAINED[@]}" -gt 0 ] && echo "  NOT-TRAINED (skipped): ${UNTRAINED[*]}"
  log "DRY-RUN done."
  exit 0
fi

# --------------------------------------------------------------------------- #
# Evaluate all trained checkpoints: batches of <=MAXW single-GPU workers.
# --------------------------------------------------------------------------- #
launch_worker(){
  local id="$1" step="$2" gpu="$3"
  local vl=(); [ "${M_parser[$id]}" = "vl_native" ] && vl=(--vl-native)
  local rflag=(--no-resume); [ "$RESUME" = 1 ] && rflag=()
  CUDA_VISIBLE_DEVICES="$gpu" "$MAIN_PY" -m src.evaluation.checkpoint_eval eval-one \
    --run-id "$id" --run-dir "$EXP/runs/$id" --step "$step" --gpu "$gpu" \
    --work-root "$WORK_ROOT" --backend-python "$BACK_PY" --merger-script "$MERGER" \
    --repo-root "$REPO" --manifest "$VAL_MANIFEST" --merge-lock "$MERGE_LOCK" \
    --prompt "$EXP/${M_prompt[$id]}" "${vl[@]}" "${rflag[@]}" \
    >> "$WORK_ROOT/log_${id}_step${step}.log" 2>&1
}

ITEMS=()
for id in "${TRAINED[@]}"; do for t in "${STEPS[@]}"; do ITEMS+=("$id:$t"); done; done
log "evaluating ${#ITEMS[@]} checkpoints, <=$MAXW parallel on GPUs {$GPUS}"
i=0
while [ "$i" -lt "${#ITEMS[@]}" ]; do
  PIDS=(); gi=0
  for ((w=0; w<MAXW && i<${#ITEMS[@]}; w++)); do
    it="${ITEMS[$i]}"; id="${it%:*}"; step="${it#*:}"; gpu="${GPU_ARR[$((gi % ${#GPU_ARR[@]}))]}"
    log "  -> $id step $step on GPU $gpu"
    launch_worker "$id" "$step" "$gpu" & PIDS+=($!)
    gi=$((gi+1)); i=$((i+1))
  done
  for p in "${PIDS[@]}"; do wait "$p" || log "  worker pid $p exited non-zero (see logs / state=FAILED)"; done
done

# --------------------------------------------------------------------------- #
# Select per target run once its 3 + same-seed RLVR are VERIFIED. Ledger.
# --------------------------------------------------------------------------- #
[ -f "$LEDGER" ] || printf 'ts\trun_id\tmethod\tseed\tstates\tselected_step\tguard_failed\tdecisive\trlvr_ref\tselection_sha\tnote\n' > "$LEDGER"

for id in "${SELECT_RUNS[@]}"; do
  trained "$id" || { printf '%s\t%s\t%s\t%s\t%s\t-\t-\t-\t-\t-\t%s\n' "$(date +%FT%T)" "$id" "${M_method[$id]}" "${M_seed[$id]}" "not_trained" "NOT_TRAINED" >> "$LEDGER"; continue; }
  states="$(for t in "${STEPS[@]}"; do printf '%s=%s ' "$t" "$(state_of "$id" "$t")"; done)"
  rlvr="medicalvqa__rlvr__seed${M_seed[$id]}__steps117"
  if all_verified "$id" && all_verified "$rlvr"; then
    if "$MAIN_PY" -m src.evaluation.checkpoint_eval select-run --run-id "$id" \
         --run-dir "$EXP/runs/$id" --rlvr-run-dir "$EXP/runs/$rlvr" \
         --method "${M_method[$id]}" --seed "${M_seed[$id]}" > "$WORK_ROOT/sel_${id}.json" 2>>"$WORK_ROOT/log_select.log"; then
      sj="$EXP/runs/$id/checkpoint_selection.json"
      ss=$(python3 -c "import json;print(json.load(open('$sj'))['selected_step'])" 2>/dev/null || echo '?')
      gf=$(python3 -c "import json;print(json.load(open('$sj'))['accuracy_guard_failed'])" 2>/dev/null || echo '?')
      dc=$(python3 -c "import json;print(json.load(open('$sj'))['decisive_criterion'])" 2>/dev/null || echo '?')
      sha=$(sha256sum "$sj" 2>/dev/null | cut -c1-12)
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tOK\n' "$(date +%FT%T)" "$id" "${M_method[$id]}" "${M_seed[$id]}" "$states" "$ss" "$gf" "$dc" "$rlvr" "$sha" >> "$LEDGER"
      log "SELECTED $id -> step $ss (guard_failed=$gf, $dc)"
    else
      printf '%s\t%s\t%s\t%s\t%s\t-\t-\t-\t%s\t-\tSELECT_ERROR\n' "$(date +%FT%T)" "$id" "${M_method[$id]}" "${M_seed[$id]}" "$states" "$rlvr" >> "$LEDGER"
      log "SELECT ERROR $id (see log_select.log); authoritative selection NOT written"
    fi
  else
    printf '%s\t%s\t%s\t%s\t%s\t-\t-\t-\t%s\t-\tINCOMPLETE\n' "$(date +%FT%T)" "$id" "${M_method[$id]}" "${M_seed[$id]}" "$states" "$rlvr" >> "$LEDGER"
    log "INCOMPLETE $id (candidates or RLVR ref not all VERIFIED); no selection written"
  fi
done

log "done. ledger -> $LEDGER"
