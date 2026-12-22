# Training and evaluation

## Checkpoints and cached features

Start with the [Figure 4 and Table 3 comparison](reproducibility.md). The default reader implements the paper's two-branch definition. The earlier reader uses a decoder-statistics residual. The paper values are preserved in both CSV files alongside the evaluation records. The following commands run from the repository root.

| Task | Command or entry point | Input |
|---|---|---|
| Check the displayed values and aggregate arithmetic | `python docs/check_report.py` | Both CSV files under `docs/` |
| Recompute per-question confidence with fixed features | `python -m dualread.replay` | Matching feature caches and seed folder |
| Generate answers and compute confidence | `python infer.py` | Complete actor, reader, image and question |

The model repositories group two readers with each step-117 actor. The seed-level `reader.json` declares `variant=two_branch`. Its `format=dualread-v1` identifies the file schema. The optional [loader](../dualread/legacy.py) checks the earlier reader against the seed-level weights and actor configuration. Use the model repository's `SHA256SUMS` to verify every actor shard before running.

For the earlier reader, the language-model head maps the state immediately **before** each answer token to next-token logits. The ten values in the stored order are mean and minimum selected-token log probability, mean and maximum entropy, mean and minimum top-two logit margin, three token counts (answer, reasoning and generated prefix), and answer-format validity. The fitted residual precedes the visual residual. The default scorer skips these statistics entirely. Both versions use the same actor and prompt reader within a released seed.

### Replay on a fixed split

Feature caches are local research inputs. Build them using the extractors in this repository. For Qwen, use the answer/visual cache from [extract_natural_visual_features.py](../experiment/scripts/extract_natural_visual_features.py) and the real-image prompt states (`h_real`) from [extract_bicr_prompt_features.py](../experiment/scripts/extract_bicr_prompt_features.py). For MedGemma, [extract_dualread_features_medgemma.py](../experiment/medgemma_probe/extract_dualread_features_medgemma.py) writes both into the same cache. Point each variable to the split directory containing `shard*/chunk*.npz`. Use the same actor, seed, questions and image condition throughout. The loader aligns the Qwen caches by unique QA key.

```bash
for variant in two_branch legacy_with_decoder_stats
do
  python -m dualread.replay --checkpoint weights/qwen --seed 43 --variant "$variant" \
    --features "$QWEN_ANSWER" --prompt-features "$QWEN_PROMPT" --scores "qwen-$variant.jsonl"
  python -m dualread.replay --checkpoint weights/medgemma --seed 43 --variant "$variant" \
    --features "$MEDGEMMA_FEATURES" --scores "medgemma-$variant.jsonl"
done
```

Use a fresh output filename per split, seed and variant. For Figure 4 evaluate the original and replacement splits separately with seed 43. Match the QA keys in [figure4.csv](figure4.csv) to the per-item `dualread` scores. For Table 3 use SLAKE-test and VQA-RAD with seeds 17, 29 and 43. Average each metric across seeds and take its sample standard deviation. The two sets of archived results are in [table3.csv](table3.csv).

The original Qwen cache obtains the last prompt state in a separate prompt-only pass. The online command reads the same causal position in the replay of the generated prefix. MedGemma uses a single replay for the two states. Feature storage precision, batching, hardware and generated text can all affect fresh scores. See [export checks](../EXPORT_CHECKS.md) for the frozen-feature and generation tests.

## Training workflow

This guide maps the main results to the original experiment scripts. Several commands use site-specific paths and cached intermediate results. Read [`datasets.md`](datasets.md) first and construct the manifests
before Stage 1. This guide follows the main-table workflow described in the
[experiment map](setup.md#1-repository-contents).

Unless specified, each command assumes `OMP_NUM_THREADS=1` and is run from `experiment/`. See each script for its input schema, defaults and required options. Site-specific values come from the environment variables listed in
the [environment guide](setup.md#3-configuration).

Total compute for the main table: **one node with 8×H200 (141 GB each)**, Ubuntu 22.04.5,
PyTorch 2.8.0 / CUDA 12.8. Actor training dominates: 2 backbones × 4 policy methods ×
3 seeds. Generation and extraction require an accelerator. Use CPU for aggregation.

---

## Stage 0 — Manifests

See [`datasets.md`](datasets.md). Produces `manifests/*.jsonl` for SLAKE train/validation/test and
the six OOD domains, plus the CCG hard-negative pairings.

For inference from the published actors, start in the [quick start](../README.md#quick-start).
Research commands below use the pinned external training checkout. Arguments containing
ellipses or angle brackets are templates for site-specific inputs.

### Build the GRPO schedule

With the three SLAKE manifests in `experiment/manifests/`, run the following from `experiment/`.
Point `QWEN_MODEL_PATH` at the Qwen3-VL tokenizer and processor. All actors share this schedule.

```bash
python scripts/build_pair_manifest.py --model "$QWEN_MODEL_PATH"
python scripts/build_schedule.py
sha256sum -c backend/schedules.sha256
python scripts/prepare_verl.py
for seed in 17 29 43
do
    python scripts/build_v2_train_jsonl.py --seed "$seed"
done
```

The checksums apply to the original ordered SLAKE manifests. The literal string `protocol_v2` enters the hash for epoch shuffling and rollout seeds.

Each schedule contains 14,757 training appearances and 219 zero-weight padding slots,
giving 117 batches of 128. The training pairs enforce shared batch order across methods.
They serve a different purpose from the counterfactual pairs in Stage 6.

## Stage 1 — Train the actors

Four policy methods per backbone, three seeds each (**17 / 29 / 43**). The frozen shared
training configuration lives in `configs/shared.yaml` and is not per-method: full-parameter
tuning including the vision tower, BF16, AdamW at lr `1e-6`, constant LR with 5% warmup,
grad-norm 1.0, GRPO group size `G=8`, rollout temperature 1.0 / top-p 1.0, max prompt 4096
/ completion 256, prompt batch 128, **three passes** over the frozen train manifest.

```bash
# Qwen3-VL-2B-Instruct
export QWEN_MODEL_PATH=/path/to/Qwen3-VL-2B-Instruct
export DUALREAD_BACKEND_PYTHON=/path/to/envs/dualread-backend/bin/python
# VLCAL_FORK points to the checkout with experiment/backend/qwen.patch

bash scripts/run_method_v2.sh rlvr 43              # pass 1 as the third argument for a smoke test
bash scripts/run_method_v2.sh rlcr 43
# ... x {rlvr, rlcr} x {17, 29, 43}

# MedGemma-1.5-4B (isolated gemma3-aware fork copy)
export MEDGEMMA_MODEL_PATH=/path/to/MedGemma-1.5-4B
# VLCAL_FORK_MEDGEMMA points to the checkout with experiment/backend/medgemma.patch
GPU_IDS=0,1 bash medgemma_probe/run_grpo_medgemma.sh smoke
GPU_IDS=0,1 MAX_STEPS=117 SAVE_FREQ=39 SEED=43 RUN_ID_OVERRIDE=medgemma_rlvr_seed43 \
    bash medgemma_probe/run_grpo_medgemma.sh aligned
```

DCPO and VL-Calibration keep their own constitutive optimizer settings (clip 0.2/0.28 and
KL 1e-3; KL 1e-4 respectively) — see `configs/dcpo.yaml`, `configs/vl_calibration.yaml`.
Track-B generation and reliability for MedGemma run through
`medgemma_probe/{generate_trackb_medgemma,merge_trackb_predictions,eval_trackb_reliability}.py`.

System knobs (micro-batch, offload, vLLM memory fraction) may be changed for OOM, but never
per-method to chase a result, and never the global batch, `G`, exposure, lr, or update count.

## Stage 2 — Identify the frozen actor

The published RLVR actors for both backbones use step 117. Use the matching
reader and actor from the same seed. Keep validation checkpoint-selection
experiments separate. Never select a checkpoint using test or OOD performance.

## Stage 3 — Greedy answers + one teacher-forced replay

The frozen actor first produces one greedy completion from the ordinary medical-VQA prompt.
The exact generated prefix through `</answer>` is then replayed **once** to collect the
final-layer states DualRead reads. No gold label, pair graph, counterfactual prefix, or
confidence token enters a feature; gold is read only afterwards, to record the binary
correctness target.

```bash
python3 scripts/extract_natural_visual_features.py \
    --model /path/to/merged_selected_hf --manifest manifests/slake_test.jsonl \
    --repo-root .. --out-root artifacts/natural_visual_verifier/<tag> \
    --attention-temperature 0.1 --device cuda:0 --num-shards 2 --shard 0

# sharded convenience wrapper (modes: natural | prompt | sc)
bash scripts/run_fourgpu_posttrain_shard.sh natural 43 <RUN_ID> 0 0 <TAG>

# MedGemma
bash medgemma_probe/run_dualread_medgemma_feature_shard.sh ...
```

`--attention-temperature 0.1` is the paper's cosine-pooling temperature `kappa`, fixed
across all experiments.

## Stage 4 — Fit DualRead

Fitting and temperature scaling use **image-disjoint partitions of SLAKE-train only** (one
image in five is held out for calibration, by a deterministic salted hash of the image id).
Nothing from test or OOD enters any selection.

- **PSR** — MLP with two hidden layers (256, 128) on the prompt-final state, class-weighted
  BCE, early stopping. Optimized independently, then frozen while PER is fitted.
- **PER** — `f_state` (linear on the answer-closing state) is fitted first and frozen; then
  `f_visual` learns the residual over the visual interaction block
  `[h_global ; h_evid ; h_ans ⊙ h_evid ; abs(h_ans − h_evid)]`. Both are full-batch and
  deterministic: 1,000 steps, lr `1e-3`, BCE with ℓ2. The default PER excludes decoder likelihood and entropy.
- **Fusion** — each branch gets its own scalar temperature (BCE-minimizing), then an
  equal-weight mean in log-odds space. No parameter is learned at fusion time.

The [fitting command](usage.md#fit-a-new-reader) performs extraction and
fitting in a single workflow for a fresh actor. For existing cached experiments use
`scripts/train_eval_natural_visual_verifier.py --no-decoder-stats` for Qwen PER and
`medgemma_probe/fit_eval_dualread_medgemma.py --no-decoder-stats` for MedGemma.
For either cached training script, replace `--no-decoder-stats` with `--with-decoder-stats` and use a separate output directory to fit the earlier recipe. For a fresh actor, the command `python -m dualread.fit --variant legacy_with_decoder_stats` with the [other required arguments](usage.md#fit-a-new-reader) fits both versions in one pass over the images. In the standalone API, unpack `reader, report =
DualRead.fit(features, labels, image_ids)`, then call `reader.predict(features)["dualread"]`.

## Stage 5 — Confidence baselines

Every one of these reads the **same** frozen RLVR actor and its same greedy answers, so
they share its accuracy exactly and differ only in the confidence they assign.

| Baseline | Command |
|---|---|
| RLVR verbalized token | already in the Stage-3 prediction files |
| P(True) (Kadavath-style first-token `P(Yes)`) | `scripts/ptrue_eval_v2.py --seed 43 --gpu 0` |
| Self-probing + prompt ensemble (4 paraphrases) | `scripts/eval_prompted_confidence_baselines.py --answers ... --manifest ... --model ...` |
| SAPLMA (256-128-64 MLP on a mid-layer state) | `scripts/fit_saplma_probe.py --eval-splits ...` |
| BICR (blind-image contrastive ranking) | `scripts/extract_bicr_prompt_features.py` → `scripts/train_eval_bicr_baseline.py --arm ...` |

SAPLMA and BICR use this paper's shared fitting protocol — the same image-disjoint
SLAKE-train partition, the same epoch-selection rule, one calibration-only scalar
temperature — so their rows are comparable rather than merely reported.

## Stage 6 — Counterfactual Confidence Grounding

Follow [datasets.md](datasets.md#4-hard-negative-pairs-for-ccg-auc) to freeze the ID and OOD
pairings before prediction. Use `python infer.py --pairs` from the repository root, one
actor seed and one domain at a time. The benchmark uses a distinct real donor
with a different canonical gold. SLAKE additionally matches modality and uses
the original seeded selection. OOD uses CLIP-nearest candidates. There are no
counterfactual pairs for the three multiple-choice datasets.

To score stored predictions, supply one JSON object per line to `python -m dualread.ccg` from the repository root.
Required fields are `source_id`, `donor_id`, `answer_real`, `answer_hn`,
`z_real`, `z_hn`, `c_real` and `c_hn`. Use each image's own reference to derive
its correctness indicator. Include `answer_type` to preserve closed-answer
normalization. The optional baseline scores must use the same actor outputs.
Within a seed average the per-domain scores equally, then average across
seeds. OOD3 is descriptive.

## Stage 7 — Tables and figures

| Main-table element | Producer |
|---|---|
| **Table 1**, SLAKE (ID) columns — Acc / AUROC / Natural + Strict CCG-AUC | `scripts/finalize_qwen_fourgpu_submission_tables.py`, `scripts/finalize_medgemma_multiseed.py`, `scripts/compare_locked_reliability_systems.py` |
| **Table 1**, O.O.D. Averaged columns — six-domain macro average | `scripts/aggregate_ood6_reliability.py --write-merged-table --require-complete`, over `scripts/ood_reliability_metrics.py` |
| **Table 1**, OOD CCG columns | `scripts/analyze_ood_ccg_full_roster.py`, `scripts/aggregate_ood3_ccg.py`, `scripts/aggregate_ptrue_ccg.py` |
| Acc / AUROC / ECE / Brier definitions; image-cluster and paired bootstrap | `src/evaluation/metrics.py`, `src/statistics/` |

`scripts/ood_reliability_metrics.py` owns the frozen OOD dataset registry, the prediction
and feature loaders, and the per-domain Acc / AUROC / ECE-15 computation; both
`aggregate_ood6_reliability.py` and `analyze_ood_ccg.py` import it, so it is the single
definition of which files each domain is read from and how they are graded.

`aggregate_ood6_reliability.py` is the single source of truth for the OOD Acc. and AUROC
cells. Its aggregation order is deliberate and should not be rearranged: one metric per
domain per actor seed → unweighted macro average over the six domains within that seed →
mean and sample standard deviation over seeds 43/17/29. Base is the frozen zero-shot actor
and uses seed 43 only, with no standard deviation.


## Other analyses

Run analysis scripts from `experiment/`. Their named run directories
refer to the original experiment layout. The corresponding functions
specify the required prediction and feature files. Supply your own
regenerated artifacts. Research scripts can also read historical model
variants, so check the selected run before interpreting any output.

| Analysis | Entry points |
|---|---|
| Table 1, SLAKE Natural and Strict CCG | `scripts/analyze_all_baseline_ccg_controls.py`, especially `current_dualread_maps`. For individual exported checkpoints see `../dualread/ccg.py`. |
| Table 2, components | `DualRead.predict` in `../dualread/reader.py` exposes the branch probabilities. Check the split for each column. |
| Table 3, sampling | `scripts/base_infer_worker.py --mode sampled --n 8` for Qwen and `medgemma_probe/sample_self_consistency_medgemma.py` for MedGemma. |
| Table 3, scoring | `scripts/finalize_sc_compute_pareto.py`, `medgemma_probe/eval_sc_pareto_medgemma.py`, `scripts/eval_semantic_entropy_family.py` and `scripts/compare_locked_reliability_systems.py`. |
| Reliability diagrams | `scripts/plot_submission_reliability_diagrams.py` and `scripts/plot_medgemma_reliability_diagrams.py`. Inspect the input registry for each series. |

### Replay timing

Run the following from the **repository root** on a dedicated CUDA device.
Build SLAKE test and validation manifests first. Use the matching seed-43
checkpoint and processor in each case.

```bash
python -m dualread.benchmark --checkpoint weights/qwen
python -m dualread.benchmark --checkpoint weights/medgemma
```

The release adapts the original timing loop to the exported reader.
After five validation warm-ups it measures 200 test items drawn with
seed 20261027. Overhead is the mean time for replay, pooling and scoring
divided by mean greedy generation time, expressed as a percentage.
Image preprocessing is excluded. The paper reports H200 timings.
