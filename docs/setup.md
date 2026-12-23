# Environment setup and code map

## 1. Repository contents

This map covers the main implementation and the analysis scripts included in this release. See [Export checks](../EXPORT_CHECKS.md) for the scope of verification.

| Area | Location |
|---|---|
| DualRead method (PSR / P-State / P-Visual, temperature scaling, log-odds fusion) | [dualread/reader.py](../dualread/reader.py) |
| Shared answer grader and output-contract parser | `experiment/src/data/correct_v2.py`, `experiment/src/data/parser.py` |
| GRPO actor training rewards (RLVR, RLCR, DCPO, VL-Calibration) | `experiment/src/rewards/`, `experiment/configs/` |
| ID + OOD dataset manifest builders (7 datasets) | `experiment/src/data/build_*_manifest*.py`, `experiment/scripts/prepare_vqa_med2019.py`, `experiment/scripts/build_option_visible_mc_diagnostic.py` |
| Counterfactual pairing | `dualread/slake_pairs.py` for ID and `experiment/scripts/build_ood_ccg_manifests.py` |
| Teacher-forced replay / hidden-state extraction | `experiment/scripts/extract_natural_visual_features.py`, `experiment/medgemma_probe/extract_*_features_medgemma.py` |
| Confidence baselines: P(True), self-probing, prompt ensemble, SAPLMA, BICR | `experiment/scripts/{ptrue_eval_v2,eval_prompted_confidence_baselines,fit_saplma_probe,train_eval_bicr_baseline}.py` |
| Metrics: Acc, AUROC, ECE, Brier, Natural / Strict CCG-AUC | `experiment/src/evaluation/metrics.py`, `experiment/src/statistics/`, `experiment/scripts/analyze_*_ccg*.py` |
| Result-table finalizers | `experiment/scripts/{finalize,aggregate}_*.py`, `experiment/scripts/ood_reliability_metrics.py` |
| Unit and parity tests | `experiment/tests/`, `experiment/run_parity_tests.py` |

### Reader implementations

- [dualread/reader.py](../dualread/reader.py) implements the default PSR and PER score. PER uses P-State and P-Visual.
- [experiment/dualread_portable.py](../experiment/dualread_portable.py) supports the older decoder-statistics residual. [dualread/legacy.py](../dualread/legacy.py) sets `include_decoder_stats=True` and checks the pairing of the older reader with the released seed.
- [infer.py](../infer.py), [dualread/fit.py](../dualread/fit.py) and [dualread/replay.py](../dualread/replay.py) use `two_branch` by default. Select `--variant legacy_with_decoder_stats` explicitly. The archived training programs have their own flags, listed in [training.md](training.md#stage-4--fit-dualread).

See the [comparison with the camera-ready paper](reproducibility.md) for run-specific values.

## 2. Install

For [inference with released checkpoints](usage.md), install the root
`requirements.txt` in a fresh environment. It pins Transformers
[4.57.1](https://github.com/huggingface/transformers/releases/tag/v4.57.1),
which fixes an installation issue in [4.57.0](https://pypi.org/project/transformers/4.57.0/).

For training, keep the backend separate from inference and analysis. The paper
used Transformers 4.57.0. The [pinned VL-Calibration checkout](https://github.com/Mr-Loevan/VL-Calibration/blob/d38e15869d3a95d5d0c8fa1627d9745e490685d6/requirements.txt#L18)
requires Transformers at or below 4.57.0, so the backend script keeps that exact
version. An installer may warn that this release was yanked.
Start with the [backend setup](../experiment/backend/README.md) from the repository root.

**a. Backend environment** — verl + vLLM; runs all training, generation and hidden-state
extraction. Python 3.11, torch 2.8.0+cu128, transformers 4.57.0, vLLM 0.11.0, ray 2.56.0,
verl 0.3.3.dev0 (the pinned VL-Calibration fork), attention kernel **SDPA**
(flash-attn is deliberately *not* installed, so the kernel is identical for all methods).

```bash
# Set VLCAL_FORK and VLCAL_FORK_MEDGEMMA as described in experiment/backend/README.md
export DUALREAD_ENV_PREFIX=/path/to/envs/dualread-backend
bash experiment/scripts/backend_build_env.sh
```

**b. Analysis environment** — CPU-only; runs manifest building, probe fitting, metrics,
statistics and result tables.

```bash
python -m pip install -r requirements.txt -r experiment/requirements.txt
```

---

## 3. Configuration

No path is hardcoded. The launchers discover the repository root from their own location
and read everything else from the environment:

| Variable | Meaning |
|---|---|
| `DUALREAD_BACKEND_PYTHON` | interpreter of the verl/vLLM environment (required by GPU launchers) |
| `DUALREAD_MAIN_PYTHON` | interpreter of a transformers-only environment (defaults to `python3`) |
| `DUALREAD_ANALYSIS_PYTHON` | interpreter for metrics and tables (defaults to `python3`) |
| `QWEN_MODEL_PATH` | local Qwen3-VL-2B-Instruct checkpoint |
| `MEDGEMMA_MODEL_PATH` | local MedGemma-1.5-4B checkpoint |
| `VLCAL_FORK` | pinned VL-Calibration verl checkout (Qwen runs) |
| `VLCAL_FORK_MEDGEMMA` | gemma3-aware copy of that fork (MedGemma runs) |
| `DCPO_UPSTREAM` | pinned DCPO checkout; enables the 3 numerical-parity tests |
| `DUALREAD_REPO`, `DUALREAD_EXP` | override the auto-detected roots if the tree is split |

**Always run with `OMP_NUM_THREADS=1`** (plus `MKL_/OPENBLAS_/NUMEXPR_NUM_THREADS=1`).
The launchers set it themselves; set it manually for ad-hoc commands. Every verl launcher
also caps Ray's visible CPUs (`RAY_OVERRIDE_RESOURCES='{"CPU": 48}'`): verl's `ray.init()`
passes no `num_cpus`, so on a many-core host the raylet pre-forks one idle worker per
logical CPU and can exhaust the process limit. This is a pure system knob and does not
touch GRPO numerics.

---

[Training and evaluation](training.md) · [Data](datasets.md)
