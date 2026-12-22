# Third-party code, models and data

The [training patches](../experiment/backend/README.md) contain changes to VL-Calibration and surrounding upstream code. The remaining comparison methods use a shared training backbone.

## 1. Training backbone

| Upstream | License | Pinned commit | Role |
|---|---|---|---|
| `Mr-Loevan/VL-Calibration` (a fork of `volcengine/verl`) | Apache-2.0 | `d38e15869d3a95d5d0c8fa1627d9745e490685d6` | The shared VLM-RL backbone: Qwen3-VL support, FSDP, vLLM rollout, its `scripts/model_merger.py`. Also the source of the native dual-confidence / vision-KL / token-shaping mechanism used for the VL-Calibration baseline. |

Follow [backend/README.md](../experiment/backend/README.md) to prepare the two upstream checkouts. The patches include the algorithm module repair and the backbone-specific changes.

## 2. Baseline method sources

We read these to port each method's reward and mechanism, then verified our port
numerically against the upstream file in the `official-parity` environment. Only the
reward/advantage definitions, dataset schema and corruption builder were ported — never
upstream training scripts, models, optimizers or data.

| Upstream | License | Pinned commit | What we ported |
|---|---|---|---|
| `icip-cas/DCPO` (verl-derived) | Apache-2.0 | `86922424927f8b0e01251e896f61d3c99d246969` | Calibration-DCPO: segmented accuracy/confidence credit, hybrid group target. Reimplemented in `experiment/src/rewards/dcpo.py`; `experiment/tests/test_dcpo_parity.py` checks our `_grpo_normalize` and `compute_confidence_outcome_advantage` against the upstream file to 1e-6 (set `DCPO_UPSTREAM` to enable). |
| `damanimehul/RLCR` | MIT (© 2025 damanimehul) | `be2624b1753d738b9552df4dd6d50ac33b3668ee` | Reward-definition reference only, for the Brier/accuracy reward and format logic. Upstream is TRL-based and is **not** used for any training here. Reimplemented in `experiment/src/rewards/rlcr.py`. |
| `Stellaris167/RAC` | Apache-2.0 | `bbf4bcca4d8fbb304d8e5987bdec21ab13742c70` | Within-prompt ranking reward, clean–corrupted pair reward, corruption builder. Present as `experiment/src/rewards/rac_adapted.py` for reward-dispatcher compatibility; it is outside the reported configuration (see the README's reconstruction and compatibility notes). RAC upstream pins vLLM 0.17.0, so its runtime was not used. |

> **Naming caution.** `icip-cas/DCPO` (confidence calibration) is a different project from
> `lime-RL/DCPO` (Dynamic Clipping). Only the former is the baseline here. Do not fill the
> DCPO row with Dynamic-Clipping results.

## 3. Models

Third-party checkpoints, obtained under their own licenses and never redistributed here:

- **Qwen3-VL-2B-Instruct** — Qwen Team, 2025. Set `QWEN_MODEL_PATH`.
- **MedGemma-1.5-4B** — Sellergren et al., 2026; subject to the Health AI Developer
  Foundations terms of use. Set `MEDGEMMA_MODEL_PATH`.
- **OpenAI CLIP ViT-L/14** — used frozen, for hard-negative image selection only.

## 4. Data

SLAKE, VQA-RAD, PathVQA, PMC-VQA, OmniMedVQA, ReXVQA (over ReXGradient-160K) and
VQA-Med 2019 are redistributed by their own authors under their own terms. **No dataset
content — including derived manifests, which embed questions, gold answers and image
paths — is included in this repository.** See [`datasets.md`](datasets.md) for sources and for the
builders that regenerate every manifest.

## 5. Our code

Everything else in this repository is released under the Apache License 2.0; see
[`LICENSE`](../LICENSE).
