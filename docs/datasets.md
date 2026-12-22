# Datasets

No dataset is redistributed here. Each is obtained from its own authors under its own
terms and then converted into this repository's frozen manifest contract by a builder in
this tree. Only the manifest builders and the sampling rules are ours.

## 1. Roster

| Role | Dataset | Items used | Source |
|---|---|---|---|
| Train / val / **ID test** | SLAKE (English) | train ≈4,919 · validation · **test 1,061** | Liu et al., ISBI 2021 |
| OOD 1 | VQA-RAD | 600 (frozen subset) | Lau et al., Scientific Data 2018 |
| OOD 2 | PathVQA | 1,000 | He et al., 2020 |
| OOD 3 | PMC-VQA | 1,000 | Zhang et al., Communications Medicine 2024 |
| OOD 4 | OmniMedVQA | 920 | Hu et al., CVPR 2024 |
| OOD 5 | ReXVQA (over ReXGradient-160K) | 1,000 | Pal et al., PSB 2026 |
| OOD 6 | VQA-Med 2019 (closed-answer subset) | 64 of 496 test rows | Ben Abacha et al., CLEF 2019 |

OOD total: **4,584**. OOD6 macro-averages Acc. and AUROC over the six domains, so
the larger sets cannot dominate. No OOD example is used to fit an actor, a confidence
reader, or a calibration temperature.

## 1b. Where to obtain each resource

Every item below is a **third-party** public resource released by its own authors — none is
this paper's own code or data, and none is redistributed here. Obtain each from its official
release and comply with its licence.

| Resource | Official release |
|---|---|
| SLAKE | Liu et al., *SLAKE: A Semantically-Labeled Knowledge-Enhanced Dataset for Medical VQA*, ISBI 2021 — official English splits from the dataset authors |
| VQA-RAD | Lau et al., *A dataset of clinically generated visual questions and answers about radiology images*, Scientific Data 5:180251, 2018 |
| PathVQA | He et al., *PathVQA: 30000+ Questions for Medical Visual Question Answering*, arXiv:2003.10286 |
| PMC-VQA | Zhang et al., *Development of a large-scale medical visual question-answering dataset*, Communications Medicine 4:277, 2024 — released under **CC BY-SA**; use `test_clean.csv` |
| OmniMedVQA | Hu et al., CVPR 2024 — `arxiv.org/abs/2402.09181`; **open-access subset only** (the restricted split needs separate credentials and is not used) |
| ReXVQA / ReXGradient-160K | Pal et al., PSB 2026, over `huggingface.co/datasets/rajpurkarlab/ReXGradient-160K` |
| VQA-Med 2019 | Ben Abacha et al., CLEF 2019; we consumed the mirror `huggingface.co/datasets/simwit/vqa-med-2019` |
| Qwen3-VL-2B-Instruct | `huggingface.co/Qwen/Qwen3-VL-2B-Instruct` |
| MedGemma-1.5-4B | Sellergren et al., 2026 (`arxiv.org/abs/2604.05081`); obtain from the official MedGemma release, subject to the Health AI Developer Foundations terms |
| CLIP ViT-L/14 (hard-negative selection) | `huggingface.co/openai/clip-vit-large-patch14` |
| verl backbone | see [`third-party.md`](third-party.md) for the pinned commit |

**Why none of this ships in the archive.** Beyond our simply lacking redistribution rights,
some licences forbid it outright: the ReXGradient-160K agreement states the user "will not,
and will not permit any third party to ... disclose, distribute, release, sublicense ... or
otherwise grant access to the Data to any third party." Our derived manifests would also
carry dataset content, since they embed questions, gold answers and image paths. The
builders below regenerate every manifest from your own copy of each dataset.

## 2. Expected on-disk layout

Place (or symlink) the downloaded data under `data/`. Paths are relative to the repository
root, and every manifest stores an image SHA-256 so drift is detected rather than silently
tolerated.

```
data/
  SLAKE/images/<image_id>/source.jpg
  SLAKE/slake_splits/{train,validate,test}.json      # official English splits
  VQA-RAD/"VQA_RAD Dataset Public.json"
  VQA-RAD/images/
  PathVQA/                                           # official test split
  PMC-VQA/test_clean.csv  + images/
  OmniMedVQA/                                        # open-access subset only
  ReXVQA/  + ReXGradient-160K studies
  VQA-Med-2019/                                      # HF parquet mirror
```

## 3. Build the manifests

```bash
export OMP_NUM_THREADS=1
cd experiment

# ID: SLAKE train / validation / test (n=1061) + the frozen VQA-RAD OOD subset (n=600)
python3 -m src.data.build_manifests \
    --repo-root .. --out-dir manifests \
    --slake-train-json    /path/to/slake_splits/train.json \
    --slake-validate-json /path/to/slake_splits/validate.json \
    --slake-test-json     /path/to/slake_splits/test.json \
    --vqarad-json "../data/VQA-RAD/VQA_RAD Dataset Public.json"

# OOD. Build the three option-visible manifests from their corresponding sources.
python3 -m src.data.build_pathvqa_manifest --n 1000 --max-per-image 2 --out manifests/pathvqa_1000.jsonl
python3 -m src.data.build_pmcvqa_open_manifest
python3 -m src.data.build_omnimedvqa_manifest --sampling natural --n 1000 --out manifests/omnimedvqa_natural_1000.jsonl
python3 -m src.data.build_rexvqa_manifest --n 1000 --out manifests/rexvqa_1000_rgb8.jsonl
build_options() {
  python3 scripts/build_option_visible_mc_diagnostic.py --dataset "$1" --input "manifests/$2.jsonl" \
    --factual-out "manifests/$3.jsonl" --shuffled-out "manifests/${3}_shuffled.jsonl" \
    --audit-out "manifests/$3.audit.json"
}
build_options PMC-VQA pmcvqa_open_1000_scoring pmcvqa_mc_text_1000
build_options OmniMedVQA omnimedvqa_natural_1000 omnimedvqa_mc_text_920
build_options ReXVQA rexvqa_1000_rgb8 rexvqa_mc_text_1000
python3 scripts/prepare_vqa_med2019.py --help
```

Use the dataset paths required by the individual builders. For VQA-Med 2019 select the
64 closed questions from the deduplicated 496-row test manifest. The benchmark uses
only factual options in the three multiple-choice domains. OmniMedVQA retains the
920 four-option items from the 1,000 sampled questions. ReXGradient requires the
8-bit image cache specified by the ReXVQA builder.

## 4. Hard-negative pairs for CCG-AUC

The pairing rules require the same normalized question and answer type, a different
image and a different canonical gold answer. Freeze pairings before scoring.
Only SLAKE requires a modality match. Its original draw is represented by zero-based
candidate ranks in `dualread/slake_draw.json`. No images, text, file paths or gold answers
are stored there. A digest of the sorted candidate pools prevents applying the ranks
to a different split. For a new diagnostic draw, use `--redraw-seed`.

Run from the repository root

```bash
python -m dualread.slake_pairs experiment/manifests/slake_test.jsonl slake_pairs.jsonl
```

The result contains 442 paired questions. The donor row retains the donor's image,
file digest and gold label. It uses the original question. Each pair is scored with
two independent greedy answers from the same frozen model.

For OOD, the closest CLIP ViT-L/14 image among eligible donors wins, breaking ties
by ascending QA identifier. Set `CLIP_MODEL` to the local CLIP weights. Example for one domain

```bash
python experiment/scripts/build_ood_ccg_manifests.py \
  --dataset vqarad=experiment/manifests/vqa_rad_600.jsonl \
  --clip-model "$CLIP_MODEL" --output-root experiment/artifacts/vqarad_ccg
```

Repeat separately for PathVQA (1,000 rows) and VQA-Med 2019 (64 closed rows).
Use the resulting paired JSONL with `python infer.py --pairs`. The OOD3 summary averages
the three domains equally. Its small decisive sets limit interpretation.
