# Using DualRead

After cloning the repository, run the examples from its root.

## Install

Use Python 3.11 in a fresh environment. The paper used PyTorch 2.8.0 and CUDA 12.8.
Choose the torch and torchvision builds for your hardware. The example uses the CUDA 12.8 wheels.

```bash
git clone https://github.com/EndoluminalSurgicalVision-IMR/DualRead.git
cd DualRead
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1
python -m dualread.smoke_test
```

The offline smoke test fits a small synthetic reader, reloads its weights and checks fusion and CCG. It requires no clinical data or GPU.

## Inference

The default reader uses the prompt state for PSR and the answer state and image features for PER. The earlier reader fits a decoder-statistics residual before the visual residual. See the [Figure 4 and Table 3 comparison](reproducibility.md).

Each Hugging Face repository contains a frozen RLVR actor and two matched readers per seed (17, 29 and 43).
Use `--repo-id` to download the files for the selected seed and reader. To reproduce the release, pass the corresponding commit to `--revision`.

| Model | `--repo-id` | `--revision` |
|---|---|---|
| [Qwen3-VL-2B](https://huggingface.co/loliiipop/DualRead-Qwen3-VL-2B) | `loliiipop/DualRead-Qwen3-VL-2B` | `ba32170257966d551fb6f6cd1d76d13cb3a68873` |
| [MedGemma-1.5-4B](https://huggingface.co/loliiipop/DualRead-MedGemma-1.5-4B) | `loliiipop/DualRead-MedGemma-1.5-4B` | `17e4f9f633b4e6728e5bb0aaed9d303bc87f8dcf` |

For MedGemma, accept the HAI-DEF terms on its model page and run `hf auth login` with the same account.
For local inference, use `--checkpoint` in place of `--repo-id` and omit `--revision`.
Point it to the directory containing `seed-43/` in this example. A single complete seed folder is sufficient.

```text
weights/qwen/
└── seed-43/
    ├── actor/                # Transformers checkpoint and processor
    ├── reader.safetensors    # PSR, P-State, P-Visual, normalizers and temperatures
    ├── reader.json           # dimensions, seed, training step and digests
    └── legacy/               # optional earlier reader
        ├── reader.safetensors
        └── reader.json
```

```bash
python -m dualread.smoke_test --weights weights/qwen
python infer.py --checkpoint weights/qwen --seed 43 --image ./example.png \
  --question "Which imaging modality was used?"
```

For a comparison, repeat the same command with the optional flag.

```bash
python infer.py --checkpoint weights/qwen --seed 43 --image ./example.png \
  --question "Which imaging modality was used?" --variant legacy_with_decoder_stats
```

Supply your own image. If you downloaded the entire repository, run `sha256sum -c SHA256SUMS` at its root to verify the files.
Always keep an actor and its reader from the same run together.

The JSON output identifies the variant and contains the original response, parsed answer, validity indicators, PSR and PER probabilities, and `dualread` in [0, 1].
The score estimates agreement with the benchmark grader. An invalid answer still counts as incorrect in evaluation.
The command uses a single image and a free-text question. The multiple-choice experiments also require the option handling in the [experiment pipeline](training.md).

## Fit a new reader

Build an English SLAKE-train manifest using [datasets.md](datasets.md). Place a locally trained RLVR checkpoint under a **fresh** seed folder such as `weights/new/seed-43/actor/`. Pass its actual step and seed.

```bash
python -m dualread.fit --backbone qwen --folder weights/new/seed-43 --step 117 \
  --manifest experiment/manifests/slake_train.jsonl --data-root . --device cuda
```

The fitting program checks the training split, replays each greedy response and fits the heads using image-disjoint partitions. It refuses to replace existing reader files.
For MedGemma use `--backbone medgemma`. The published readers were fitted from cached features. Device, replay precision and training order can affect a fresh fit.

To fit both readers on the same actor outputs, add `--variant legacy_with_decoder_stats` to the fitting command in a fresh directory. It writes the default reader at the seed root and the second reader under `legacy/`. Both carry `source=local_refit`. For comparisons against the paper, keep the released weights unchanged and follow the [cached evaluation instructions](training.md#checkpoints-and-cached-features).

## Evaluate counterfactual grounding

Use real same-question substitutions with a different gold answer. This example uses the original in-domain draw on SLAKE-test.

```bash
python -m dualread.slake_pairs experiment/manifests/slake_test.jsonl slake_pairs.jsonl
python infer.py --checkpoint weights/qwen --seed 43 --pairs slake_pairs.jsonl \
  --output paired_scores.jsonl --data-root .
python -m dualread.ccg paired_scores.jsonl --repeats 10000
```

For the earlier reader, pass `--variant legacy_with_decoder_stats` to `infer.py` and choose a different output file.
The actor answers each image independently. Each response is graded against that image's own reference.
Natural CCG-AUC averages wins (1), ties (0.5) and losses (0) when the original answer is correct and the replacement answer is wrong.
Strict additionally requires identical nonempty canonical predictions.
Intervals resample source images. Cells with fewer than 30 distinct source or donor images are descriptive.
For a paired baseline comparison include `baseline_real` and `baseline_hn` for every pair. See [dualread/ccg.py](../dualread/ccg.py) and [dualread/slake_pairs.py](../dualread/slake_pairs.py).

## Results reported in the paper

Camera-ready Table 1, mean of three seeds. ID is SLAKE-test (1,061 questions).
OOD6 is the mean over six domains (4,584 questions). OOD3 contains the three domains with eligible counterfactual pairs.

| Backbone | ID Acc | ID AUROC | ID Natural | ID Strict | OOD6 Acc | OOD6 AUROC | OOD3 Natural | OOD3 Strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-2B-Instruct | .639 | .952 | .784 | .738 | .494 | .666 | .624 | .561 |
| MedGemma 1.5-4B | .677 | .947 | .819 | .786 | .586 | .647 | .634 | .683 |

The OOD3 CCG results are descriptive. SAPLMA has higher OOD6 AUROC on both backbones.
Table 2 reports validation AUROC and Brier for the components, with the exception of DualRead AUROC. Natural CCG is evaluated on test. Table 3 gives SLAKE-test Brier (.083/.082).
[Export checks](../EXPORT_CHECKS.md) describe the independent scope of release verification.

## Citation

```bibtex
@inproceedings{xie2027dualread,
  title = {Separating Capability from Confidence: Grounded Dual-State Calibration for {GRPO}-Trained Medical Vision-Language Models},
  author = {Xie, Yangyang and Hao, Ke and Liu, Jiaqi and Gu, Yun and Zhang, Xinglin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```
