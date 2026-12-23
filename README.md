# DualRead

**Separating Capability from Confidence: Grounded Dual-State Calibration for GRPO-Trained Medical Vision-Language Models**  
AAAI 2027 · Yangyang Xie\*, Ke Hao\*, Jiaqi Liu, Yun Gu†, Xinglin Zhang†  
\* Equal contribution · † Corresponding authors

[Paper](https://arxiv.org/abs/2609.06419) · [Training and evaluation](docs/training.md) · [Figure 4 and Table 3](docs/reproducibility.md)

DualRead estimates the probability that a medical VQA model answered correctly.
It reads the frozen model's state at the end of the prompt and its visual evidence
after answering. The [two-branch reader](dualread/reader.py) combines the two
calibrated scores with equal weight in log-odds space. The generated answer stays unchanged.

## Quick start

Use Python 3.11 and a PyTorch build for your hardware. From the repository root, run

```bash
python -m pip install -r requirements.txt
python -m dualread.smoke_test
```

The test runs on CPU with synthetic inputs. For inference, choose a checkpoint on Hugging Face.

- [DualRead-Qwen3-VL-2B](https://huggingface.co/loliiipop/DualRead-Qwen3-VL-2B) is available without signing in.
- [DualRead-MedGemma-1.5-4B](https://huggingface.co/loliiipop/DualRead-MedGemma-1.5-4B) requires accepting the HAI-DEF terms on the model page and signing in with `hf auth login`.

This example downloads the Qwen actor and default reader for seed 43. Replace `example.png` with your own image.

```bash
python infer.py --repo-id loliiipop/DualRead-Qwen3-VL-2B --seed 43 --image example.png \
  --question "Which imaging modality was used?"
```

The JSON fields `answer` and `dualread` give the answer and its estimated probability of correctness.
See [checkpoint layout and Hub usage](docs/usage.md) for other seeds, MedGemma and paired evaluation.

## Reproducing the paper

The default is `two_branch`. Add `--variant legacy_with_decoder_stats` for the earlier reader.
On saved features, the earlier reader matches all eight DualRead labels in Figure 4.
In Table 3, four DualRead cells match only the default reader, four only the earlier reader and four both.
The [comparison](docs/reproducibility.md) lists each difference and one unresolved Self-probing label.
Run `python docs/check_report.py` to check the reported arithmetic from the two CSV files.

[Datasets](docs/datasets.md) · [Experiment setup](docs/setup.md) · [Export checks](EXPORT_CHECKS.md) · [Citation](CITATION.cff)

For research use. The confidence score measures agreement with the benchmark grader.
Clinical safety has not been established. The [Apache 2.0 license](LICENSE) covers the code.
[Separate terms](docs/third-party.md) apply to models, datasets and third-party components.
