# Separating Capability from Confidence: Grounded Dual-State Calibration for GRPO-Trained Medical Vision-Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2609.06419-b31b1b.svg)](https://arxiv.org/abs/2609.06419)

Yangyang Xie, Ke Hao, Jiaqi Liu, Yun Gu, Xinglin Zhang

## Overview

Medical vision-language models need confidence that reflects both answer
correctness and patient-specific visual evidence. **DualRead** freezes the
GRPO-trained actor and reads reliability from its internal states before
answering (solvability) and after (assessment of the answer and its visual
support). We also introduce **CCG-AUC**, which measures whether confidence drops
when a real-image substitution flips a correct answer to an incorrect one.
Across two VLM backbones and medical VQA benchmarks, DualRead improves calibration
while preserving answer accuracy.

## Code

> **Code coming soon.** The official implementation of DualRead and the CCG-AUC
> evaluation protocol are being cleaned up and will be released in this
> repository.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{xie2026separatingcapabilityconfidencegrounded,
      title={Separating Capability from Confidence: Grounded Dual-State Calibration for GRPO-Trained Medical Vision-Language Models}, 
      author={Yangyang Xie and Ke Hao and Jiaqi Liu and Yun Gu and Xinglin Zhang},
      year={2026},
      eprint={2609.06419},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2609.06419}, 
}
```
