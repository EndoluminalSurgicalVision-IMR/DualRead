# Export checks

## Reader replay

We checked the SHA-256 digest of each released reader against its replay
record. For each variant, six readers (two backbones × three actor seeds)
scored the saved features for the matching actor. The table gives the
largest absolute difference in fused probability between an exported
reader and the corresponding evaluation, rounded to three significant
figures.

| Evaluation | Items per actor | Two-branch | Legacy |
|---|---:|---:|---:|
| SLAKE-test | 1,061 | 8.59e-7 | 7.89e-7 |
| VQA-RAD | 600 | 1.94e-6 | 1.97e-6 |
| SLAKE replacement images | 442 | 3.34e-6 | 1.67e-6 |

Each variant covers 12,618 scores across 18 evaluations. For Qwen
replacement images, the two-branch reference combines the stored prompt
and post-answer scores using the evaluation's fusion rule. The legacy
export also passed separate checks of both branches. Its largest
absolute differences were 1.01e-6 for PSR and 2.09e-6 for PER.

Across seeds, the exported readers reproduce all 12 Table 3 DualRead
cells of their respective runs to three decimal places. Each run agrees
with eight of the paper's 12 DualRead cells. For the Figure 4 examples,
the legacy export matches eight of eight DualRead labels and the
two-branch export matches one. See [Figure 4 and Table 3](docs/reproducibility.md)
for the values and the separate Self-probing discrepancy.

### Two-branch SLAKE-test results by seed

| Backbone | Seed | Questions | Max absolute difference | Brier |
|---|---:|---:|---:|---:|
| medgemma | 17 | 1,061 | 6.56e-07 | 0.084131 |
| medgemma | 29 | 1,061 | 5.96e-07 | 0.082653 |
| medgemma | 43 | 1,061 | 5.96e-07 | 0.079653 |
| qwen | 17 | 1,061 | 8.59e-07 | 0.083970 |
| qwen | 29 | 1,061 | 7.86e-07 | 0.083014 |
| qwen | 43 | 1,061 | 7.02e-07 | 0.081448 |

Recomputing the two-branch SLAKE Natural and Strict CCG means from
cached outputs gave .784 and .738 for Qwen, and .819 and .786 for
MedGemma.

## Actor and generation checks

Each actor was checked against its Transformers model configuration.
All parameter names and shapes matched after native key conversion.
Processor and replay checks used synthetic inputs for all six actors.

An independent CPU check ran the seed-43 actors with BF16 weights and
the default reader on the four original and four replacement images
from Figure 4. All eight responses parsed and the score decreased for
each replacement. Fresh generations gave different scores. For example,
Qwen on the original image for item 12244 gave .744 on CPU, compared
with .807 on the saved features. The reader export differences above
apply only when the input features are held fixed.

A separate reader switch check used both released variants on seed 43, with
Qwen on item 12199 and MedGemma on item 12540. For the original and replacement
images of each item, CPU generation returned identical response text and PSR
scores across the two reader choices. PER and the resulting confidence changed.
For example, the original Qwen image scored .904 (default) and .905 (legacy)
on CPU, compared with .858 and .861 from the archived features.

## Training inputs

The three regenerated training schedules matched the archived files
byte for byte. See [the digest list](experiment/backend/schedules.sha256).
Both training patches applied to the pinned upstream revision.
The export checks exclude retraining, GPU timing and a full rerun of
generation across out-of-distribution datasets.
