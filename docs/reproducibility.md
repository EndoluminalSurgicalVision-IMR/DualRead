# Reproducing Figure 4 and Table 3

Use `--variant two_branch` (the default) for the method described in the
paper. Use `--variant legacy_with_decoder_stats` to compare against the
earlier reader. **Neither reader alone reproduces every value on page 7
of the camera-ready paper.** We give the paper values alongside both
runs so each reader can be evaluated consistently.

The two runs share a frozen RLVR actor for each backbone and training seed
(17, 29 and 43, step 117). Both combine the temperature-scaled PSR and
PER logits with equal weights. In the earlier reader, PER adds a decoder
statistics residual to P-State before fitting the visual residual. The
default reader omits the decoder statistics and uses a refitted head.
Keep the fitted parameters, normalizers and temperatures with their
corresponding variant and actor.

## Figure 4

For the four SLAKE-test examples in the paper, we replayed each fitted
reader on saved features from the same seed-43 actors. We kept the example
selection fixed. Each pair gives **original / replacement** confidence
in percent, rounded to the precision of that label in the figure.

| SLAKE ID | Setting | Backbone | Paper | Two-branch | Legacy |
|---|---|---|---:|---:|---:|
| 12199 | Natural | Qwen | 86 / 19 | 86 / 17 | 86 / 19 |
| 12244 | Natural | Qwen | 82.0 / 25.9 | 80.7 / 24.6 | 82.0 / 25.9 |
| 12236 | Strict | Qwen | 96 / 2.7 | 97 / 3.2 | 96 / 2.7 |
| 12540 | Strict | MedGemma | 99.1 / 26.2 | 99.2 / 25.4 | 99.1 / 26.2 |

All eight DualRead labels match the legacy reader. Seven change with the
default reader. Both readers give lower confidence on the replacement in
all four pairs.

**Self-probing on 12199.** Of the 24 baseline labels, 23 match. For the
original image, the paper gives 100% for Self-probing. Both saved Qwen
seed-43 evaluations and their underlying records give **80%**. The
verbalized confidence on the original and the Self-probing score on the
replacement are both 100%. These are separate measurements. The available
records do not establish how the original-image label arose.

[figure4.csv](figure4.csv) covers all 32 labels, with a second row for
each of the eight DualRead labels. `score_pct` gives the replayed
DualRead and BICR scores or recorded Verbalized and Self-probing scores
to six decimal places. `display_pct` rounds them for comparison with
`camera_ready_pct`. Fresh generation can change the response and the underlying features.

## Table 3

Each cell gives the mean ± sample standard deviation across the three
actor seeds, rounded separately to three decimal places. We recomputed
the scores from saved predictions on SLAKE-test (1,061 questions) and VQA-RAD (600 questions).
Higher AUROC and lower Brier and AURC indicate better performance.

| Backbone | Split | Metric | Paper | Two-branch | Legacy |
|---|---|---|---:|---:|---:|
| Qwen | SLAKE-test | AUROC | .952 ± .004 | **.952 ± .003** | .952 ± .004 |
| Qwen | SLAKE-test | Brier | .083 ± .002 | **.083 ± .001** | .083 ± .002 |
| Qwen | SLAKE-test | AURC | .094 ± .003 | .094 ± .003 | .094 ± .003 |
| Qwen | VQA-RAD | AUROC | .731 ± .008 | .731 ± .008 | .728 ± .010 |
| Qwen | VQA-RAD | Brier | .233 ± .008 | .233 ± .008 | .234 ± .006 |
| Qwen | VQA-RAD | AURC | .387 ± .009 | **.385 ± .007** | .387 ± .009 |
| MedGemma | SLAKE-test | AUROC | .947 ± .005 | .947 ± .005 | .947 ± .005 |
| MedGemma | SLAKE-test | Brier | .082 ± .002 | .082 ± .002 | .082 ± .002 |
| MedGemma | SLAKE-test | AURC | .079 ± .005 | .079 ± .005 | .079 ± .005 |
| MedGemma | VQA-RAD | AUROC | .754 ± .016 | .754 ± .016 | .756 ± .016 |
| MedGemma | VQA-RAD | Brier | .219 ± .017 | .219 ± .017 | .217 ± .017 |
| MedGemma | VQA-RAD | AURC | .331 ± .006 | **.333 ± .007** | .331 ± .006 |

Bold marks differences between the default run and the paper. In the
two Qwen SLAKE-test cells only the displayed standard deviation changes.
Of the 12 paper cells, four match only the legacy run, four match only
the default run (VQA-RAD AUROC and Brier on both backbones), and four
match both. An agreement at this precision cannot identify which run
supplied a shared value.

All 48 baseline cells match, covering SC@2, SC@8, Semantic uncertainty and
BICR. [table3.csv](table3.csv) contains one row per method, variant,
backbone, split and metric, including the three seed scores. The
`mean` and `sd` columns give the displayed aggregates for that row.
The `camera_ready_*` columns transcribe the paper. Each reader therefore
matches 56 of the 60 cells including baselines. This count excludes cost
annotations.

**Comparison with baselines.** For all 48 comparisons of DualRead with a
baseline, the direction of the displayed mean difference is the same in
the paper and the default run. Comparing the two runs directly at full
precision gives one reversal. On MedGemma VQA-RAD, the legacy Brier
score (.21742) falls below SC@8 (.21834), while the default score (.21922)
is higher. The paper already reports .219. These comparisons concern
means on the two listed datasets and imply no significance test.

**Scoring details.** We use the [expected discrete AURC](../experiment/scripts/compare_locked_reliability_systems.py)
under uniform ordering within equal-confidence groups. A separate
MedGemma evaluation used trapezoidal integration. Both give .333 ± .007
for the default VQA-RAD run and .331 ± .006 for the legacy run at table
precision. For SC@2 the original calibration scripts clipped agreement
probabilities before taking logits, with bounds of 1/4 and 3/4 on Qwen
and 1/16 and 15/16 on MedGemma. We kept each script's bounds.

**Timing.** The reported overheads of 2.9% (Qwen) and 3.5% (MedGemma)
refer to the paper's two-branch H200 replay protocol with seed 43.
After five warm-ups,
the protocol measures 200 test items and divides mean replay, pooling and
scoring time by mean greedy generation time. It excludes image
preprocessing. We did not repeat the timing measurements or compare
latency between variants.

## Check the summaries

Run `python docs/check_report.py` from the repository root. The script
uses only Python's standard library and the two CSV files. It recomputes
the means, sample deviations, displayed percentages, match sets and
comparison directions. It checks the arithmetic against the transcribed
values. Recomputing metrics from predictions or regenerating responses
requires the [experiment workflow](training.md).

This comparison uses saved evaluations and reader replays on frozen
features. The release provides a documented implementation of both
variants. The available source records do not establish a byte-identical
historical checkout. See [export checks](../EXPORT_CHECKS.md) for the
separate weight and generation tests.
