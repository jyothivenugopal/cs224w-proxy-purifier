# Follow-up analysis — November 28, 2026

On WikiCS, full exceeds no-KL, and true teacher rows outperform shuffled rows at each tested head rate.
Full still trails the frozen probe and simpler linear proxy in mean accuracy.
The original results remain unchanged. RelBench was not rerun.

We retained both graphs, both backbones, all five seeds, all 20 WikiCS splits, and all three head rates.
The new work added 2,520 control-head fits and 514 paired budget refits.
The publication contains 6,300 candidate prediction sets, including reevaluated and reused models; these are not independent experiments.
We committed the [plan](FOLLOWUP-2026-11-28.md) in `16bd546` and [validation choices](frozen/followup-2026-11-28-selection.json) in `fdaf073`.
The [execution record](followup-execution-2026-11-28.json) places them before new runs and new control test scoring, respectively.
Local timestamps are not an independent clock. The verifier separately confirms that each selected rate minimizes mean validation loss.
This remains a post-hoc analysis of previously exposed test sets.

## What the controls show

The table gives ranges across all three head rates, in accuracy percentage points.
These ranges are not uncertainty intervals. The [full tables](results/followup-2026-11-28/RESULTS.md) report every rate and seed SD.

| Group | Full − no-KL, original | Full − no-KL, extended | True − shuffled teacher, full | Proxy + KL − proxy |
|---|---:|---:|---:|---:|
| Cora / GCN | +0.140 to +0.160 | +0.140 to +0.140 | +0.280 to +0.280 | -0.020 to +0.000 |
| Cora / GraphSAGE | +0.640 to +0.760 | +0.640 to +0.660 | +0.660 to +0.960 | +0.020 to +0.020 |
| WikiCS / GCN | +0.429 to +0.443 | +0.442 to +0.445 | +0.115 to +0.139 | -0.003 to -0.000 |
| WikiCS / GraphSAGE | +0.459 to +0.509 | +0.459 to +0.509 | +0.173 to +0.204 | -0.003 to +0.002 |

![Paired comparisons at every head rate](figures/followup-2026-11-28/comparisons.png)

Full exceeded no-KL in all five WikiCS seed means at every rate, before and after the budget increase.
Cora differences remain smaller than their variation across seeds.
The WikiCS finding therefore survives both the matched-rate check and this fixed budget increase.

Correct teacher rows improved full-model mean accuracy and macro-F1 in all four groups at every rate.
Every WikiCS seed mean favored true rows on accuracy and macro-F1.
Cora accuracy had 25 positive seed means and five ties across its two backbones, three rates, and five seeds.
Cora macro-F1 had 28 positive and two negative seed means.
These comparisons support a role for node-to-text pairing in this setup. They do not identify a uniquely semantic mechanism.
Shuffled-full heads kept the original 6,000-epoch limit; many Cora and WikiCS GCN heads reach it at the two lower rates.
At rate 0.01, neither true nor shuffled full hits its limit in any group.
WikiCS true-minus-shuffled accuracy remains +0.115 points for GCN and +0.173 for GraphSAGE at that rate.
The fixed-budget comparison does not isolate an effect independent of optimization.

For the linear proxy, true-minus-shuffled accuracy ranged from −0.080 to +0.100 points across the four groups and rates.
KL without the purifier changed proxy accuracy by −0.020 to +0.020 points.

A linear proxy followed by a linear head adds no linear expressivity.
Equal expressivity does not guarantee equal results under finite training, regularization, and early stopping.
The proxy also matches teacher vectors poorly; its small shuffle contrast does not establish that pairing is irrelevant.

Shuffled full also exceeds true-row no-KL on WikiCS by about 0.29–0.33 accuracy points.
This comparison changes both KL and row pairing. It cannot identify what fraction of the KL effect depends on pairing.
The missing shuffled no-KL arm prevents a complete interaction test.
Feature scale or variance could contribute, but these controls do not establish either mechanism.

The original validation-selected full model still trails the WikiCS probe and proxy in mean accuracy.
Cora gains over probes remain small relative to seed variation; the selected proxy matches or exceeds full in mean accuracy.
Macro-F1 adds nuance: selected WikiCS GCN full gains 0.001159 over the probe, with seed SD 0.001185.
Its accuracy is lower. The corresponding GraphSAGE macro-F1 difference is −0.001075.
Class-level diagnostics show gains for small classes 0, 6, and 8, alongside losses elsewhere.
The [saved diagnostics](results/followup-2026-11-28/saved/DIAGNOSTICS.md) report the class changes and paired error counts.

The [published-map audit](followup-shuffle-audit-2026-11-28.json) counts each shared permutation once.
Cora’s five maps average 0.60 fixed points out of 140 nodes, with a maximum of one.
WikiCS’s 100 maps average 1.02 fixed points out of 580 nodes, with a maximum of five.
These maps preserve fewer than 1% of rows in place; no permutation was redrawn.

## Teacher-only context

This classifier uses MiniLM vectors at inference. It is not a teacher-free model or a ceiling on complementary information.
GCN and GraphSAGE copies match exactly, so the table counts each dataset/split/seed/rate combination once.
Teacher-only seed SD reflects head initialization; the teacher vectors stay fixed.
Values show mean ± sample SD across five seed means; WikiCS first averages its 20 splits.

| Dataset | Head rate | Accuracy, percent | Macro-F1 | Heads at 6,000 epochs | Best epoch at limit |
|---|---:|---:|---:|---:|---:|
| cora | 0.0005 | 74.780 ± 0.045 | 0.72319 ± 0.00040 | 5/5 | 4/5 |
| cora | 0.002 | 74.960 ± 0.089 | 0.72436 ± 0.00123 | 0/5 | 0/5 |
| cora | 0.01 | 74.940 ± 0.089 | 0.72418 ± 0.00120 | 0/5 | 0/5 |
| wikics | 0.0005 | 72.991 ± 0.007 | 0.69399 ± 0.00007 | 100/100 | 100/100 |
| wikics | 0.002 | 72.969 ± 0.001 | 0.69370 ± 0.00001 | 61/100 | 3/100 |
| wikics | 0.01 | 72.967 ± 0.000 | 0.69366 ± 0.00001 | 0/100 | 0/100 |

Validation selected rate 0.0005 for Cora and 0.002 for WikiCS.
Those choices score 74.78% and 72.97%; five Cora heads and 61 WikiCS heads reach the limit.
The direct teacher result is schedule-dependent. The fixed plan did not extend these heads.

## Budget and alignment limits

All 514 refits reproduced their original saved history prefixes exactly.
No validation-selected full or no-KL head remains at its limit after the fixed increase.
Across all rates, 70 of 362 originally capped heads still reach 12,000 epochs; 19 choose that final epoch.
The 514 refits include those 362 heads and 152 paired heads that had already stopped.
All remaining cap hits use rate 0.0005. The other 746 candidates reuse original heads.

| Group | Full candidates still capped | No-KL candidates still capped | Selected full/no-KL capped |
|---|---:|---:|---:|
| Cora / GCN | 1 | 0 | 0/0 |
| Cora / GraphSAGE | 3 | 1 | 0/0 |
| WikiCS / GCN | 47 | 8 | 0/0 |
| WikiCS / GraphSAGE | 0 | 10 | 0/0 |

This resolves the selected-head cap concern for full versus no-KL, but does not establish convergence.
Alignment still uses the original 200 epochs.
Group mean squared errors improve from initialization but remain above a constant baseline on training and nontraining nodes.
The baseline uses the mean teacher vector from training nodes.
Full has higher squared error and lower cosine similarity than no-KL. Its output variance and norm are higher.
The [full tables](results/followup-2026-11-28/RESULTS.md) show these measurements by pool.
This shows weak teacher matching under this schedule; it does not prove that semantic information is absent.
Full optimizes squared error plus KL. Squared error alone cannot establish convergence or nonconvergence of that combined objective.
Neither this follow-up nor its teacher-only control establishes performance under an optimized alignment schedule.

## Verification and remaining scope

All 233 tests passed; four CUDA tests skipped on this CPU.
A separate NumPy implementation recomputed validation and test scores for all 6,300 candidates.
It completed 99,993 checks without mismatches. The compact verifier also checks the other three score pools.
A separate audit checked all 514 saved history prefixes, 105 shuffle pairs, and 315 teacher-head pairs across architectures.
An identity-permutation replay matched eight original representation states and all 1,600 alignment-history rows across four prespecified jobs.
It used the control alignment path with true targets and disabled head fitting and test scoring.
The compact verifier checks stored classification scores and evidence links; it does not rerun training, inference, or alignment measurements.
Full checkpoints and tensors remain local. The PR includes compact predictions, source snapshots, and artifact hashes.

The study uses two graphs, one MiniLM teacher, shared test nodes, and previously exposed test sets.
Cora has one public split and shares its stopping and validation mask. WikiCS keeps those masks separate.
Seed SD describes this run; it is not a confidence interval or evidence from independent datasets.
These checks support a bounded result about this adaptation. They do not establish a general failure of the paper’s Vicuna method.

See the [execution guide](FOLLOWUP_REPRODUCTION.md), [training audit](followup-training-audit-2026-11-28.json),
[numeric audit](followup-numeric-audit-2026-11-28.json), and [validation receipt](followup-validation-2026-11-28.json).

## Earlier review and corrections

Claude Fable 5.2 and Gemini 4 Carbon completed independent scientific and code reviews, followed by reconciliation.
The scientific review rated this study 7/10 and evidence for full over simpler controls 2/10.
These scores are model judgments, not course grades.
The focused review assessed `b0b704f` and found no defect that invalidates the results.
Claude rated report readiness 8/10; Gemini gave no numeric score; reconciliation rated the supplied packet 7/10.
We checked the findings against the saved evidence and corrected the scope, chronology, and validation records.

A final correction makes saved summaries reproduce the report in a fixed order, with rate columns matched by key.
Two regression tests cover this change. The full suite passed 206 tests, with four CUDA skips.
The report, predictions, and plotted values remain unchanged; only the publisher hash changes in the summary.
The models reviewed the preceding revision; local checks verified this final correction.
See the [review record](followup-thanos-review-2026-11-28.json) and [preservation check](followup-render-preservation-2026-11-28.json).

The [review log](REVIEW_ITERATIONS-2026-11-28.md) tracks the three additional rounds.
Their consistency checks preserve the published results.
