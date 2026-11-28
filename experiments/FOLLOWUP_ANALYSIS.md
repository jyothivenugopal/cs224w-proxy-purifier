# Follow-up analysis — November 28, 2026

The follow-up supports a narrower finding: KL and correct teacher-row pairing help the full model under this fixed setup.
They do not establish a consistent advantage over the frozen probe or simpler linear proxy.
The original results remain unchanged. RelBench was not rerun.

We retained both graphs, both backbones, all five seeds, all 20 WikiCS splits, and all three head rates.
The new work added 2,520 control-head fits and 514 paired budget refits.
The publication contains 6,300 candidate prediction sets, including reevaluated and reused models; these are not independent experiments.
We committed the [plan](FOLLOWUP-2026-11-28.md) before new runs and [validation choices](frozen/followup-2026-11-28-selection.json) before new test scoring.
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
Every WikiCS seed mean favored true rows; Cora had positive means or ties.
This supports a role for node-to-text pairing in this setup. It does not identify a uniquely semantic mechanism.
For the linear proxy, true-minus-shuffled accuracy ranged from −0.080 to +0.100 points across the four groups and rates.
KL without the purifier changed proxy accuracy by −0.020 to +0.020 points.

The original validation-selected full model still trails the WikiCS probe and proxy in mean accuracy.
Cora gains over probes remain small relative to seed variation; the selected proxy matches or exceeds full in mean accuracy.
Macro-F1 adds nuance: selected WikiCS GCN full gains 0.001159 over the probe despite lower accuracy.
Class-level diagnostics show gains for small classes 0, 6, and 8, alongside losses elsewhere.
The [saved diagnostics](results/followup-2026-11-28/saved/DIAGNOSTICS.md) report the class changes and paired error counts.

## Teacher-only context

This classifier uses MiniLM vectors at inference. It is not a teacher-free model or a ceiling on complementary information.
GCN and GraphSAGE copies match exactly, so the table counts each dataset/split/seed/rate combination once.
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
Across all rates, 70 of 514 refits still reach 12,000 epochs; 19 choose that final epoch.
All remaining cap hits use rate 0.0005. The other 746 candidates reuse original heads.

| Group | Full candidates still capped | No-KL candidates still capped | Selected full/no-KL capped |
|---|---:|---:|---:|
| Cora / GCN | 1 | 0 | 0/0 |
| Cora / GraphSAGE | 3 | 1 | 0/0 |
| WikiCS / GCN | 47 | 8 | 0/0 |
| WikiCS / GraphSAGE | 0 | 10 | 0/0 |

This resolves the selected-head cap concern for these comparisons, but does not establish convergence.
Alignment still uses the original 200 epochs. Group mean squared errors improve from initialization but remain worse than a training-mean teacher baseline.
This shows weak teacher matching under this schedule; it does not prove that semantic information is absent.
Neither this follow-up nor its teacher-only control establishes performance under an optimized alignment schedule.

## Verification and remaining scope

All 194 tests passed; four CUDA tests skipped on this CPU.
Independent NumPy checks recomputed every candidate score and compared 97,853 values without mismatches.
A separate audit checked all 514 saved history prefixes, 105 shuffle pairs, and 315 teacher-head pairs across architectures.
The compact verifier checks stored classification scores and evidence links; it does not rerun training, inference, or alignment measurements.
Full checkpoints and tensors remain local. The PR includes compact predictions, source snapshots, and artifact hashes.

The study uses two graphs, one MiniLM teacher, shared test nodes, and previously exposed test sets.
Seed SD describes this run; it is not a confidence interval or evidence from independent datasets.
These checks support a bounded result about this adaptation. They do not establish a general failure of the paper’s Vicuna method.

See the [execution guide](FOLLOWUP_REPRODUCTION.md), [training audit](followup-training-audit-2026-11-28.json),
[numeric audit](followup-numeric-audit-2026-11-28.json), and [validation receipt](followup-validation-2026-11-28.json).
