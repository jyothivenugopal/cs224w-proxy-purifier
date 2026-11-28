# Saved-evidence diagnostics

Descriptive post-hoc diagnostics of saved outputs. No training, inference, new selection, p-values, or confidence intervals.

All model comparisons retain every configured seed and split. Purifier means the no-KL variant.
The detailed gzip JSON contains validation results, class tables, sampled losses, and source hashes.

## Test comparisons

Accuracy differences use percentage points. Macro-F1 differences use the 0–1 scale.
SD describes variation across seed means. It is not a confidence interval.

| Group | A minus B | Accuracy mean ± SD | F1 mean ± SD | Positive seed means, accuracy | Positive split means, accuracy |
|---|---|---:|---:|---:|---:|
| cora/gcn | full − probe | +0.7800 ± 0.9985 | +0.008034 ± 0.009819 | 4/5 | 1/1 |
| cora/gcn | full − proxy | -0.0000 ± 0.7969 | -0.000031 ± 0.007740 | 2/5 | 0/1 |
| cora/gcn | full − purifier | +0.1400 ± 0.5941 | +0.002575 ± 0.005820 | 2/5 | 1/1 |
| cora/sage | full − probe | +0.6800 ± 1.9486 | +0.008096 ± 0.018515 | 3/5 | 1/1 |
| cora/sage | full − proxy | -0.0400 ± 1.3667 | +0.001426 ± 0.014100 | 3/5 | 0/1 |
| cora/sage | full − purifier | +0.6400 ± 2.3965 | +0.003306 ± 0.024641 | 2/5 | 1/1 |
| wikics/gcn | full − probe | -0.2550 ± 0.0833 | +0.001159 ± 0.001185 | 0/5 | 7/20 |
| wikics/gcn | full − proxy | -0.2755 ± 0.0215 | -0.000410 ± 0.000496 | 0/5 | 4/20 |
| wikics/gcn | full − purifier | +0.4421 ± 0.0431 | +0.007395 ± 0.000694 | 5/5 | 20/20 |
| wikics/sage | full − probe | -0.5753 ± 0.1557 | -0.001075 ± 0.001968 | 0/5 | 1/20 |
| wikics/sage | full − proxy | -0.6410 ± 0.1344 | -0.004830 ± 0.001067 | 0/5 | 1/20 |
| wikics/sage | full − purifier | +0.5083 ± 0.0586 | +0.005803 ± 0.000492 | 5/5 | 20/20 |

## Matched-rate validation loss

Negative differences favor full on saved validation cross-entropy.
Every rate appears below. These comparisons do not replace the frozen model choices.

| Group | Head rate | Full minus no-KL, mean ± seed SD | Full cap hits | No-KL cap hits |
|---|---:|---:|---:|---:|
| cora/gcn | 0.0005 | +0.011206 ± 0.013193 | 3 | 5 |
| cora/gcn | 0.002 | +0.012485 ± 0.013733 | 1 | 1 |
| cora/gcn | 0.01 | +0.012491 ± 0.013746 | 0 | 0 |
| cora/sage | 0.0005 | -0.040897 ± 0.030280 | 5 | 5 |
| cora/sage | 0.002 | -0.043122 ± 0.028887 | 3 | 2 |
| cora/sage | 0.01 | -0.043137 ± 0.028879 | 0 | 0 |
| wikics/gcn | 0.0005 | -0.028493 ± 0.005020 | 80 | 100 |
| wikics/gcn | 0.002 | -0.028148 ± 0.004821 | 47 | 28 |
| wikics/gcn | 0.01 | -0.028129 ± 0.004850 | 0 | 0 |
| wikics/sage | 0.0005 | -0.023510 ± 0.002940 | 0 | 59 |
| wikics/sage | 0.002 | -0.023090 ± 0.002903 | 0 | 23 |
| wikics/sage | 0.01 | -0.018245 ± 0.002170 | 0 | 0 |

## Timing dispersion

Values describe saved run medians in milliseconds, paired by job.
IQR and SD below use all job medians. They do not estimate an independent timing noise floor.

| Group | Probe mean ± SD | Full mean ± SD | Paired difference mean | Paired difference IQR |
|---|---:|---:|---:|---:|
| cora/gcn | 1.505 ± 0.078 | 3.350 ± 0.075 | +1.846 | 0.110 |
| cora/sage | 7.187 ± 0.169 | 9.350 ± 0.038 | +2.163 | 0.195 |
| wikics/gcn | 48.402 ± 2.141 | 56.303 ± 2.915 | +7.901 | 2.489 |
| wikics/sage | 103.628 ± 33.092 | 113.670 ± 40.507 | +10.042 | 5.394 |

## Selected heads at the epoch limit

Late change compares the first and last recorded points in the final sampled quarter.
The detail file records each actual epoch span. Negative change means lower stopping loss at the last sample.
These changes do not establish convergence or bound future improvement.

| Group | Variant | Reached cap | Best epoch at cap | Capped heads with negative late change | Mean capped late change |
|---|---|---:|---:|---:|---:|
| cora/gcn | purifier | 1/5 | 0 | 1/1 | -0.000023 |
| cora/gcn | full | 1/5 | 0 | 1/1 | -0.000123 |
| cora/sage | purifier | 0/5 | 0 | undefined/0 | undefined |
| cora/sage | full | 0/5 | 0 | undefined/0 | undefined |
| wikics/gcn | purifier | 0/100 | 0 | undefined/0 | undefined |
| wikics/gcn | full | 47/100 | 17 | 47/47 | -0.000150 |
| wikics/sage | purifier | 23/100 | 3 | 23/23 | -0.000035 |
| wikics/sage | full | 0/100 | 0 | undefined/0 | undefined |

## Logged alignment losses

These are final logged training-mode components, averaged within seed and then across seeds.
They precede the final optimizer step. They do not measure held-out alignment or establish convergence.

| Group | Variant | Instance loss | Weighted KL | Total loss |
|---|---|---:|---:|---:|
| cora/gcn | proxy | 5.632686 | 0.000000 | 5.632686 |
| cora/gcn | purifier | 1.202942 | 0.000000 | 1.202942 |
| cora/gcn | full | 1.403422 | 1.041256 | 2.444679 |
| cora/sage | proxy | 15.587158 | 0.000000 | 15.587158 |
| cora/sage | purifier | 2.291512 | 0.000000 | 2.291512 |
| cora/sage | full | 2.660716 | 3.266829 | 5.927545 |
| wikics/gcn | proxy | 14.262671 | 0.000000 | 14.262671 |
| wikics/gcn | purifier | 2.813235 | 0.000000 | 2.813235 |
| wikics/gcn | full | 3.740925 | 3.221820 | 6.962745 |
| wikics/sage | proxy | 37.375191 | 0.000000 | 37.375191 |
| wikics/sage | purifier | 6.241098 | 0.000000 | 6.241098 |
| wikics/sage | full | 8.276963 | 9.622659 | 17.899623 |

## WikiCS GCN class changes: full minus probe

Class IDs follow the archived labels. Counts are mean paired outcomes per job, not unique-node evidence totals.

| Class | Test support | Precision change | Recall change | F1 change | Full correct / probe wrong | Full wrong / probe correct |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 147.000000 | 0.001241 | 0.027279 | 0.015341 | 6.220000 | 2.210000 |
| 1 | 333.000000 | 0.007117 | -0.015796 | -0.005262 | 8.490000 | 13.750000 |
| 2 | 1076.000000 | 0.008222 | -0.012993 | -0.001479 | 19.940000 | 33.920000 |
| 3 | 966.000000 | -0.018734 | 0.003137 | -0.007541 | 16.350000 | 13.320000 |
| 4 | 1339.000000 | -0.016489 | 0.002435 | -0.007308 | 24.430000 | 21.170000 |
| 5 | 390.000000 | 0.002101 | -0.003256 | -0.001310 | 8.600000 | 9.870000 |
| 6 | 206.000000 | -0.037700 | 0.045388 | 0.014364 | 11.680000 | 2.330000 |
| 7 | 432.000000 | -0.001010 | -0.000046 | -0.000878 | 13.870000 | 13.890000 |
| 8 | 246.000000 | 0.010285 | 0.005447 | 0.007016 | 10.410000 | 9.070000 |
| 9 | 712.000000 | 0.016605 | -0.021587 | -0.001354 | 6.530000 | 21.900000 |

Sampled head-loss changes and their actual epoch spans appear in the detailed JSON.
A falling sampled loss does not bound further improvement. No seed, class, split, or rate was selected from these diagnostics.
