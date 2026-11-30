# Alignment-schedule study results

Accuracy in percent; paired differences in percentage points; macro-F1 on the 0–1 scale.
Mean ± sample SD across seed means; WikiCS averages its splits within each seed first.
Splits share a graph and test nodes; these are descriptive summaries, not significance tests.

## cora/gcn

### Does Stage 1 fit now? (validation nodes, true teacher rows)

| Representation | Schedule (rate, epochs) | MSE | Cosine |
|---|---|---:|---:|
| Constant teacher mean | — | 0.830 | 0.415 |
| Proxy only | 0.001, 2000 | 0.789 | 0.480 |
| Purifier without KL | 0.01, 2000 | 0.800 | 0.477 |
| Full model | 0.01, 2000 | 0.920 | 0.427 |
| Shuffled teacher, no KL | 0.01, 2000 | 0.960 | 0.337 |
| Shuffled teacher, full | 0.01, 2000 | 1.090 | 0.290 |

### Classification

| Model | Accuracy | Macro-F1 | Head rate | Heads at epoch limit |
|---|---:|---:|---:|---:|
| Frozen backbone + fresh head | 79.62 ± 0.67 | 0.7851 ± 0.0083 | 0.01 | 0/5 |
| Proxy only | 80.38 ± 1.33 | 0.7910 ± 0.0119 | 0.01 | 0/5 |
| Purifier without KL | 80.34 ± 1.20 | 0.7902 ± 0.0113 | 0.01 | 0/5 |
| Full model | 78.60 ± 1.53 | 0.7775 ± 0.0128 | 0.01 | 0/5 |
| Shuffled teacher, no KL | 78.14 ± 1.42 | 0.7681 ± 0.0170 | 0.002 | 0/5 |
| Shuffled teacher, full | 78.36 ± 1.01 | 0.7722 ± 0.0106 | 0.002 | 0/5 |

| Paired comparison | Mean ± SD | Sign per seed |
|---|---:|---|
| Full model − Frozen backbone + fresh head | -1.02 ± 0.88 | −+−−− |
| Full model − Purifier without KL | -1.74 ± 1.01 | −−−−− |
| Full model − Proxy only | -1.78 ± 1.04 | −−−−− |
| Proxy only − Frozen backbone + fresh head | +0.76 ± 0.94 | ++−++ |
| Purifier without KL − Frozen backbone + fresh head | +0.72 ± 0.84 | ++−++ |
| Full model − Shuffled teacher, full | +0.24 ± 2.24 | −+0−+ |
| Purifier without KL − Shuffled teacher, no KL | +2.20 ± 1.14 | +++++ |
| KL effect with true rows − KL effect with shuffled rows | -1.96 ± 2.47 | −+−−− |

## cora/sage

### Does Stage 1 fit now? (validation nodes, true teacher rows)

| Representation | Schedule (rate, epochs) | MSE | Cosine |
|---|---|---:|---:|
| Constant teacher mean | — | 0.830 | 0.415 |
| Proxy only | 0.01, 500 | 0.843 | 0.451 |
| Purifier without KL | 0.01, 2000 | 0.850 | 0.447 |
| Full model | 0.01, 2000 | 1.664 | 0.323 |
| Shuffled teacher, no KL | 0.01, 2000 | 0.978 | 0.323 |
| Shuffled teacher, full | 0.01, 2000 | 1.313 | 0.240 |

### Classification

| Model | Accuracy | Macro-F1 | Head rate | Heads at epoch limit |
|---|---:|---:|---:|---:|
| Frozen backbone + fresh head | 78.40 ± 1.30 | 0.7763 ± 0.0099 | 0.01 | 0/5 |
| Proxy only | 78.80 ± 1.04 | 0.7816 ± 0.0100 | 0.002 | 1/5 |
| Purifier without KL | 79.20 ± 0.43 | 0.7856 ± 0.0042 | 0.01 | 0/5 |
| Full model | 76.74 ± 2.20 | 0.7620 ± 0.0192 | 0.01 | 0/5 |
| Shuffled teacher, no KL | 76.70 ± 1.19 | 0.7604 ± 0.0100 | 0.01 | 0/5 |
| Shuffled teacher, full | 74.06 ± 2.61 | 0.7337 ± 0.0377 | 0.01 | 0/5 |

| Paired comparison | Mean ± SD | Sign per seed |
|---|---:|---|
| Full model − Frozen backbone + fresh head | -1.66 ± 1.78 | −−−+− |
| Full model − Purifier without KL | -2.46 ± 1.90 | −−−−− |
| Full model − Proxy only | -2.06 ± 1.52 | −−−−− |
| Proxy only − Frozen backbone + fresh head | +0.40 ± 1.63 | −+++− |
| Purifier without KL − Frozen backbone + fresh head | +0.80 ± 1.26 | −+++− |
| Full model − Shuffled teacher, full | +2.68 ± 2.37 | ++++− |
| Purifier without KL − Shuffled teacher, no KL | +2.50 ± 1.23 | +++++ |
| KL effect with true rows − KL effect with shuffled rows | +0.18 ± 1.81 | −+++− |

## Protocol notes

- Stage 1 schedules come from pilot seed 100 on validation nodes only; study seeds never informed them.
- Shuffled arms reuse the schedule of their true-row counterpart and the November 28 permutation maps.
- Backbones, head grid, head budget and the head-selection rule match the November 27 study.
- Fit statistics compare each representation with the true teacher rows, including shuffled arms.
- Cora and WikiCS test sets were exposed in earlier studies; this is a follow-up, not an untouched benchmark.
