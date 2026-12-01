# Alignment-schedule study results

Accuracy in percent; paired differences in percentage points; macro-F1 on the 0–1 scale.
Mean ± sample SD across seed means; WikiCS averages its splits within each seed first.
Splits share a graph and test nodes; these are descriptive summaries, not significance tests.

## cora/gcn

### Does Stage 1 fit now? (validation nodes, true teacher rows)

| Representation | Schedule (rate, epochs) | MSE | Cosine |
|---|---|---:|---:|
| Constant teacher mean | — | 0.830 | 0.415 |
| Proxy only | 0.001, 2000 | 0.788 | 0.480 |
| Purifier without KL | 0.01, 2000 | 0.811 | 0.472 |
| Full model | 0.01, 4000 | 0.893 | 0.447 |
| Shuffled teacher, no KL | 0.01, 2000 | 0.986 | 0.332 |
| Shuffled teacher, full | 0.01, 4000 | 1.115 | 0.285 |

### Classification

| Model | Accuracy | Macro-F1 | Head rate | Heads at epoch limit |
|---|---:|---:|---:|---:|
| Frozen backbone + fresh head | 79.62 ± 0.67 | 0.7851 ± 0.0083 | 0.01 | 0/5 |
| Proxy only | 80.18 ± 1.40 | 0.7887 ± 0.0130 | 0.01 | 0/5 |
| Purifier without KL | 79.98 ± 1.24 | 0.7865 ± 0.0114 | 0.002 | 0/5 |
| Full model | 79.30 ± 1.13 | 0.7828 ± 0.0086 | 0.01 | 0/5 |
| Shuffled teacher, no KL | 77.90 ± 1.82 | 0.7662 ± 0.0203 | 0.002 | 0/5 |
| Shuffled teacher, full | 79.02 ± 1.77 | 0.7796 ± 0.0192 | 0.01 | 0/5 |

| Paired comparison | Mean ± SD | Sign per seed |
|---|---:|---|
| Full model − Frozen backbone + fresh head | -0.32 ± 1.08 | −−++− |
| Full model − Purifier without KL | -0.68 ± 0.99 | −−+−− |
| Full model − Proxy only | -0.88 ± 1.46 | −−+0− |
| Proxy only − Frozen backbone + fresh head | +0.56 ± 1.01 | −+−++ |
| Purifier without KL − Frozen backbone + fresh head | +0.36 ± 1.02 | −+−++ |
| Full model − Shuffled teacher, full | +0.28 ± 1.42 | +−++− |
| Purifier without KL − Shuffled teacher, no KL | +2.08 ± 0.90 | +++++ |
| KL effect with true rows − KL effect with shuffled rows | -1.80 ± 1.39 | −−0−− |

## cora/sage

### Does Stage 1 fit now? (validation nodes, true teacher rows)

| Representation | Schedule (rate, epochs) | MSE | Cosine |
|---|---|---:|---:|
| Constant teacher mean | — | 0.830 | 0.415 |
| Proxy only | 0.001, 2000 | 0.845 | 0.448 |
| Purifier without KL | 0.01, 2000 | 0.851 | 0.446 |
| Full model | 0.01, 4000 | 0.993 | 0.403 |
| Shuffled teacher, no KL | 0.01, 2000 | 0.980 | 0.321 |
| Shuffled teacher, full | 0.01, 4000 | 1.177 | 0.261 |

### Classification

| Model | Accuracy | Macro-F1 | Head rate | Heads at epoch limit |
|---|---:|---:|---:|---:|
| Frozen backbone + fresh head | 78.40 ± 1.30 | 0.7763 ± 0.0099 | 0.01 | 0/5 |
| Proxy only | 78.94 ± 1.01 | 0.7833 ± 0.0095 | 0.002 | 0/5 |
| Purifier without KL | 79.18 ± 0.48 | 0.7857 ± 0.0033 | 0.01 | 0/5 |
| Full model | 78.84 ± 0.52 | 0.7839 ± 0.0055 | 0.01 | 0/5 |
| Shuffled teacher, no KL | 76.58 ± 1.31 | 0.7591 ± 0.0116 | 0.01 | 0/5 |
| Shuffled teacher, full | 76.78 ± 1.08 | 0.7587 ± 0.0088 | 0.01 | 0/5 |

| Paired comparison | Mean ± SD | Sign per seed |
|---|---:|---|
| Full model − Frozen backbone + fresh head | +0.44 ± 0.84 | −++−− |
| Full model − Purifier without KL | -0.34 ± 0.46 | −−−−+ |
| Full model − Proxy only | -0.10 ± 1.01 | −−−−+ |
| Proxy only − Frozen backbone + fresh head | +0.54 ± 1.48 | ++++− |
| Purifier without KL − Frozen backbone + fresh head | +0.78 ± 1.20 | ++++− |
| Full model − Shuffled teacher, full | +2.06 ± 1.20 | +++++ |
| Purifier without KL − Shuffled teacher, no KL | +2.60 ± 1.41 | +++++ |
| KL effect with true rows − KL effect with shuffled rows | -0.54 ± 1.12 | −−−++ |

## wikics/gcn

### Does Stage 1 fit now? (validation nodes, true teacher rows)

| Representation | Schedule (rate, epochs) | MSE | Cosine |
|---|---|---:|---:|
| Constant teacher mean | — | 0.785 | 0.464 |
| Proxy only | 0.001, 4000 | 0.714 | 0.557 |
| Purifier without KL | 0.01, 4000 | 0.712 | 0.560 |
| Full model | 0.001, 4000 | 0.824 | 0.537 |
| Shuffled teacher, no KL | 0.01, 4000 | 0.872 | 0.405 |
| Shuffled teacher, full | 0.001, 4000 | 1.134 | 0.320 |

### Classification

| Model | Accuracy | Macro-F1 | Head rate | Heads at epoch limit |
|---|---:|---:|---:|---:|
| Frozen backbone + fresh head | 78.80 ± 0.08 | 0.7544 ± 0.0017 | 0.0005 | 0/100 |
| Proxy only | 77.77 ± 0.11 | 0.7340 ± 0.0021 | 0.01 | 0/100 |
| Purifier without KL | 77.90 ± 0.12 | 0.7372 ± 0.0024 | 0.01 | 0/100 |
| Full model | 78.51 ± 0.06 | 0.7511 ± 0.0009 | 0.01 | 0/100 |
| Shuffled teacher, no KL | 67.68 ± 0.39 | 0.5424 ± 0.0074 | 0.01 | 0/100 |
| Shuffled teacher, full | 73.57 ± 0.33 | 0.6842 ± 0.0048 | 0.01 | 0/100 |

| Paired comparison | Mean ± SD | Sign per seed |
|---|---:|---|
| Full model − Frozen backbone + fresh head | -0.29 ± 0.10 | −−−−− |
| Full model − Purifier without KL | +0.61 ± 0.07 | +++++ |
| Full model − Proxy only | +0.74 ± 0.07 | +++++ |
| Proxy only − Frozen backbone + fresh head | -1.03 ± 0.09 | −−−−− |
| Purifier without KL − Frozen backbone + fresh head | -0.90 ± 0.11 | −−−−− |
| Full model − Shuffled teacher, full | +4.94 ± 0.32 | +++++ |
| Purifier without KL − Shuffled teacher, no KL | +10.22 ± 0.36 | +++++ |
| KL effect with true rows − KL effect with shuffled rows | -5.28 ± 0.18 | −−−−− |

## wikics/sage

### Does Stage 1 fit now? (validation nodes, true teacher rows)

| Representation | Schedule (rate, epochs) | MSE | Cosine |
|---|---|---:|---:|
| Constant teacher mean | — | 0.785 | 0.464 |
| Proxy only | 0.001, 4000 | 0.707 | 0.556 |
| Purifier without KL | 0.01, 4000 | 0.702 | 0.560 |
| Full model | 0.001, 4000 | 0.827 | 0.522 |
| Shuffled teacher, no KL | 0.01, 4000 | 0.879 | 0.393 |
| Shuffled teacher, full | 0.001, 4000 | 1.120 | 0.306 |

### Classification

| Model | Accuracy | Macro-F1 | Head rate | Heads at epoch limit |
|---|---:|---:|---:|---:|
| Frozen backbone + fresh head | 78.77 ± 0.06 | 0.7543 ± 0.0011 | 0.0005 | 0/100 |
| Proxy only | 78.28 ± 0.06 | 0.7485 ± 0.0008 | 0.01 | 0/100 |
| Purifier without KL | 78.26 ± 0.07 | 0.7481 ± 0.0005 | 0.01 | 0/100 |
| Full model | 78.25 ± 0.05 | 0.7490 ± 0.0012 | 0.01 | 0/100 |
| Shuffled teacher, no KL | 69.31 ± 0.39 | 0.5857 ± 0.0080 | 0.01 | 0/100 |
| Shuffled teacher, full | 71.96 ± 0.26 | 0.6676 ± 0.0034 | 0.01 | 0/100 |

| Paired comparison | Mean ± SD | Sign per seed |
|---|---:|---|
| Full model − Frozen backbone + fresh head | -0.52 ± 0.08 | −−−−− |
| Full model − Purifier without KL | -0.01 ± 0.09 | −+++− |
| Full model − Proxy only | -0.03 ± 0.07 | −−+−− |
| Proxy only − Frozen backbone + fresh head | -0.49 ± 0.12 | −−−−− |
| Purifier without KL − Frozen backbone + fresh head | -0.51 ± 0.13 | −−−−− |
| Full model − Shuffled teacher, full | +6.29 ± 0.27 | +++++ |
| Purifier without KL − Shuffled teacher, no KL | +8.95 ± 0.44 | +++++ |
| KL effect with true rows − KL effect with shuffled rows | -2.66 ± 0.34 | −−−−− |

## Protocol notes

- Stage 1 schedules come from pilot seed 100 on validation nodes only; study seeds never informed them.
- Shuffled arms reuse the schedule of their true-row counterpart and the November 28 permutation maps.
- Backbones, head grid, head budget and the head-selection rule match the November 27 study.
- Fit statistics compare each representation with the true teacher rows, including shuffled arms.
- Cora and WikiCS test sets were exposed in earlier studies; this is a follow-up, not an untouched benchmark.
