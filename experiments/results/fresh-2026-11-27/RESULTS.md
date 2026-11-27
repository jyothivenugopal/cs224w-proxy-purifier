# Fresh Cora and WikiCS results

Descriptive sample SD across seed means. Each WikiCS seed mean averages all configured splits. Splits share a graph and test nodes; these are not independent datasets. No significance or population-generalization claim is made.

Accuracy uses percent. Paired differences use percentage points. Macro-F1 uses the 0–1 scale.

## Cora / GCN

5 seeds × 1 splits per variant.

| Model | Accuracy, mean ± SD | Macro-F1, mean ± SD | Head rate | Selected epoch at limit | Training reached limit | Mean of run medians, ms |
|---|---:|---:|---:|---:|---:|---:|
| Joint backbone | 80.00 ± 0.57 | 0.7874 ± 0.0060 | — | 0/5 | 0/5 | 1.475 |
| Frozen backbone + fresh head | 79.62 ± 0.67 | 0.7851 ± 0.0083 | 0.01 | 0/5 | 0/5 | 1.505 |
| Proxy only | 80.40 ± 0.76 | 0.7931 ± 0.0092 | 0.01 | 0/5 | 0/5 | 1.721 |
| Purifier without KL | 80.26 ± 1.07 | 0.7905 ± 0.0128 | 0.002 | 0/5 | 1/5 | 3.426 |
| Full model | 80.40 ± 1.36 | 0.7931 ± 0.0149 | 0.002 | 0/5 | 1/5 | 3.350 |

| Paired comparison | Mean ± SD, percentage points |
|---|---:|
| Full model minus Joint backbone | +0.40 ± 1.11 |
| Full model minus Frozen backbone + fresh head | +0.78 ± 1.00 |
| Full model minus Proxy only | -0.00 ± 0.80 |
| Full model minus Purifier without KL | +0.14 ± 0.59 |
| Proxy only minus Frozen backbone + fresh head | +0.78 ± 0.26 |

## Cora / SAGE

5 seeds × 1 splits per variant.

| Model | Accuracy, mean ± SD | Macro-F1, mean ± SD | Head rate | Selected epoch at limit | Training reached limit | Mean of run medians, ms |
|---|---:|---:|---:|---:|---:|---:|
| Joint backbone | 78.60 ± 1.43 | 0.7764 ± 0.0132 | — | 0/5 | 0/5 | 7.320 |
| Frozen backbone + fresh head | 78.40 ± 1.30 | 0.7763 ± 0.0099 | 0.01 | 0/5 | 0/5 | 7.187 |
| Proxy only | 79.12 ± 0.60 | 0.7829 ± 0.0060 | 0.01 | 0/5 | 0/5 | 7.577 |
| Purifier without KL | 78.44 ± 2.03 | 0.7810 ± 0.0194 | 0.01 | 0/5 | 0/5 | 9.299 |
| Full model | 79.08 ± 0.84 | 0.7843 ± 0.0106 | 0.01 | 0/5 | 0/5 | 9.350 |

| Paired comparison | Mean ± SD, percentage points |
|---|---:|
| Full model minus Joint backbone | +0.48 ± 2.12 |
| Full model minus Frozen backbone + fresh head | +0.68 ± 1.95 |
| Full model minus Proxy only | -0.04 ± 1.37 |
| Full model minus Purifier without KL | +0.64 ± 2.40 |
| Proxy only minus Frozen backbone + fresh head | +0.72 ± 0.93 |

## WikiCS / GCN

5 seeds × 20 splits per variant.

| Model | Accuracy, mean ± SD | Macro-F1, mean ± SD | Head rate | Selected epoch at limit | Training reached limit | Mean of run medians, ms |
|---|---:|---:|---:|---:|---:|---:|
| Joint backbone | 78.84 ± 0.10 | 0.7543 ± 0.0015 | — | 0/100 | 0/100 | 48.409 |
| Frozen backbone + fresh head | 78.80 ± 0.08 | 0.7544 ± 0.0017 | 0.0005 | 0/100 | 0/100 | 48.402 |
| Proxy only | 78.82 ± 0.08 | 0.7559 ± 0.0014 | 0.0005 | 0/100 | 0/100 | 49.229 |
| Purifier without KL | 78.11 ± 0.09 | 0.7481 ± 0.0014 | 0.01 | 0/100 | 0/100 | 56.353 |
| Full model | 78.55 ± 0.08 | 0.7555 ± 0.0011 | 0.002 | 17/100 | 47/100 | 56.303 |

| Paired comparison | Mean ± SD, percentage points |
|---|---:|
| Full model minus Joint backbone | -0.29 ± 0.08 |
| Full model minus Frozen backbone + fresh head | -0.26 ± 0.08 |
| Full model minus Proxy only | -0.28 ± 0.02 |
| Full model minus Purifier without KL | +0.44 ± 0.04 |
| Proxy only minus Frozen backbone + fresh head | +0.02 ± 0.07 |

## WikiCS / SAGE

5 seeds × 20 splits per variant.

| Model | Accuracy, mean ± SD | Macro-F1, mean ± SD | Head rate | Selected epoch at limit | Training reached limit | Mean of run medians, ms |
|---|---:|---:|---:|---:|---:|---:|
| Joint backbone | 78.67 ± 0.04 | 0.7511 ± 0.0008 | — | 0/100 | 0/100 | 101.704 |
| Frozen backbone + fresh head | 78.77 ± 0.06 | 0.7543 ± 0.0011 | 0.0005 | 0/100 | 0/100 | 103.628 |
| Proxy only | 78.84 ± 0.08 | 0.7581 ± 0.0012 | 0.0005 | 0/100 | 0/100 | 108.673 |
| Purifier without KL | 77.69 ± 0.13 | 0.7474 ± 0.0020 | 0.002 | 3/100 | 23/100 | 115.106 |
| Full model | 78.20 ± 0.15 | 0.7532 ± 0.0017 | 0.0005 | 0/100 | 0/100 | 113.670 |

| Paired comparison | Mean ± SD, percentage points |
|---|---:|
| Full model minus Joint backbone | -0.48 ± 0.15 |
| Full model minus Frozen backbone + fresh head | -0.58 ± 0.16 |
| Full model minus Proxy only | -0.64 ± 0.13 |
| Full model minus Purifier without KL | +0.51 ± 0.06 |
| Proxy only minus Frozen backbone + fresh head | +0.07 ± 0.05 |

## Interpretation limits

MiniLM is a small sentence encoder. These runs adapt the method; they do not reproduce the paper's Vicuna teacher.
Graph features and edges remain transductive. Teacher alignment uses training nodes only.
Past test results informed the follow-up questions. The new configuration is fixed before this run's test evaluation.
Reaching an epoch limit remains a budget constraint, even when the best checkpoint precedes that limit.
The limit columns describe backbone training for the joint model and classifier training for the other variants.
Alignment uses a fixed 200-epoch schedule. This study does not establish optimal alignment settings or full convergence.
Inference timings cover a warm full-graph forward pass without the teacher, data loading, or preprocessing.
A linear proxy followed by a linear head adds no linear expressivity. Gains alone do not establish transfer of teacher knowledge.
Cora uses the same validation mask for epoch and learning-rate selection; WikiCS uses separate official masks.
These results do not reproduce the separate RelBench experiment.
