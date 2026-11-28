# Follow-up results

Post-hoc follow-up with prior test exposure. Seed SD is descriptive; shared graphs and test nodes are not independent samples.
NumPy recomputes saved prediction scores and summaries. It does not rerun model inference, training, prefix replay, or alignment tensors.

Original source commit: `780bcb8d9b7a8f633e181e93ef9786d29ce1df31`. The compressed summary records every follow-up source hash.
Use the archived verifier/report revision when reproducing this publication.

Candidate counts: {'original': 2520, 'control': 2520, 'budget': 1260}. Saved receipts report 514 refits with exact original-history prefixes.
All original seeds, splits, and head rates remain in each comparison. Teacher-only controls require teacher vectors at inference.
Teacher controls repeated across architectures do not provide independent replications.

## Matched-rate test contrasts

Differences use accuracy percentage points and the 0–1 macro-F1 scale. Values are mean ± seed SD.

| Group | Rate | Contrast | Accuracy | Macro-F1 |
|---|---:|---|---:|---:|
| cora/gcn | 0.0005 | full_minus_probe | +0.720 ± 1.182 | +0.00777 ± 0.01104 |
| cora/gcn | 0.0005 | full_minus_no_kl | +0.160 ± 0.445 | +0.00306 ± 0.00431 |
| cora/gcn | 0.0005 | full_minus_proxy | +0.100 ± 1.221 | +0.00073 ± 0.01076 |
| cora/gcn | 0.0005 | true_minus_shuffled_proxy | +0.060 ± 0.114 | +0.00064 ± 0.00144 |
| cora/gcn | 0.0005 | true_minus_shuffled_full | +0.280 ± 0.239 | +0.00341 ± 0.00303 |
| cora/gcn | 0.0005 | proxy_kl_minus_proxy | +0.000 ± 0.071 | +0.00015 ± 0.00093 |
| cora/gcn | 0.0005 | proxy_kl_minus_full | -0.100 ± 1.217 | -0.00057 ± 0.01083 |
| cora/gcn | 0.0005 | budget_contrast_change | -0.020 ± 0.259 | -0.00048 ± 0.00355 |
| cora/gcn | 0.002 | full_minus_probe | +0.680 ± 1.071 | +0.00712 ± 0.01052 |
| cora/gcn | 0.002 | full_minus_no_kl | +0.140 ± 0.594 | +0.00257 ± 0.00582 |
| cora/gcn | 0.002 | full_minus_proxy | +0.080 ± 1.207 | +0.00017 ± 0.01073 |
| cora/gcn | 0.002 | true_minus_shuffled_proxy | +0.100 ± 0.141 | +0.00115 ± 0.00145 |
| cora/gcn | 0.002 | true_minus_shuffled_full | +0.280 ± 0.303 | +0.00291 ± 0.00387 |
| cora/gcn | 0.002 | proxy_kl_minus_proxy | -0.020 ± 0.045 | -0.00006 ± 0.00054 |
| cora/gcn | 0.002 | proxy_kl_minus_full | -0.100 ± 1.185 | -0.00023 ± 0.01066 |
| cora/gcn | 0.002 | budget_contrast_change | +0.000 ± 0.000 | +0.00000 ± 0.00000 |
| cora/gcn | 0.01 | full_minus_probe | +0.780 ± 0.998 | +0.00807 ± 0.00988 |
| cora/gcn | 0.01 | full_minus_no_kl | +0.140 ± 0.594 | +0.00261 ± 0.00588 |
| cora/gcn | 0.01 | full_minus_proxy | -0.000 ± 0.797 | +0.00000 ± 0.00780 |
| cora/gcn | 0.01 | true_minus_shuffled_proxy | -0.080 ± 0.192 | -0.00085 ± 0.00214 |
| cora/gcn | 0.01 | true_minus_shuffled_full | +0.280 ± 0.303 | +0.00295 ± 0.00394 |
| cora/gcn | 0.01 | proxy_kl_minus_proxy | +0.000 ± 0.071 | +0.00005 ± 0.00084 |
| cora/gcn | 0.01 | proxy_kl_minus_full | +0.000 ± 0.778 | +0.00005 ± 0.00761 |
| cora/gcn | 0.01 | budget_contrast_change | +0.000 ± 0.000 | +0.00000 ± 0.00000 |
| cora/sage | 0.0005 | full_minus_probe | +0.880 ± 2.224 | +0.01064 ± 0.02131 |
| cora/sage | 0.0005 | full_minus_no_kl | +0.760 ± 2.663 | +0.00528 ± 0.02732 |
| cora/sage | 0.0005 | full_minus_proxy | -0.080 ± 1.474 | +0.00141 ± 0.01398 |
| cora/sage | 0.0005 | true_minus_shuffled_proxy | -0.080 ± 0.045 | -0.00087 ± 0.00054 |
| cora/sage | 0.0005 | true_minus_shuffled_full | +0.960 ± 0.647 | +0.00951 ± 0.00656 |
| cora/sage | 0.0005 | proxy_kl_minus_proxy | +0.020 ± 0.045 | +0.00005 ± 0.00037 |
| cora/sage | 0.0005 | proxy_kl_minus_full | +0.100 ± 1.495 | -0.00136 ± 0.01423 |
| cora/sage | 0.0005 | budget_contrast_change | -0.100 ± 0.339 | -0.00184 ± 0.00372 |
| cora/sage | 0.002 | full_minus_probe | +0.720 ± 2.039 | +0.00886 ± 0.01995 |
| cora/sage | 0.002 | full_minus_no_kl | +0.660 ± 2.382 | +0.00348 ± 0.02453 |
| cora/sage | 0.002 | full_minus_proxy | -0.260 ± 1.401 | -0.00068 ± 0.01385 |
| cora/sage | 0.002 | true_minus_shuffled_proxy | -0.040 ± 0.055 | -0.00026 ± 0.00025 |
| cora/sage | 0.002 | true_minus_shuffled_full | +0.680 ± 0.512 | +0.00700 ± 0.00477 |
| cora/sage | 0.002 | proxy_kl_minus_proxy | +0.020 ± 0.045 | +0.00013 ± 0.00029 |
| cora/sage | 0.002 | proxy_kl_minus_full | +0.280 ± 1.417 | +0.00081 ± 0.01393 |
| cora/sage | 0.002 | budget_contrast_change | -0.020 ± 0.045 | -0.00018 ± 0.00039 |
| cora/sage | 0.01 | full_minus_probe | +0.680 ± 1.949 | +0.00810 ± 0.01851 |
| cora/sage | 0.01 | full_minus_no_kl | +0.640 ± 2.396 | +0.00331 ± 0.02464 |
| cora/sage | 0.01 | full_minus_proxy | -0.040 ± 1.367 | +0.00143 ± 0.01410 |
| cora/sage | 0.01 | true_minus_shuffled_proxy | +0.020 ± 0.239 | +0.00034 ± 0.00220 |
| cora/sage | 0.01 | true_minus_shuffled_full | +0.660 ± 0.541 | +0.00682 ± 0.00500 |
| cora/sage | 0.01 | proxy_kl_minus_proxy | +0.020 ± 0.130 | +0.00012 ± 0.00114 |
| cora/sage | 0.01 | proxy_kl_minus_full | +0.060 ± 1.443 | -0.00130 ± 0.01500 |
| cora/sage | 0.01 | budget_contrast_change | +0.000 ± 0.000 | +0.00000 ± 0.00000 |
| wikics/gcn | 0.0005 | full_minus_probe | -0.273 ± 0.074 | +0.00093 ± 0.00105 |
| wikics/gcn | 0.0005 | full_minus_no_kl | +0.429 ± 0.049 | +0.00722 ± 0.00080 |
| wikics/gcn | 0.0005 | full_minus_proxy | -0.294 ± 0.011 | -0.00063 ± 0.00037 |
| wikics/gcn | 0.0005 | true_minus_shuffled_proxy | +0.010 ± 0.007 | +0.00008 ± 0.00011 |
| wikics/gcn | 0.0005 | true_minus_shuffled_full | +0.139 ± 0.048 | +0.00094 ± 0.00038 |
| wikics/gcn | 0.0005 | proxy_kl_minus_proxy | -0.003 ± 0.005 | -0.00004 ± 0.00004 |
| wikics/gcn | 0.0005 | proxy_kl_minus_full | +0.291 ± 0.010 | +0.00059 ± 0.00036 |
| wikics/gcn | 0.0005 | budget_contrast_change | +0.016 ± 0.012 | +0.00023 ± 0.00015 |
| wikics/gcn | 0.002 | full_minus_probe | -0.247 ± 0.079 | +0.00133 ± 0.00121 |
| wikics/gcn | 0.002 | full_minus_no_kl | +0.442 ± 0.043 | +0.00740 ± 0.00069 |
| wikics/gcn | 0.002 | full_minus_proxy | -0.273 ± 0.030 | -0.00029 ± 0.00063 |
| wikics/gcn | 0.002 | true_minus_shuffled_proxy | +0.006 ± 0.008 | +0.00004 ± 0.00009 |
| wikics/gcn | 0.002 | true_minus_shuffled_full | +0.115 ± 0.032 | +0.00077 ± 0.00039 |
| wikics/gcn | 0.002 | proxy_kl_minus_proxy | -0.000 ± 0.005 | +0.00000 ± 0.00005 |
| wikics/gcn | 0.002 | proxy_kl_minus_full | +0.273 ± 0.029 | +0.00029 ± 0.00064 |
| wikics/gcn | 0.002 | budget_contrast_change | -0.000 ± 0.001 | -0.00000 ± 0.00002 |
| wikics/gcn | 0.01 | full_minus_probe | -0.225 ± 0.072 | +0.00221 ± 0.00116 |
| wikics/gcn | 0.01 | full_minus_no_kl | +0.443 ± 0.047 | +0.00742 ± 0.00074 |
| wikics/gcn | 0.01 | full_minus_proxy | -0.134 ± 0.051 | +0.00211 ± 0.00111 |
| wikics/gcn | 0.01 | true_minus_shuffled_proxy | +0.000 ± 0.012 | -0.00004 ± 0.00023 |
| wikics/gcn | 0.01 | true_minus_shuffled_full | +0.115 ± 0.028 | +0.00079 ± 0.00032 |
| wikics/gcn | 0.01 | proxy_kl_minus_proxy | -0.002 ± 0.006 | -0.00004 ± 0.00008 |
| wikics/gcn | 0.01 | proxy_kl_minus_full | +0.132 ± 0.057 | -0.00215 ± 0.00116 |
| wikics/gcn | 0.01 | budget_contrast_change | +0.000 ± 0.000 | +0.00000 ± 0.00000 |
| wikics/sage | 0.0005 | full_minus_probe | -0.575 ± 0.156 | -0.00107 ± 0.00197 |
| wikics/sage | 0.0005 | full_minus_no_kl | +0.509 ± 0.054 | +0.00583 ± 0.00037 |
| wikics/sage | 0.0005 | full_minus_proxy | -0.641 ± 0.134 | -0.00483 ± 0.00107 |
| wikics/sage | 0.0005 | true_minus_shuffled_proxy | -0.006 ± 0.010 | -0.00009 ± 0.00015 |
| wikics/sage | 0.0005 | true_minus_shuffled_full | +0.201 ± 0.023 | +0.00173 ± 0.00013 |
| wikics/sage | 0.0005 | proxy_kl_minus_proxy | -0.002 ± 0.006 | -0.00002 ± 0.00006 |
| wikics/sage | 0.0005 | proxy_kl_minus_full | +0.639 ± 0.138 | +0.00481 ± 0.00107 |
| wikics/sage | 0.0005 | budget_contrast_change | -0.000 ± 0.008 | -0.00003 ± 0.00016 |
| wikics/sage | 0.002 | full_minus_probe | -0.558 ± 0.168 | -0.00066 ± 0.00217 |
| wikics/sage | 0.002 | full_minus_no_kl | +0.506 ± 0.057 | +0.00576 ± 0.00044 |
| wikics/sage | 0.002 | full_minus_proxy | -0.607 ± 0.145 | -0.00419 ± 0.00126 |
| wikics/sage | 0.002 | true_minus_shuffled_proxy | -0.005 ± 0.015 | -0.00009 ± 0.00014 |
| wikics/sage | 0.002 | true_minus_shuffled_full | +0.204 ± 0.017 | +0.00172 ± 0.00011 |
| wikics/sage | 0.002 | proxy_kl_minus_proxy | -0.003 ± 0.005 | -0.00002 ± 0.00006 |
| wikics/sage | 0.002 | proxy_kl_minus_full | +0.605 ± 0.142 | +0.00417 ± 0.00122 |
| wikics/sage | 0.002 | budget_contrast_change | -0.000 ± 0.000 | -0.00000 ± 0.00000 |
| wikics/sage | 0.01 | full_minus_probe | -0.340 ± 0.245 | +0.00391 ± 0.00346 |
| wikics/sage | 0.01 | full_minus_no_kl | +0.459 ± 0.060 | +0.00519 ± 0.00050 |
| wikics/sage | 0.01 | full_minus_proxy | -0.358 ± 0.225 | -0.00093 ± 0.00222 |
| wikics/sage | 0.01 | true_minus_shuffled_proxy | -0.003 ± 0.007 | -0.00001 ± 0.00009 |
| wikics/sage | 0.01 | true_minus_shuffled_full | +0.173 ± 0.039 | +0.00142 ± 0.00048 |
| wikics/sage | 0.01 | proxy_kl_minus_proxy | +0.002 ± 0.007 | +0.00002 ± 0.00008 |
| wikics/sage | 0.01 | proxy_kl_minus_full | +0.360 ± 0.222 | +0.00095 ± 0.00217 |
| wikics/sage | 0.01 | budget_contrast_change | +0.000 ± 0.000 | +0.00000 ± 0.00000 |

Budget contrast change means (full minus no-KL at the extended budget) minus the original contrast at the same rate.
Unaffected pairs reuse original heads. All rows remain in the comparison; rates were not selected from these test results.

## Separately selected pipelines

Control rates use their frozen validation choices. Budget rows keep the original pipeline rate.

| Group | Pipeline | Rate | Test accuracy | Test macro-F1 | Selected cap hits |
|---|---|---:|---:|---:|---:|
| cora/gcn | original/probe | 0.01 | 79.620 ± 0.669 | 0.78508 ± 0.00831 | 0 |
| cora/gcn | original/proxy | 0.01 | 80.400 ± 0.762 | 0.79314 ± 0.00922 | 0 |
| cora/gcn | original/purifier | 0.002 | 80.260 ± 1.074 | 0.79053 ± 0.01282 | 1 |
| cora/gcn | original/full | 0.002 | 80.400 ± 1.358 | 0.79311 ± 0.01492 | 1 |
| cora/gcn | control/shuffled_proxy | 0.01 | 80.480 ± 0.712 | 0.79399 ± 0.00865 | 0 |
| cora/gcn | control/shuffled_full | 0.01 | 80.120 ± 1.252 | 0.79020 ± 0.01251 | 0 |
| cora/gcn | control/proxy_kl | 0.01 | 80.400 ± 0.752 | 0.79319 ± 0.00897 | 0 |
| cora/gcn | control/teacher | 0.0005 | 74.780 ± 0.045 | 0.72319 ± 0.00040 | 5 |
| cora/gcn | budget/purifier | 0.002 | 80.260 ± 1.074 | 0.79053 ± 0.01282 | 0 |
| cora/gcn | budget/full | 0.002 | 80.400 ± 1.358 | 0.79311 ± 0.01492 | 0 |
| cora/sage | original/probe | 0.01 | 78.400 ± 1.304 | 0.77625 ± 0.00992 | 0 |
| cora/sage | original/proxy | 0.01 | 79.120 ± 0.602 | 0.78292 ± 0.00595 | 0 |
| cora/sage | original/purifier | 0.01 | 78.440 ± 2.026 | 0.78104 ± 0.01936 | 0 |
| cora/sage | original/full | 0.01 | 79.080 ± 0.838 | 0.78435 ± 0.01062 | 0 |
| cora/sage | control/shuffled_proxy | 0.01 | 79.100 ± 0.831 | 0.78258 ± 0.00701 | 0 |
| cora/sage | control/shuffled_full | 0.01 | 78.420 ± 1.176 | 0.77753 ± 0.01211 | 0 |
| cora/sage | control/proxy_kl | 0.01 | 79.140 ± 0.709 | 0.78304 ± 0.00701 | 0 |
| cora/sage | control/teacher | 0.0005 | 74.780 ± 0.045 | 0.72319 ± 0.00040 | 5 |
| cora/sage | budget/purifier | 0.01 | 78.440 ± 2.026 | 0.78104 ± 0.01936 | 0 |
| cora/sage | budget/full | 0.01 | 79.080 ± 0.838 | 0.78435 ± 0.01062 | 0 |
| wikics/gcn | original/probe | 0.0005 | 78.804 ± 0.081 | 0.75436 ± 0.00166 | 0 |
| wikics/gcn | original/proxy | 0.0005 | 78.824 ± 0.081 | 0.75593 ± 0.00139 | 0 |
| wikics/gcn | original/purifier | 0.01 | 78.107 ± 0.094 | 0.74812 ± 0.00141 | 0 |
| wikics/gcn | original/full | 0.002 | 78.549 ± 0.082 | 0.75552 ± 0.00113 | 47 |
| wikics/gcn | control/shuffled_proxy | 0.0005 | 78.815 ± 0.077 | 0.75585 ± 0.00130 | 0 |
| wikics/gcn | control/shuffled_full | 0.01 | 78.435 ± 0.092 | 0.75475 ± 0.00118 | 0 |
| wikics/gcn | control/proxy_kl | 0.0005 | 78.821 ± 0.081 | 0.75589 ± 0.00137 | 0 |
| wikics/gcn | control/teacher | 0.002 | 72.969 ± 0.001 | 0.69370 ± 0.00001 | 61 |
| wikics/gcn | budget/purifier | 0.01 | 78.107 ± 0.094 | 0.74812 ± 0.00141 | 0 |
| wikics/gcn | budget/full | 0.002 | 78.548 ± 0.081 | 0.75552 ± 0.00112 | 0 |
| wikics/sage | original/probe | 0.0005 | 78.772 ± 0.063 | 0.75430 ± 0.00107 | 0 |
| wikics/sage | original/proxy | 0.0005 | 78.837 ± 0.079 | 0.75805 ± 0.00116 | 0 |
| wikics/sage | original/purifier | 0.002 | 77.688 ± 0.131 | 0.74742 ± 0.00197 | 23 |
| wikics/sage | original/full | 0.0005 | 78.196 ± 0.154 | 0.75322 ± 0.00169 | 0 |
| wikics/sage | control/shuffled_proxy | 0.0005 | 78.843 ± 0.077 | 0.75814 ± 0.00110 | 0 |
| wikics/sage | control/shuffled_full | 0.002 | 77.991 ± 0.166 | 0.75146 ± 0.00178 | 1 |
| wikics/sage | control/proxy_kl | 0.0005 | 78.835 ± 0.077 | 0.75803 ± 0.00112 | 0 |
| wikics/sage | control/teacher | 0.002 | 72.969 ± 0.001 | 0.69370 ± 0.00001 | 61 |
| wikics/sage | budget/purifier | 0.002 | 77.688 ± 0.131 | 0.74742 ± 0.00197 | 0 |
| wikics/sage | budget/full | 0.0005 | 78.196 ± 0.154 | 0.75322 ± 0.00169 | 0 |

## Alignment on nontraining nodes

These evaluation-mode statistics come from saved producer records. The compact verifier cannot recompute them without tensors.

| Group | Variant/state | Summed-feature MSE | Mean cosine |
|---|---|---:|---:|
| cora/gcn | train_mean/baseline | 0.82189 | 0.42382 |
| cora/gcn | proxy/trained | 4.18717 | 0.09951 |
| cora/gcn | proxy/initial | 18.89543 | 0.01271 |
| cora/gcn | purifier/trained | 0.96136 | 0.38545 |
| cora/gcn | purifier/initial | 20.43326 | 0.01022 |
| cora/gcn | full/trained | 1.15552 | 0.31534 |
| cora/gcn | full/initial | 20.43326 | 0.01022 |
| cora/sage | train_mean/baseline | 0.82189 | 0.42382 |
| cora/sage | proxy/trained | 9.49678 | 0.05320 |
| cora/sage | proxy/initial | 55.14114 | -0.01207 |
| cora/sage | purifier/trained | 1.26437 | 0.29319 |
| cora/sage | purifier/initial | 59.75036 | -0.01323 |
| cora/sage | full/trained | 1.63649 | 0.22312 |
| cora/sage | full/initial | 59.75036 | -0.01323 |
| wikics/gcn | train_mean/baseline | 0.78433 | 0.46442 |
| wikics/gcn | proxy/trained | 14.12606 | 0.05489 |
| wikics/gcn | proxy/initial | 62.04535 | 0.00386 |
| wikics/gcn | purifier/trained | 1.89891 | 0.27742 |
| wikics/gcn | purifier/initial | 66.86992 | -0.00309 |
| wikics/gcn | full/trained | 3.08736 | 0.18747 |
| wikics/gcn | full/initial | 66.86992 | -0.00309 |
| wikics/sage | train_mean/baseline | 0.78433 | 0.46442 |
| wikics/sage | proxy/trained | 35.37807 | 0.03225 |
| wikics/sage | proxy/initial | 169.22590 | 0.00193 |
| wikics/sage | purifier/trained | 3.32023 | 0.18957 |
| wikics/sage | purifier/initial | 181.77594 | -0.00424 |
| wikics/sage | full/trained | 5.86872 | 0.12602 |
| wikics/sage | full/initial | 181.77594 | -0.00424 |

The compressed evidence retains all classification pools. The summary includes validation/test contrasts and all alignment pools.
The saved diagnostics directory covers class-level errors, timing dispersion, and logged training losses.
