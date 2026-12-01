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
| cora/gcn | 0.0005 | shuffled_full_minus_true_no_kl | -0.120 ± 0.370 | -0.00035 ± 0.00191 |
| cora/gcn | 0.0005 | budget_contrast_change | -0.020 ± 0.259 | -0.00048 ± 0.00355 |
| cora/gcn | 0.002 | full_minus_probe | +0.680 ± 1.071 | +0.00712 ± 0.01052 |
| cora/gcn | 0.002 | full_minus_no_kl | +0.140 ± 0.594 | +0.00257 ± 0.00582 |
| cora/gcn | 0.002 | full_minus_proxy | +0.080 ± 1.207 | +0.00017 ± 0.01073 |
| cora/gcn | 0.002 | true_minus_shuffled_proxy | +0.100 ± 0.141 | +0.00115 ± 0.00145 |
| cora/gcn | 0.002 | true_minus_shuffled_full | +0.280 ± 0.303 | +0.00291 ± 0.00387 |
| cora/gcn | 0.002 | proxy_kl_minus_proxy | -0.020 ± 0.045 | -0.00006 ± 0.00054 |
| cora/gcn | 0.002 | proxy_kl_minus_full | -0.100 ± 1.185 | -0.00023 ± 0.01066 |
| cora/gcn | 0.002 | shuffled_full_minus_true_no_kl | -0.140 ± 0.498 | -0.00034 ± 0.00387 |
| cora/gcn | 0.002 | budget_contrast_change | +0.000 ± 0.000 | +0.00000 ± 0.00000 |
| cora/gcn | 0.01 | full_minus_probe | +0.780 ± 0.998 | +0.00807 ± 0.00988 |
| cora/gcn | 0.01 | full_minus_no_kl | +0.140 ± 0.594 | +0.00261 ± 0.00588 |
| cora/gcn | 0.01 | full_minus_proxy | -0.000 ± 0.797 | +0.00000 ± 0.00780 |
| cora/gcn | 0.01 | true_minus_shuffled_proxy | -0.080 ± 0.192 | -0.00085 ± 0.00214 |
| cora/gcn | 0.01 | true_minus_shuffled_full | +0.280 ± 0.303 | +0.00295 ± 0.00394 |
| cora/gcn | 0.01 | proxy_kl_minus_proxy | +0.000 ± 0.071 | +0.00005 ± 0.00084 |
| cora/gcn | 0.01 | proxy_kl_minus_full | +0.000 ± 0.778 | +0.00005 ± 0.00761 |
| cora/gcn | 0.01 | shuffled_full_minus_true_no_kl | -0.140 ± 0.498 | -0.00034 ± 0.00387 |
| cora/gcn | 0.01 | budget_contrast_change | +0.000 ± 0.000 | +0.00000 ± 0.00000 |
| cora/sage | 0.0005 | full_minus_probe | +0.880 ± 2.224 | +0.01064 ± 0.02131 |
| cora/sage | 0.0005 | full_minus_no_kl | +0.760 ± 2.663 | +0.00528 ± 0.02732 |
| cora/sage | 0.0005 | full_minus_proxy | -0.080 ± 1.474 | +0.00141 ± 0.01398 |
| cora/sage | 0.0005 | true_minus_shuffled_proxy | -0.080 ± 0.045 | -0.00087 ± 0.00054 |
| cora/sage | 0.0005 | true_minus_shuffled_full | +0.960 ± 0.647 | +0.00951 ± 0.00656 |
| cora/sage | 0.0005 | proxy_kl_minus_proxy | +0.020 ± 0.045 | +0.00005 ± 0.00037 |
| cora/sage | 0.0005 | proxy_kl_minus_full | +0.100 ± 1.495 | -0.00136 ± 0.01423 |
| cora/sage | 0.0005 | shuffled_full_minus_true_no_kl | -0.200 ± 2.705 | -0.00423 ± 0.02665 |
| cora/sage | 0.0005 | budget_contrast_change | -0.100 ± 0.339 | -0.00184 ± 0.00372 |
| cora/sage | 0.002 | full_minus_probe | +0.720 ± 2.039 | +0.00886 ± 0.01995 |
| cora/sage | 0.002 | full_minus_no_kl | +0.660 ± 2.382 | +0.00348 ± 0.02453 |
| cora/sage | 0.002 | full_minus_proxy | -0.260 ± 1.401 | -0.00068 ± 0.01385 |
| cora/sage | 0.002 | true_minus_shuffled_proxy | -0.040 ± 0.055 | -0.00026 ± 0.00025 |
| cora/sage | 0.002 | true_minus_shuffled_full | +0.680 ± 0.512 | +0.00700 ± 0.00477 |
| cora/sage | 0.002 | proxy_kl_minus_proxy | +0.020 ± 0.045 | +0.00013 ± 0.00029 |
| cora/sage | 0.002 | proxy_kl_minus_full | +0.280 ± 1.417 | +0.00081 ± 0.01393 |
| cora/sage | 0.002 | shuffled_full_minus_true_no_kl | -0.020 ± 2.464 | -0.00352 ± 0.02442 |
| cora/sage | 0.002 | budget_contrast_change | -0.020 ± 0.045 | -0.00018 ± 0.00039 |
| cora/sage | 0.01 | full_minus_probe | +0.680 ± 1.949 | +0.00810 ± 0.01851 |
| cora/sage | 0.01 | full_minus_no_kl | +0.640 ± 2.396 | +0.00331 ± 0.02464 |
| cora/sage | 0.01 | full_minus_proxy | -0.040 ± 1.367 | +0.00143 ± 0.01410 |
| cora/sage | 0.01 | true_minus_shuffled_proxy | +0.020 ± 0.239 | +0.00034 ± 0.00220 |
| cora/sage | 0.01 | true_minus_shuffled_full | +0.660 ± 0.541 | +0.00682 ± 0.00500 |
| cora/sage | 0.01 | proxy_kl_minus_proxy | +0.020 ± 0.130 | +0.00012 ± 0.00114 |
| cora/sage | 0.01 | proxy_kl_minus_full | +0.060 ± 1.443 | -0.00130 ± 0.01500 |
| cora/sage | 0.01 | shuffled_full_minus_true_no_kl | -0.020 ± 2.464 | -0.00352 ± 0.02442 |
| cora/sage | 0.01 | budget_contrast_change | +0.000 ± 0.000 | +0.00000 ± 0.00000 |
| wikics/gcn | 0.0005 | full_minus_probe | -0.273 ± 0.074 | +0.00093 ± 0.00105 |
| wikics/gcn | 0.0005 | full_minus_no_kl | +0.429 ± 0.049 | +0.00722 ± 0.00080 |
| wikics/gcn | 0.0005 | full_minus_proxy | -0.294 ± 0.011 | -0.00063 ± 0.00037 |
| wikics/gcn | 0.0005 | true_minus_shuffled_proxy | +0.010 ± 0.007 | +0.00008 ± 0.00011 |
| wikics/gcn | 0.0005 | true_minus_shuffled_full | +0.139 ± 0.048 | +0.00094 ± 0.00038 |
| wikics/gcn | 0.0005 | proxy_kl_minus_proxy | -0.003 ± 0.005 | -0.00004 ± 0.00004 |
| wikics/gcn | 0.0005 | proxy_kl_minus_full | +0.291 ± 0.010 | +0.00059 ± 0.00036 |
| wikics/gcn | 0.0005 | shuffled_full_minus_true_no_kl | +0.290 ± 0.085 | +0.00629 ± 0.00087 |
| wikics/gcn | 0.0005 | budget_contrast_change | +0.016 ± 0.012 | +0.00023 ± 0.00015 |
| wikics/gcn | 0.002 | full_minus_probe | -0.247 ± 0.079 | +0.00133 ± 0.00121 |
| wikics/gcn | 0.002 | full_minus_no_kl | +0.442 ± 0.043 | +0.00740 ± 0.00069 |
| wikics/gcn | 0.002 | full_minus_proxy | -0.273 ± 0.030 | -0.00029 ± 0.00063 |
| wikics/gcn | 0.002 | true_minus_shuffled_proxy | +0.006 ± 0.008 | +0.00004 ± 0.00009 |
| wikics/gcn | 0.002 | true_minus_shuffled_full | +0.115 ± 0.032 | +0.00077 ± 0.00039 |
| wikics/gcn | 0.002 | proxy_kl_minus_proxy | -0.000 ± 0.005 | +0.00000 ± 0.00005 |
| wikics/gcn | 0.002 | proxy_kl_minus_full | +0.273 ± 0.029 | +0.00029 ± 0.00064 |
| wikics/gcn | 0.002 | shuffled_full_minus_true_no_kl | +0.328 ± 0.072 | +0.00663 ± 0.00101 |
| wikics/gcn | 0.002 | budget_contrast_change | -0.000 ± 0.001 | -0.00000 ± 0.00002 |
| wikics/gcn | 0.01 | full_minus_probe | -0.225 ± 0.072 | +0.00221 ± 0.00116 |
| wikics/gcn | 0.01 | full_minus_no_kl | +0.443 ± 0.047 | +0.00742 ± 0.00074 |
| wikics/gcn | 0.01 | full_minus_proxy | -0.134 ± 0.051 | +0.00211 ± 0.00111 |
| wikics/gcn | 0.01 | true_minus_shuffled_proxy | +0.000 ± 0.012 | -0.00004 ± 0.00023 |
| wikics/gcn | 0.01 | true_minus_shuffled_full | +0.115 ± 0.028 | +0.00079 ± 0.00032 |
| wikics/gcn | 0.01 | proxy_kl_minus_proxy | -0.002 ± 0.006 | -0.00004 ± 0.00008 |
| wikics/gcn | 0.01 | proxy_kl_minus_full | +0.132 ± 0.057 | -0.00215 ± 0.00116 |
| wikics/gcn | 0.01 | shuffled_full_minus_true_no_kl | +0.328 ± 0.072 | +0.00663 ± 0.00101 |
| wikics/gcn | 0.01 | budget_contrast_change | +0.000 ± 0.000 | +0.00000 ± 0.00000 |
| wikics/sage | 0.0005 | full_minus_probe | -0.575 ± 0.156 | -0.00107 ± 0.00197 |
| wikics/sage | 0.0005 | full_minus_no_kl | +0.509 ± 0.054 | +0.00583 ± 0.00037 |
| wikics/sage | 0.0005 | full_minus_proxy | -0.641 ± 0.134 | -0.00483 ± 0.00107 |
| wikics/sage | 0.0005 | true_minus_shuffled_proxy | -0.006 ± 0.010 | -0.00009 ± 0.00015 |
| wikics/sage | 0.0005 | true_minus_shuffled_full | +0.201 ± 0.023 | +0.00173 ± 0.00013 |
| wikics/sage | 0.0005 | proxy_kl_minus_proxy | -0.002 ± 0.006 | -0.00002 ± 0.00006 |
| wikics/sage | 0.0005 | proxy_kl_minus_full | +0.639 ± 0.138 | +0.00481 ± 0.00107 |
| wikics/sage | 0.0005 | shuffled_full_minus_true_no_kl | +0.308 ± 0.063 | +0.00410 ± 0.00027 |
| wikics/sage | 0.0005 | budget_contrast_change | -0.000 ± 0.008 | -0.00003 ± 0.00016 |
| wikics/sage | 0.002 | full_minus_probe | -0.558 ± 0.168 | -0.00066 ± 0.00217 |
| wikics/sage | 0.002 | full_minus_no_kl | +0.506 ± 0.057 | +0.00576 ± 0.00044 |
| wikics/sage | 0.002 | full_minus_proxy | -0.607 ± 0.145 | -0.00419 ± 0.00126 |
| wikics/sage | 0.002 | true_minus_shuffled_proxy | -0.005 ± 0.015 | -0.00009 ± 0.00014 |
| wikics/sage | 0.002 | true_minus_shuffled_full | +0.204 ± 0.017 | +0.00172 ± 0.00011 |
| wikics/sage | 0.002 | proxy_kl_minus_proxy | -0.003 ± 0.005 | -0.00002 ± 0.00006 |
| wikics/sage | 0.002 | proxy_kl_minus_full | +0.605 ± 0.142 | +0.00417 ± 0.00122 |
| wikics/sage | 0.002 | shuffled_full_minus_true_no_kl | +0.303 ± 0.063 | +0.00404 ± 0.00039 |
| wikics/sage | 0.002 | budget_contrast_change | -0.000 ± 0.000 | -0.00000 ± 0.00000 |
| wikics/sage | 0.01 | full_minus_probe | -0.340 ± 0.245 | +0.00391 ± 0.00346 |
| wikics/sage | 0.01 | full_minus_no_kl | +0.459 ± 0.060 | +0.00519 ± 0.00050 |
| wikics/sage | 0.01 | full_minus_proxy | -0.358 ± 0.225 | -0.00093 ± 0.00222 |
| wikics/sage | 0.01 | true_minus_shuffled_proxy | -0.003 ± 0.007 | -0.00001 ± 0.00009 |
| wikics/sage | 0.01 | true_minus_shuffled_full | +0.173 ± 0.039 | +0.00142 ± 0.00048 |
| wikics/sage | 0.01 | proxy_kl_minus_proxy | +0.002 ± 0.007 | +0.00002 ± 0.00008 |
| wikics/sage | 0.01 | proxy_kl_minus_full | +0.360 ± 0.222 | +0.00095 ± 0.00217 |
| wikics/sage | 0.01 | shuffled_full_minus_true_no_kl | +0.287 ± 0.027 | +0.00378 ± 0.00026 |
| wikics/sage | 0.01 | budget_contrast_change | +0.000 ± 0.000 | +0.00000 ± 0.00000 |

Budget contrast change means (full minus no-KL at the extended budget) minus the original contrast at the same rate.
Unaffected pairs reuse original heads. All rows remain in the comparison; rates were not selected from these test results.

Shuffled full minus true no-KL is descriptive. Without shuffled no-KL, it cannot identify a fraction of the KL effect.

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

## Cap hits at every rate

Each cell shows cap hits / jobs (best epoch at cap). Budget rows include unchanged heads that were reused.

| Group | Pipeline | 0.0005 | 0.002 | 0.01 |
|---|---|---:|---:|---:|
| cora/gcn | original/probe | 0/5 (0 best) | 0/5 (0 best) | 0/5 (0 best) |
| cora/gcn | original/proxy | 0/5 (0 best) | 0/5 (0 best) | 0/5 (0 best) |
| cora/gcn | original/purifier | 5/5 (5 best) | 1/5 (0 best) | 0/5 (0 best) |
| cora/gcn | original/full | 3/5 (3 best) | 1/5 (0 best) | 0/5 (0 best) |
| cora/gcn | control/shuffled_proxy | 0/5 (0 best) | 0/5 (0 best) | 0/5 (0 best) |
| cora/gcn | control/shuffled_full | 5/5 (5 best) | 5/5 (3 best) | 0/5 (0 best) |
| cora/gcn | control/proxy_kl | 0/5 (0 best) | 0/5 (0 best) | 0/5 (0 best) |
| cora/gcn | control/teacher | 5/5 (4 best) | 0/5 (0 best) | 0/5 (0 best) |
| cora/gcn | budget/purifier | 0/5 (0 best) | 0/5 (0 best) | 0/5 (0 best) |
| cora/gcn | budget/full | 1/5 (0 best) | 0/5 (0 best) | 0/5 (0 best) |
| cora/sage | original/probe | 0/5 (0 best) | 0/5 (0 best) | 0/5 (0 best) |
| cora/sage | original/proxy | 0/5 (0 best) | 0/5 (0 best) | 0/5 (0 best) |
| cora/sage | original/purifier | 5/5 (5 best) | 2/5 (1 best) | 0/5 (0 best) |
| cora/sage | original/full | 5/5 (5 best) | 3/5 (2 best) | 0/5 (0 best) |
| cora/sage | control/shuffled_proxy | 0/5 (0 best) | 0/5 (0 best) | 0/5 (0 best) |
| cora/sage | control/shuffled_full | 5/5 (5 best) | 5/5 (4 best) | 0/5 (0 best) |
| cora/sage | control/proxy_kl | 0/5 (0 best) | 0/5 (0 best) | 0/5 (0 best) |
| cora/sage | control/teacher | 5/5 (4 best) | 0/5 (0 best) | 0/5 (0 best) |
| cora/sage | budget/purifier | 1/5 (0 best) | 0/5 (0 best) | 0/5 (0 best) |
| cora/sage | budget/full | 3/5 (0 best) | 0/5 (0 best) | 0/5 (0 best) |
| wikics/gcn | original/probe | 0/100 (0 best) | 0/100 (0 best) | 0/100 (0 best) |
| wikics/gcn | original/proxy | 0/100 (0 best) | 0/100 (0 best) | 0/100 (0 best) |
| wikics/gcn | original/purifier | 100/100 (100 best) | 28/100 (1 best) | 0/100 (0 best) |
| wikics/gcn | original/full | 80/100 (77 best) | 47/100 (17 best) | 0/100 (0 best) |
| wikics/gcn | control/shuffled_proxy | 0/100 (0 best) | 0/100 (0 best) | 0/100 (0 best) |
| wikics/gcn | control/shuffled_full | 100/100 (99 best) | 89/100 (46 best) | 0/100 (0 best) |
| wikics/gcn | control/proxy_kl | 0/100 (0 best) | 0/100 (0 best) | 0/100 (0 best) |
| wikics/gcn | control/teacher | 100/100 (100 best) | 61/100 (3 best) | 0/100 (0 best) |
| wikics/gcn | budget/purifier | 8/100 (0 best) | 0/100 (0 best) | 0/100 (0 best) |
| wikics/gcn | budget/full | 47/100 (18 best) | 0/100 (0 best) | 0/100 (0 best) |
| wikics/sage | original/probe | 0/100 (0 best) | 0/100 (0 best) | 0/100 (0 best) |
| wikics/sage | original/proxy | 0/100 (0 best) | 0/100 (0 best) | 0/100 (0 best) |
| wikics/sage | original/purifier | 59/100 (57 best) | 23/100 (3 best) | 0/100 (0 best) |
| wikics/sage | original/full | 0/100 (0 best) | 0/100 (0 best) | 0/100 (0 best) |
| wikics/sage | control/shuffled_proxy | 0/100 (0 best) | 0/100 (0 best) | 0/100 (0 best) |
| wikics/sage | control/shuffled_full | 2/100 (2 best) | 1/100 (1 best) | 0/100 (0 best) |
| wikics/sage | control/proxy_kl | 0/100 (0 best) | 0/100 (0 best) | 0/100 (0 best) |
| wikics/sage | control/teacher | 100/100 (100 best) | 61/100 (3 best) | 0/100 (0 best) |
| wikics/sage | budget/purifier | 10/100 (1 best) | 0/100 (0 best) | 0/100 (0 best) |
| wikics/sage | budget/full | 0/100 (0 best) | 0/100 (0 best) | 0/100 (0 best) |

## Alignment on training and nontraining nodes

These evaluation-mode statistics come from saved producer records. The compact verifier cannot recompute them without tensors.
Values average splits within each seed, then average seed means. Norm SD is the recorded within-pool SD, averaged in the same way.

| Group | Variant/state | Pool | Summed-feature MSE | Mean cosine | Mean norm | Norm SD | Feature variance | Teacher variance |
|---|---|---|---:|---:|---:|---:|---:|---:|
| cora/gcn | train_mean/baseline | train | 0.78594 | 0.46266 | 0.46266 | 0.00000 | 0.00000 | 0.00205 |
| cora/gcn | train_mean/baseline | nontrain | 0.82189 | 0.42382 | 0.46266 | 0.00000 | 0.00000 | 0.00212 |
| cora/gcn | proxy/trained | train | 5.59953 | 0.10188 | 2.18647 | 0.45338 | 0.01005 | 0.00205 |
| cora/gcn | proxy/trained | nontrain | 4.18717 | 0.09951 | 1.80446 | 0.51300 | 0.00599 | 0.00212 |
| cora/gcn | proxy/initial | train | 24.43636 | 0.01010 | 4.72537 | 0.95076 | 0.02662 | 0.00205 |
| cora/gcn | proxy/initial | nontrain | 18.89543 | 0.01271 | 4.10582 | 0.97684 | 0.01595 | 0.00212 |
| cora/gcn | purifier/trained | train | 0.79983 | 0.50239 | 0.68846 | 0.13775 | 0.00076 | 0.00205 |
| cora/gcn | purifier/trained | nontrain | 0.96136 | 0.38545 | 0.66212 | 0.17289 | 0.00069 | 0.00212 |
| cora/gcn | purifier/initial | train | 26.41143 | 0.00676 | 4.91652 | 0.98681 | 0.02806 | 0.00205 |
| cora/gcn | purifier/initial | nontrain | 20.43326 | 0.01022 | 4.27671 | 1.00768 | 0.01685 | 0.00212 |
| cora/gcn | full/trained | train | 1.09568 | 0.38721 | 0.83767 | 0.18683 | 0.00139 | 0.00205 |
| cora/gcn | full/trained | nontrain | 1.15552 | 0.31534 | 0.76634 | 0.21299 | 0.00108 | 0.00212 |
| cora/gcn | full/initial | train | 26.41143 | 0.00676 | 4.91652 | 0.98681 | 0.02806 | 0.00205 |
| cora/gcn | full/initial | nontrain | 20.43326 | 0.01022 | 4.27671 | 1.00768 | 0.01685 | 0.00212 |
| cora/sage | train_mean/baseline | train | 0.78594 | 0.46266 | 0.46266 | 0.00000 | 0.00000 | 0.00205 |
| cora/sage | train_mean/baseline | nontrain | 0.82189 | 0.42382 | 0.46266 | 0.00000 | 0.00000 | 0.00212 |
| cora/sage | proxy/trained | train | 15.48309 | 0.05348 | 3.76042 | 0.60373 | 0.03112 | 0.00205 |
| cora/sage | proxy/trained | nontrain | 9.49678 | 0.05320 | 2.86437 | 0.65278 | 0.01512 | 0.00212 |
| cora/sage | proxy/initial | train | 77.95906 | -0.01152 | 8.52001 | 1.38262 | 0.08767 | 0.00205 |
| cora/sage | proxy/initial | nontrain | 55.14114 | -0.01207 | 7.16071 | 1.14612 | 0.04247 | 0.00212 |
| cora/sage | purifier/trained | train | 0.98246 | 0.43428 | 0.80803 | 0.14034 | 0.00121 | 0.00205 |
| cora/sage | purifier/trained | nontrain | 1.26437 | 0.29319 | 0.84635 | 0.14721 | 0.00120 | 0.00212 |
| cora/sage | purifier/initial | train | 83.79561 | -0.01303 | 8.84527 | 1.39359 | 0.09130 | 0.00205 |
| cora/sage | purifier/initial | nontrain | 59.75036 | -0.01323 | 7.46393 | 1.16841 | 0.04445 | 0.00212 |
| cora/sage | full/trained | train | 1.67386 | 0.28988 | 1.10304 | 0.22094 | 0.00279 | 0.00205 |
| cora/sage | full/trained | nontrain | 1.63649 | 0.22312 | 1.01360 | 0.17579 | 0.00189 | 0.00212 |
| cora/sage | full/initial | train | 83.79561 | -0.01303 | 8.84527 | 1.39359 | 0.09130 | 0.00205 |
| cora/sage | full/initial | nontrain | 59.75036 | -0.01323 | 7.46393 | 1.16841 | 0.04445 | 0.00212 |
| wikics/gcn | train_mean/baseline | train | 0.78363 | 0.46514 | 0.46514 | 0.00000 | 0.00000 | 0.00204 |
| wikics/gcn | train_mean/baseline | nontrain | 0.78433 | 0.46442 | 0.46514 | 0.00000 | 0.00000 | 0.00204 |
| wikics/gcn | proxy/trained | train | 14.17687 | 0.05593 | 3.32017 | 1.56265 | 0.03007 | 0.00204 |
| wikics/gcn | proxy/trained | nontrain | 14.12606 | 0.05489 | 3.31133 | 1.56365 | 0.02991 | 0.00204 |
| wikics/gcn | proxy/initial | train | 62.71611 | 0.00405 | 7.06026 | 3.39338 | 0.09434 | 0.00204 |
| wikics/gcn | proxy/initial | nontrain | 62.04535 | 0.00386 | 7.02536 | 3.37282 | 0.09299 | 0.00204 |
| wikics/gcn | purifier/trained | train | 1.71332 | 0.29420 | 1.06940 | 0.41340 | 0.00290 | 0.00204 |
| wikics/gcn | purifier/trained | nontrain | 1.89891 | 0.27742 | 1.10575 | 0.49819 | 0.00330 | 0.00204 |
| wikics/gcn | purifier/initial | train | 67.59960 | -0.00274 | 7.33388 | 3.51242 | 0.09965 | 0.00204 |
| wikics/gcn | purifier/initial | nontrain | 66.86992 | -0.00309 | 7.29765 | 3.49019 | 0.09822 | 0.00204 |
| wikics/gcn | full/trained | train | 2.90190 | 0.19500 | 1.42415 | 0.62475 | 0.00577 | 0.00204 |
| wikics/gcn | full/trained | nontrain | 3.08736 | 0.18747 | 1.45268 | 0.68960 | 0.00620 | 0.00204 |
| wikics/gcn | full/initial | train | 67.59960 | -0.00274 | 7.33388 | 3.51242 | 0.09965 | 0.00204 |
| wikics/gcn | full/initial | nontrain | 66.86992 | -0.00309 | 7.29765 | 3.49019 | 0.09822 | 0.00204 |
| wikics/sage | train_mean/baseline | train | 0.78363 | 0.46514 | 0.46514 | 0.00000 | 0.00000 | 0.00204 |
| wikics/sage | train_mean/baseline | nontrain | 0.78433 | 0.46442 | 0.46514 | 0.00000 | 0.00000 | 0.00204 |
| wikics/sage | proxy/trained | train | 37.13657 | 0.03253 | 5.70268 | 1.93978 | 0.08097 | 0.00204 |
| wikics/sage | proxy/trained | nontrain | 35.37807 | 0.03225 | 5.54832 | 1.93798 | 0.07690 | 0.00204 |
| wikics/sage | proxy/initial | train | 177.90266 | 0.00206 | 12.20261 | 5.17067 | 0.26288 | 0.00204 |
| wikics/sage | proxy/initial | nontrain | 169.22590 | 0.00193 | 11.86500 | 5.13938 | 0.24981 | 0.00204 |
| wikics/sage | purifier/trained | train | 3.22417 | 0.20240 | 1.62325 | 0.44955 | 0.00687 | 0.00204 |
| wikics/sage | purifier/trained | nontrain | 3.32023 | 0.18957 | 1.63615 | 0.46813 | 0.00700 | 0.00204 |
| wikics/sage | purifier/initial | train | 191.07055 | -0.00387 | 12.64981 | 5.34414 | 0.27811 | 0.00204 |
| wikics/sage | purifier/initial | nontrain | 181.77594 | -0.00424 | 12.30097 | 5.31183 | 0.26432 | 0.00204 |
| wikics/sage | full/trained | train | 5.90712 | 0.13119 | 2.22650 | 0.69151 | 0.01363 | 0.00204 |
| wikics/sage | full/trained | nontrain | 5.86872 | 0.12602 | 2.21243 | 0.69256 | 0.01344 | 0.00204 |
| wikics/sage | full/initial | train | 191.07055 | -0.00387 | 12.64981 | 5.34414 | 0.27811 | 0.00204 |
| wikics/sage | full/initial | nontrain | 181.77594 | -0.00424 | 12.30097 | 5.31183 | 0.26432 | 0.00204 |

The compressed evidence retains all classification pools. The summary includes validation/test contrasts and all alignment pools.
The saved diagnostics directory covers class-level errors, timing dispersion, and logged training losses.
