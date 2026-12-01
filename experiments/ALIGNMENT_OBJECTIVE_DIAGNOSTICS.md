# Saved KL and joint-functional diagnostics

No new benchmark inference, scoring, or training. We derived values from the existing summary and checked the loss reductions against frozen source.

`instance_loss` sums squared errors over feature coordinates, then averages nodes. KL sums coordinate contributions for diagonal Gaussians in the graph→teacher direction. It uses population variances plus epsilon 1e−6 and natural logs. Both terms use each diagnostic pool’s own rows and moments.

The full training scalar is MSE + 0.001 KL. The saved diagnostic uses those same component functions, so J = saved MSE + 0.001 × saved KL is valid. We fitted no-KL with MSE only; its displayed J applies the full functional for comparison. Optimizer weight decay is outside the logged scalar.

J here is evaluation-mode arithmetic after training, with dropout disabled. It is not the stochastic training-mode loss recorded before each optimizer step. Nontraining J uses nontraining moments. We did not optimize it or use it for model selection. Initial/final comparisons cannot establish convergence.

All means/SDs use five seed means; WikiCS averages 20 splits first. We combine J within each seed before computing SD. Full and noKL have identical saved initial metrics in every group and pool.

| Group | Pool | Shared initial J | Trained full MSE | Trained full KL | Trained full J | Trained noKL MSE | Trained noKL KL | Trained noKL J | Constant baseline J |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cora/gcn | train | 127.805402 | 1.09568206 | 171.43642 | 1.26711848 | 0.799826789 | 793.74679 | 1.59357358 | 2.04434449 |
| cora/gcn | nontrain | 98.9133086 | 1.15552127 | 357.143353 | 1.51266463 | 0.961364794 | 1114.5106 | 2.07587539 | 2.09029438 |
| cora/sage | train | 359.008387 | 1.67385528 | 451.774353 | 2.12562963 | 0.982457185 | 1294.93457 | 2.27739176 | 2.04434449 |
| cora/sage | nontrain | 248.925257 | 1.6364862 | 900.931372 | 2.53741757 | 1.26437118 | 2056.70955 | 3.32108073 | 2.09029438 |
| wikics/gcn | train | 332.354987 | 2.90190118 | 724.888849 | 3.62679003 | 1.7133232 | 4571.5021 | 6.2848253 | 2.04321606 |
| wikics/gcn | nontrain | 328.896176 | 3.0873584 | 1110.17724 | 4.19753564 | 1.89890981 | 5257.1359 | 7.15604571 | 2.04438779 |
| wikics/sage | train | 978.393932 | 5.90711554 | 2454.14854 | 8.36126408 | 3.22416788 | 11182.387 | 14.4065549 | 2.04321606 |
| wikics/sage | nontrain | 925.776401 | 5.86872452 | 2858.54476 | 8.72726928 | 3.32022822 | 11482.8228 | 14.803051 | 2.04438779 |

The full−baseline J column depends on the fixed epsilon of 1e−6. We did not test whether its ranking survives other values.

| Group | Pool | Full−noKL J, mean ± SD | Seed signs 101–105 | Full−baseline J, mean ± SD |
|---|---|---:|---|---:|
| cora/gcn | train | -0.326455098 ± 0.157478591 | ----- | -0.777226012 ± 0.121566659 |
| cora/gcn | nontrain | -0.563210763 ± 0.389184418 | ----- | -0.577629755 ± 0.117388656 |
| cora/sage | train | -0.151762121 ± 0.299503144 | ---+- | 0.0812851415 ± 0.483154902 |
| cora/sage | nontrain | -0.783663158 ± 0.493934862 | ----- | 0.447123186 ± 0.494178524 |
| wikics/gcn | train | -2.65803527 ± 0.581400656 | ----- | 1.58357397 ± 0.266715043 |
| wikics/gcn | nontrain | -2.95851007 ± 0.598500817 | ----- | 2.15314786 ± 0.299491437 |
| wikics/sage | train | -6.04529085 ± 1.8433674 | ----- | 6.31804801 ± 0.803211746 |
| wikics/sage | nontrain | -6.07578173 ± 1.87509911 | ----- | 6.6828815 ± 0.789005063 |

Source key: `summary.json.gz → groups[G].alignment[V][initial|trained|baseline][train|nontrain][mse_sum_features|kl_graph_to_teacher].per_seed`.
Summary SHA256: `3d86cba71cc57449bf5198ef27cc66f66126a7dfc7c66470d7a5422c2e9d70eb`.

Frozen source references:
- `evaluate_followup.py` lines 49–67, 92–106; SHA256 `ae9ce3c8133cfbd2abd6ab87e12d9d9cc65a3815de54037e1547069c50ceb4b5`.
- `train_distillation.py` lines 153–170; SHA256 `da8a8e071a476668c6ee168b8ff6b23ca73caa8444a404034f499e78b02002e4`.
- `knowledge_compression_loss/knowledge_compression_loss.py` lines 47–85, 137–147; SHA256 `a39760925850db448bd2091296ae7712552b08fea5fa8f9dff23973047ac398c`.

The constant baseline repeats the training teacher mean and has zero feature variance. Epsilon 1e−6 sets its finite KL penalty. Its J ranking applies only to this fixed loss definition; we did not test robustness to epsilon. A baseline comparison does not make the constant vector a useful classifier or establish an optimized teacher-transfer method.

## Reproduce the joint comparisons

Run this from the repository root with the recorded Python environment. It reads only the compact summary.

```python
import gzip
import json
import statistics as stats

with gzip.open("experiments/results/followup-2026-11-28/summary.json.gz", "rt") as f:
    summary = json.load(f)
for name, group in summary["groups"].items():
    for pool in ("train", "nontrain"):
        def joint(variant, state):
            block = group["alignment"][variant][state][pool]
            mse = block["mse_sum_features"]["per_seed"]
            kl = block["kl_graph_to_teacher"]["per_seed"]
            return {seed: mse[seed] + 0.001 * kl[seed] for seed in mse}
        initial = joint("full", "initial")
        full = joint("full", "trained")
        no_kl = joint("purifier", "trained")
        baseline = joint("train_mean", "baseline")
        delta = [full[seed] - no_kl[seed] for seed in full]
        print(name, pool,
              "initial/full/no-KL/baseline means:",
              *(stats.mean(x.values()) for x in (initial, full, no_kl, baseline)),
              "paired delta mean/SD:", stats.mean(delta), stats.stdev(delta))
```
