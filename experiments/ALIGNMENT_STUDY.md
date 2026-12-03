# Alignment-schedule study (November 30, 2026)

## Why this study exists

The purifier trains in two stages. Stage 1 maps each node's graph embedding toward that node's MiniLM text embedding. Stage 2 fits a linear classifier on top.

In the November 27 study, Stage 1 ran 200 steps at learning rate 0.0001. Every representation finished further from the teacher than a constant vector equal to the training-node teacher mean. On WikiCS/GraphSAGE test nodes, full-model MSE was 5.86 against 0.78 for that baseline. The old comparisons therefore tested barely aligned representations.

This study updates Stage 1's schedule and adds the missing control:

1. **A validation-selected Stage 1 schedule.** We test rates 0.0001, 0.001, and 0.01 across 200, 500, 1,000, 2,000, and 4,000 steps. For each group and variant, we pick the setting with lowest validation-node Stage 1 objective. Selection uses pilot seed 100 only, with no study seeds and no test rows.
2. **A shuffled-teacher no-KL arm.** The November 28 follow-up tested shuffled rows for full, but not for no-KL. Both shuffled arms now run with the November 28 permutation maps and the matching true-row schedule.

All other settings match the November 27 protocol. Backbones, seeds (101–105), head rates (0.0005, 0.002, 0.01), and the 6,000-epoch head budget with patience 150 stay fixed. Heads still select the rate with lowest group-mean validation loss, and reports average splits within each seed first. Frozen-probe accuracies match the November 27 run in all four groups.

## Does Stage 1 fit now?

Validation nodes, mean over pilot jobs (seed 100). Lower MSE and higher cosine are better.

| Group | Constant baseline (MSE / cos) | Proxy | No-KL purifier | Full |
|---|---|---|---|---|
| Cora / GCN | 0.830 / 0.415 | 0.790 / 0.48 | 0.794 / 0.48 | 0.866 / 0.46 |
| Cora / GraphSAGE | 0.830 / 0.415 | 0.847 / 0.45 | 0.846 / 0.45 | 0.973 / 0.40 |
| WikiCS / GCN | 0.786 / 0.463 | 0.714 / 0.56 | 0.710 / 0.56 | 0.827 / 0.54 |
| WikiCS / GraphSAGE | 0.786 / 0.463 | 0.701 / 0.56 | 0.697 / 0.56 | 0.821 / 0.53 |

Selected schedules (rate/steps): Cora/GCN proxy 0.001/2000, no-KL 0.01/2000, full 0.01/4000. Cora/GraphSAGE proxy 0.001/2000, no-KL 0.01/2000, full 0.01/4000. WikiCS/GCN proxy 0.001/4000, no-KL 0.01/4000, full 0.001/4000. WikiCS/GraphSAGE proxy 0.001/4000, no-KL 0.01/4000, full 0.001/4000.

Key fit takeaways:

- **WikiCS fits cleanly.** Both proxy and no-KL beat the constant-mean baseline by 0.07 to 0.09 MSE on held-out validation nodes (cosine 0.56 vs 0.46).
- **Cora stays data-limited.** With 140 training nodes, proxy and no-KL peak at 2,000 steps and roughly tie the constant baseline on GraphSAGE.
- **KL still trades off per-node MSE.** Full stays above the constant baseline's MSE in all four groups (`0.82` to `0.97`) because its objective balances per-node MSE with distribution-level KL.
- **Ceiling note.** All six WikiCS schedules and both Cora full schedules picked the 4,000-step ceiling, so behavior past 4,000 steps remains untested.

## Cora and WikiCS results

All 10 Cora jobs and all 200 WikiCS jobs ran on macOS arm64 (`cpu_threads: 1`) with the frozen 4,000-step schedule. Zero heads reached the 6,000-epoch cap on any arm (`0/5` Cora, `0/100` WikiCS). Full tables: [results/alignment-2026-11-30/RESULTS.md](results/alignment-2026-11-30/RESULTS.md).

| Paired accuracy difference (points) | Cora / GCN | Cora / GraphSAGE | WikiCS / GCN | WikiCS / GraphSAGE |
|---|---:|---:|---:|---:|
| Proxy − frozen probe | +0.56 ± 1.01 (3/5 +) | +0.54 ± 1.48 (4/5 +) | **−1.03 ± 0.09 (5/5 −)** | **−0.49 ± 0.12 (5/5 −)** |
| No-KL purifier − frozen probe | +0.36 ± 1.02 (3/5 +) | +0.78 ± 1.20 (4/5 +) | **−0.90 ± 0.11 (5/5 −)** | **−0.51 ± 0.13 (5/5 −)** |
| Full − frozen probe | −0.32 ± 1.08 (2/5 +) | +0.44 ± 0.84 (2/5 +) | **−0.29 ± 0.10 (5/5 −)** | **−0.52 ± 0.08 (5/5 −)** |
| Full − no-KL purifier | −0.68 ± 0.99 (4/5 −) | −0.34 ± 0.46 (4/5 −) | **+0.61 ± 0.07 (5/5 +)** | −0.01 ± 0.09 (mixed) |
| No-KL, true − shuffled teacher | **+2.08 ± 0.90 (5/5 +)** | **+2.60 ± 1.41 (5/5 +)** | **+10.22 ± 0.36 (5/5 +)** | **+8.95 ± 0.44 (5/5 +)** |
| Full, true − shuffled teacher | +0.28 ± 1.42 (mixed) | **+2.06 ± 1.20 (5/5 +)** | **+4.94 ± 0.32 (5/5 +)** | **+6.29 ± 0.27 (5/5 +)** |
| KL-by-pairing interaction | −1.80 ± 1.39 (4/5 −) | −0.54 ± 1.12 (3/5 −) | **−5.28 ± 0.18 (5/5 −)** | **−2.66 ± 0.34 (5/5 −)** |

What these results show:

- **Every aligned model still trails the frozen probe on WikiCS.** All three true-row variants lose to the frozen probe in all five WikiCS seeds on both backbones. GCN scores `77.77%`–`78.51%` vs `78.80%`; GraphSAGE scores `78.25%`–`78.28%` vs `78.77%`.
- **Tighter alignment to a weaker teacher hurts WikiCS accuracy.** In November 27, `proxy` matched the probe (`78.82%`–`78.84%`) only because 200 steps at `0.0001` left it near a frozen projection. Once `proxy` aligns closely to MiniLM (`73.0%` alone), accuracy drops by `1.03` points on GCN and `0.49` points on GraphSAGE.
- **Node-to-text pairing now creates a large effect.** Once Stage 1 fits, true teacher rows beat shuffled rows for `no-KL` in all five seeds on all four groups. WikiCS gains reach `+10.22` points on GCN and `+8.95` points on GraphSAGE.
- **The KL-by-pairing interaction is negative in all four groups.** Comparing `(full − no-KL) − (shuffled full − shuffled no-KL)` gives `−5.28` on WikiCS/GCN and `−2.66` on WikiCS/GraphSAGE (`5/5` seeds −), plus `−1.80` and `−0.54` on Cora. KL boosts shuffled arms far more (`+5.89` on WikiCS/GCN, `+2.65` on WikiCS/SAGE) than true-row arms (`+0.61` and `−0.01`; negative on Cora). Under this MiniLM teacher, KL acts mainly as a regularizer against collapse onto weak or mismatched targets, not as extra node-specific text transfer.
- **On Cora, 4,000 steps recover full's fit relative to 2,000 steps.** Cora/GraphSAGE validation MSE dropped from `1.664` at 2,000 steps to `0.993` at 4,000 steps. That narrowed `full − no-KL` to `−0.34` points (`−0.68` on GCN), though `no-KL` still leads `full` in `4/5` seeds on both backbones.

## Reproducing or re-verifying

Re-score the committed `test_predictions.npz` and verify `head_selection.json` hashes without rerunning training:

```sh
python -m experiments.cora_wikics.run_alignment_study --phase evaluate \
  --config experiments/configs/alignment-2026-11-30.json \
  --output experiments/results/alignment-2026-11-30 \
  --data-dir "$DATA_DIR" --text-root data
```

To rerun training from scratch with the frozen schedule, reuse the November 27 prepared teacher directory (`runs/fresh-2026-11-27/datasets`):

```sh
OUT=runs/alignment-2026-11-30
mkdir -p "$OUT" && cp experiments/results/alignment-2026-11-30/schedule_selection.json "$OUT/"
TEACH=runs/fresh-2026-11-27/datasets

for start in 0 20 40 60 80 100 120 140 160 180; do
  python -m experiments.cora_wikics.run_alignment_study --phase train --output "$OUT" --data-dir "$DATA_DIR" --text-root data \
    --teacher-dir "$TEACH" --datasets wikics --job-start "$start" --job-count 20 &
done; wait

python -m experiments.cora_wikics.run_alignment_study --phase train --output "$OUT" --data-dir "$DATA_DIR" --text-root data \
  --teacher-dir "$TEACH" --datasets cora

python -m experiments.cora_wikics.run_alignment_study --phase select --output "$OUT"
python -m experiments.cora_wikics.run_alignment_study --phase evaluate --output "$OUT" --data-dir "$DATA_DIR" --text-root data
```

`select` freezes the head choices and a SHA-256 hash of all training records. `evaluate` refuses to run if any record changes after selection. The training phase stores argmax test predictions only, never test scores.

## Limits

- Earlier runs already exposed the Cora and WikiCS test sets, so this is a post-hoc follow-up, not an untouched benchmark.
- The teacher is MiniLM, a small sentence encoder, not the paper's Vicuna teacher.
- Schedules come from one pilot seed (one Cora split and two WikiCS splits per backbone), and several variants still select the 4,000-step ceiling.
- Floating-point results vary slightly across hardware; compare across machines at the summary level, not bit for bit.
- Summaries are descriptive only; splits share one graph and test set and are not independent datasets.
