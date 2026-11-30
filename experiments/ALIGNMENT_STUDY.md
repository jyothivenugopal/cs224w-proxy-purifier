# Alignment-schedule study (November 30, 2026)

## Why this study exists

The purifier is trained in two stages. Stage 1 teaches it to turn each node's graph embedding into something close to that node's text embedding from the MiniLM "teacher." Stage 2 trains a simple classifier on top.

In the November 27 study, Stage 1 ran 200 steps at learning rate 0.0001. That was far too little. After training, every representation matched the teacher *worse* than a lazy baseline that outputs the same average teacher vector for every node. On WikiCS/GraphSAGE test nodes, the full model's error was 5.86 against the baseline's 0.78. So the old comparisons ("full beats no-KL", "full trails the probe") were between purifiers that had never learned their job. They said little about whether teacher knowledge helps.

This study changes one thing, the Stage 1 schedule, and adds one missing control:

1. **A Stage 1 schedule chosen fairly.** For each dataset, backbone and variant, we try learning rates 0.0001, 0.001 and 0.01, and stopping points of 200, 500, 1,000 and 2,000 steps. We keep the setting whose own training objective is lowest on *validation* nodes. This choice uses a pilot seed (100) that no reported result comes from. It never reads test nodes, and it never sees classification labels except to train the backbone.
2. **A shuffled-teacher no-KL arm.** The November 28 follow-up had "shuffled teacher, full" but no "shuffled teacher, no KL," so it couldn't tell whether the KL term's effect depends on each node getting its *own* text. Both shuffled arms now exist. They use the November 28 permutation maps and the same schedule as their true-teacher counterparts.

Everything else matches the November 27 protocol: backbones and their seeds, the head learning-rate grid, the 6,000-epoch head budget with patience 150, the head-selection rule (lowest mean validation loss per group), and seed-level reporting. As a check, the frozen-probe rows reproduce the November 27 Cora numbers exactly.

## Does Stage 1 fit now?

Validation nodes, mean over pilot jobs. Lower MSE and higher cosine are better.

| Group | Constant baseline (MSE / cos) | Proxy | No-KL purifier | Full |
|---|---|---|---|---|
| Cora / GCN | 0.830 / 0.415 | 0.790 / 0.48 | 0.794 / 0.48 | 0.892 / 0.43 |
| Cora / GraphSAGE | 0.830 / 0.415 | 0.846 / 0.45 | 0.858 / 0.45 | 1.051 / 0.38 |
| WikiCS / GCN | 0.785 / 0.463 | 0.716 / 0.55 | 0.732 / 0.55 | 0.837 / 0.53 |
| WikiCS / GraphSAGE | 0.785 / 0.463 | 0.724 / 0.55 | 0.728 / 0.55 | 0.886 / 0.49 |

Selected schedules (rate, steps): Cora/GCN proxy 0.001/2000, purifier 0.01/2000, full 0.01/2000. Cora/SAGE proxy 0.01/500, purifier 0.01/2000, full 0.01/2000. WikiCS/GCN proxy 0.01/1000, purifier 0.01/2000, full 0.001/2000. WikiCS/SAGE proxy 0.01/1000, purifier 0.01/2000, full 0.001/2000.

What this means:
- **WikiCS now fits.** The proxy and no-KL purifier clearly beat the baseline on held-out nodes. The old schedule (200 steps at 0.0001) reproduces the November 27 failure in this pilot too: WikiCS/GCN proxy validation MSE is about 14 here, against 14.18 reported on test nodes.
- **Cora barely fits.** With only 140 training nodes, the best settings only roughly tie the baseline on held-out nodes, and some start to overfit (no-KL at 0.001 gets worse after 200 steps). On Cora the limit is the amount of training data, not just the schedule.
- **The KL term hurts per-node fit everywhere.** The full model never reaches the baseline's MSE. Its objective also rewards matching the overall spread of the teacher vectors, which pulls against matching each node.
- **Several choices sit at the longest setting (2,000 steps).** On WikiCS the curves are flattening there but still improving slightly. Extending `epoch_checkpoints` to 4,000 before the WikiCS study is a reasonable option. It requires rerunning the pilot, because the config hash changes.

## Cora results

5 seeds × 2 backbones, run on Linux x86. Full tables: [results/alignment-2026-11-30/RESULTS.md](results/alignment-2026-11-30/RESULTS.md).

| Paired accuracy difference (points) | Cora / GCN | Cora / GraphSAGE |
|---|---|---|
| No-KL purifier − frozen probe | +0.72 ± 0.84 (4 of 5 seeds +) | +0.80 ± 1.26 (3 of 5 +) |
| Full − no-KL purifier | −1.74 ± 1.01 (5 of 5 −) | −2.46 ± 1.90 (5 of 5 −) |
| No-KL, true − shuffled teacher | **+2.20 ± 1.14 (5 of 5 +)** | **+2.50 ± 1.23 (5 of 5 +)** |
| Full, true − shuffled teacher | +0.24 ± 2.24 (mixed) | +2.68 ± 2.37 (4 of 5 +) |

What this means:
- **Pairing matters once Stage 1 trains.** The no-KL purifier trained on each node's own text beats the same purifier trained on shuffled text in all 10 runs, by about 2–2.5 points. This is the first result here that cleanly depends on *which* text each node is matched to.
- **The old "full beats no-KL" result reverses.** With a fitted Stage 1, adding KL lowers accuracy in all 10 runs. The November 27/28 advantage most likely came from KL reshaping a barely trained representation, not from transferring knowledge.
- **The gain over the plain frozen backbone is still small.** The no-KL purifier is about 0.7–0.8 points ahead, which is within seed-to-seed spread on Cora's single split. WikiCS, with 20 splits, is the better test of that.

## Running WikiCS (and repeating Cora on another machine)

The schedule is already frozen in `results/alignment-2026-11-30/schedule_selection.json`. The train phase checks it against the config's hash. WikiCS is 200 jobs of about 4–5 CPU-minutes each on the 2-core Linux machine that produced the Cora results, roughly 15 CPU-hours in total. Split it into slices with `--job-start` and `--job-count`. Existing jobs are skipped, so an interrupted run resumes.

```sh
OUT=runs/alignment-2026-11-30
mkdir -p $OUT && cp experiments/results/alignment-2026-11-30/schedule_selection.json $OUT/
# Teacher vectors: reuse the November 27 run's prepared teachers (one folder per dataset).
TEACH=runs/fresh-2026-11-27/datasets

# Six parallel slices over the 200 WikiCS jobs (34 each; the last takes the rest).
for start in 0 34 68 102 136 170; do
  python run_alignment_study.py --phase train --output $OUT --data-dir "$DATA_DIR" --text-root data \
    --teacher-dir $TEACH --datasets wikics --job-start $start --job-count 34 &
done; wait

# Optional: rerun the 10 Cora jobs (a few minutes) to check reproducibility across machines.
python run_alignment_study.py --phase train --output $OUT --data-dir "$DATA_DIR" --text-root data \
  --teacher-dir $TEACH --datasets cora

python run_alignment_study.py --phase select --output $OUT
python run_alignment_study.py --phase evaluate --output $OUT --data-dir "$DATA_DIR" --text-root data
```

`select` freezes the head choices and a hash of every training record. `evaluate` refuses to run if any record changed after that. The training phase saves only argmax test predictions, never test scores.

## Limits

- Cora and WikiCS test sets were exposed in earlier studies, so this is a follow-up, not an untouched benchmark.
- The teacher is MiniLM, a small sentence encoder, not the paper's Vicuna.
- Schedules come from one pilot seed: one Cora split and two WikiCS splits per backbone.
- Floating-point results differ across hardware. Teacher-vector hashes from this Linux machine don't match the macOS run byte for byte, although the Cora probe accuracies match exactly. Compare results across machines at the summary level, not bit for bit.
- Descriptive summaries only. Splits share one graph and one test set, so they are not independent datasets.
