# RelBench ablation: what was added and why

This branch (`relbench-ablation-gaps`) builds on PR #8. PR #8 compared purifier variants on RelBench `rel-f1/driver-dnf`, which predicts whether a Formula One driver will fail to finish a race. With one frozen GraphSAGE backbone and one seed, test ROC-AUC was:

| Variant | Test ROC-AUC |
|---|---|
| Frozen GraphSAGE control | best of the four |
| Shared ProxyPurifier | 0.6956 |
| Type-aware | 0.6990 |
| Type-and-relation-aware | 0.6998 |

Those gaps are a few thousandths of a point. Before presenting them as an ablation, we need to know whether they're real or luck, and whether the comparisons are fair. Each section below names one gap, explains it in plain terms, and says what changed.

---

## 1. One run can't tell signal from luck

**The problem.** Retraining the same model with a different random seed moves ROC-AUC up or down a little, even with nothing else changed. On a test set this small, that wobble can easily be 0.003–0.005, about the size of our gaps. A single run is like flipping a coin once and declaring it biased.

**What we added.**
- `experiments/relbench/run_relbench_sweep.py` repeats the whole matched comparison over 3 backbones × 5 fitting seeds by default.
  - The 3 backbones are independently trained GraphSAGE models. That variation matters most, because every PR #8 number came from one backbone.
  - The 5 fitting seeds change the purifier and head initialization and the neighbor sampling used to export embeddings.
- The sweep writes `summary.md`, a ready-to-paste table: mean ± standard deviation per variant, plus how many runs each variant beat the control in.
- Each gap is computed *inside* a run first, then averaged. Within one run, both variants use the same backbone and the same embeddings, so the comparison is "same patient, two treatments" instead of "two random patients."
- Finished runs are skipped, so an interrupted sweep restarts with the same command.

**Bootstrap intervals.** Each run now also reports paired bootstrap intervals on the test set, in `metrics.json` under `test_bootstrap`. We resample test rows thousands of times, rescore every variant on each resample, and see how often a variant still beats the reference. If the 95% interval for "type-aware minus shared" includes zero, the test set alone can't distinguish them. This costs no retraining. It needs test labels: if your RelBench version doesn't expose them locally, the report says it was skipped.

## 2. The relation-aware purifier got extra information the control didn't

**The problem.** The relation-aware purifier receives one extra input: for each kind of link (results, standings, qualifying, …), how many past records the driver has. That's roughly "how much history does this driver have." The control never saw those counts. So if relation-aware scores higher, we can't tell whether it purified better or just had more facts.

**What we added.** A new variant, `frozen_control_relations`: the plain control plus the same counts. The fair comparison is now relation-aware purifier vs. this control.

## 3. The prediction head wasn't tuned fairly across variants

**The problem.** After Stage 1, every variant gets a simple linear "head" that makes the final prediction. PR #8 trained every head with one learning rate (0.01) and no feature scaling. But the inputs differ a lot: the control's are 64 raw GraphSAGE numbers, and the purifier's are 384 numbers on a different scale. One fixed setting can suit one input and handicap another. A control win could partly be "its head happened to be easier to train."

**What we added.** `fit_head` now:
1. **Standardizes features.** Each input column gets mean 0 and spread 1, using training-set statistics only, so scale no longer matters.
2. **Tries 9 settings for every variant.** Learning rate is 0.001, 0.01 or 0.1, crossed with weight decay of 0, 0.0001 or 0.01. It keeps the setting and epoch with the best **validation** score. The test set is never used to choose.

Each variant's chosen settings are recorded in `metrics.json`. A unit test checks that multiplying the features by 1000 no longer changes the result.

## 4. Nothing showed what the KCL loss itself contributes

**Where KCL fits.** Training has two stages:
- **Stage 1:** the purifier learns to turn graph embeddings into something that looks like the text model's embedding of the same thing. The knowledge-compression loss (KCL) is the score it minimizes: "how far is my output from the text embedding" plus a small term that keeps the overall spread of outputs similar.
- **Stage 2:** freeze everything and train the linear head on the actual task.

KCL is the only thing that teaches the purifier anything.

**The problem.** On Cora we compared four versions to isolate KCL's parts: the linear proxy alone, the purifier without the KL term, and the full model. On RelBench we only ran the full one, so we couldn't say which piece helped or hurt.

**What we added.** A `--kcl-ablations` flag adds two variants:
- `proxy_only`: just the linear projection, trained with the instance term only (matches Cora's "proxy").
- `shared_purifier_no_kl`: the full purifier with the KL weight set to zero (matches Cora's "purifier").

All purifier variants now start from the *same* initial weights. The proxy-only model starts from the shared purifier's own projection layer, so any difference comes from the architecture or loss, not from a luckier start.

## 5. Stage 1 may not have finished training

**The problem.** PR #8 ran Stage 1 for 30 steps. Cora uses 200. If the loss is still falling at step 30, the purifiers are barely trained, and we'd be comparing half-baked versions.

**What we changed.**
- The default is now 200 (`--alignment-epochs`). Pass `--alignment-epochs 30` to reproduce PR #8 exactly.
- Each run records `alignment_summary`: starting loss, final loss, and how much it still fell over the last 10% of steps. If it fell by more than 1%, the run prints a warning and marks `"converged": false`.
- `--alignment-lr` and `--lambda-kl` are now command-line options, no longer hard-coded.

## 6. Some drivers count more than others in Stage 1 (documented, not changed)

Each training row is one driver at one point in time, so a driver with a long career appears many times. Every copy has the same text target ("Formula One driver: name, nationality"). In Stage 1 these drivers pull harder on the purifier than drivers with short careers. Races appear once each, and the two node types are averaged with equal weight.

That's a reasonable choice, but a reader should know about it. It's now written into every `metrics.json` (`alignment_row_weighting`). We didn't change the behavior, because changing it would also change the comparison to PR #8.

---

## Not added here, and why

- **A second RelBench task.** The teacher's text templates ("Formula One driver: …", "Formula One race: …") are specific to `rel-f1`, so supporting another task means writing new templates. Choose that task carefully. On driver-dnf, the teacher text only repeats facts the backbone already has (names and nationalities are already table features), so KCL has little new to teach. A task whose text carries information the tables don't would actually test the method.
- **No change to results already reported.** By default, the sweep and new flags only add variants and reporting. With `--alignment-epochs 30`, the existing four variants use the same alignment settings as PR #8. Only the head's selection procedure changes, deliberately (section 3).

## How to run

Run these from the repository root. `--task` accepts `driver-dnf` (default) or `driver-top3`; give each task its own `--root` or `--output` folder.

```sh
# Full matched sweep: 3 backbones x 5 seeds, all ablations
python -m experiments.relbench.run_relbench_sweep --task driver-dnf \
    --root runs/relbench_sweep/driver-dnf --device cuda \
    --backbone-epochs 10 --head-epochs 200 \
    --compare-types --compare-relations --kcl-ablations

# Re-summarize existing runs without training
python -m experiments.relbench.run_relbench_sweep --root runs/relbench_sweep/driver-dnf --aggregate-only

# One run, as before, now with the new variants and checks
python -m experiments.relbench.train_relbench --task driver-dnf --device cuda --frozen-checkpoint runs/backbone/checkpoint.pt \
    --epochs 200 --output runs/frozen_seed0 --compare-types --compare-relations --kcl-ablations
```

`--backbone-epochs 10` is a placeholder. Use the epoch count your PR #8 backbone was trained with, so the backbones stay comparable.

## Reading the summary table

- **Mean ± std:** the average over all runs and how much it varied.
- **Gap vs frozen_control (k/n):** the average within-run difference from the control, and how many of the n runs the variant beat the control in.

A rough rule: if the gap is smaller than its std, or the variant wins in only about half the runs, treat it as no difference.

## Tests

`python -m pytest tests -q` adds three test files that run without RelBench or a GPU:
- `test_relbench_stats.py`: bootstrap and summary arithmetic.
- `test_relbench_distillation.py`: the head search ignores feature scale and selects on validation only; the convergence flag works.
- `test_relbench_frozen_wiring.py`: a miniature end-to-end run with RelBench stubbed out, checking every variant gets built, trained and scored, and that a default run produces the same report layout as PR #8.
