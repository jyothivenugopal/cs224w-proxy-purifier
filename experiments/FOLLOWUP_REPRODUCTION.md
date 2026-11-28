# Follow-up verification and execution

Use the frozen plan in [FOLLOWUP-2026-11-28.md](FOLLOWUP-2026-11-28.md).
The original publication remains unchanged. Follow-up files belong in a separate folder.

## Verify the published results

Run these commands from the repository root with the recorded NumPy version:

```sh
python -I export_benchmark.py --verify experiments/results/fresh-2026-11-27
python -I summarize_followup.py --verify experiments/results/followup-2026-11-28
```

The follow-up verifier recomputes classification scores from compact predictions and checks the frozen selections, summaries, and report.
It also checks recorded source identities, complete grids, budget eligibility, and evidence relationships.
It does not train models, rerun inference, or independently reconstruct alignment statistics from tensors.
Full checkpoints, tensors, complete loss curves, and their recorded hashes remain in the local run folders.
The saved diagnostic report covers the original predictions and sampled curves; its files carry hashes in the follow-up publication.

## Run the frozen follow-up

These commands require the retained original run at `runs/fresh-2026-11-27` and the recorded Torch environment.
The compact publication alone cannot supply those tensors or checkpoints.
The configuration pins the original raw inputs and training source. The loader rejects mismatches.
Use a new output directory for a different run; do not overwrite existing evidence or change the archived configuration.

1. Generate descriptive diagnostics from the original publication.

```sh
python -I diagnostics_saved.py \
  --publication experiments/results/fresh-2026-11-27 \
  --output runs/followup-2026-11-28/saved
```

2. Evaluate all saved candidate rates and alignment baselines.

```sh
python evaluate_followup.py \
  --source runs/fresh-2026-11-27 \
  --config experiments/configs/followup-2026-11-28.json \
  --output runs/followup-2026-11-28/evaluation
```

3. Train the four controls and fixed budget sensitivity checks.

```sh
python train_followup_controls.py \
  --source runs/fresh-2026-11-27 \
  --config experiments/configs/followup-2026-11-28.json \
  --output runs/followup-2026-11-28/controls --phase train
```

Use `--job-start` and `--job-count` for disjoint training slices, with one CPU thread each and at most six workers.
Use `--resume` only for the identical configuration, implementation, runtime, and source.
Completed jobs undergo checks; failed partial directories remain available for inspection.

4. Select control rates from validation cross-entropy.

```sh
python train_followup_controls.py \
  --source runs/fresh-2026-11-27 \
  --config experiments/configs/followup-2026-11-28.json \
  --output runs/followup-2026-11-28/controls --phase select
```

5. Commit an exact copy of the selection file before new test scoring.
6. Record its SHA-256 value as `selection_hash`.
7. Evaluate every candidate with that frozen hash.

```sh
python train_followup_controls.py \
  --source runs/fresh-2026-11-27 \
  --config experiments/configs/followup-2026-11-28.json \
  --output runs/followup-2026-11-28/controls --phase evaluate \
  --selection-sha256 "$selection_hash"
```

8. Publish the compact follow-up evidence.

```sh
python -I summarize_followup.py \
  --original-publication experiments/results/fresh-2026-11-27 \
  --saved runs/followup-2026-11-28/saved \
  --evaluation runs/followup-2026-11-28/evaluation \
  --controls runs/followup-2026-11-28/controls \
  --config experiments/configs/followup-2026-11-28.json \
  --output experiments/results/followup-2026-11-28
```

This workflow analyzes previously exposed test sets. It does not create an untouched benchmark through new seeds or additional controls.
A fresh training reproduction needs new raw-input pins and a separately frozen configuration; it must preserve its own provenance.
