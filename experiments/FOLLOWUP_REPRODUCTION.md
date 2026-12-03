# Follow-up verification and execution

Use the frozen plan in [FOLLOWUP-2026-11-28.md](FOLLOWUP-2026-11-28.md).
The original publication remains unchanged. Follow-up files belong in a separate folder.

## Verify the published results

Run these commands from the repository root with the verified environment: Python 3.13.5 and NumPy 2.5.5.

```sh
python -I experiments/cora_wikics/export_benchmark.py --verify experiments/results/fresh-2026-11-27
python -I experiments/cora_wikics/summarize_followup.py --verify experiments/results/followup-2026-11-28 \
  --frozen-selection experiments/frozen/followup-2026-11-28-selection.json
```

The follow-up verifier recomputes classification scores from compact predictions and checks selections, summaries, and the report.
The external selection file must match the bundled selection bytes exactly, including whitespace.
The result reports `selection_verification: external_bytes` when this check passes.
Without `--frozen-selection`, verification checks internal consistency only and reports `internal_only`.
File equality does not prove commit or scoring times. Review the separate Git and execution receipts.

The V2 archive includes each recorded shuffle map and checks its hashes, training pool, fixed points, and agreement across architectures.
These checks verify the recorded permutations; they do not replay Torch's random generator.
Retain fixed points; do not redraw a permutation based on outcomes.
The verifier also checks recorded source identities, complete grids, budget eligibility, and evidence relationships.
Teacher copies must agree across architectures, and reused budget heads must match their original predictions.
The saved diagnostics must match the recorded script and original file inventory. Alignment records require all producer fields.
It does not train models, rerun inference, or independently reconstruct alignment statistics from tensors.
Full checkpoints, tensors, complete loss curves, and their recorded hashes remain in the local run folders.
The saved diagnostic report covers the original predictions and sampled curves; its files carry hashes in the follow-up publication.
Use an archive's recorded verifier revision for older formats. The current verifier requires V2 mapping evidence.

## Run the frozen follow-up

For exact replay, use the original repository layout at commit `7772b2e` for the commands below.
These commands require the retained original run at `runs/fresh-2026-11-27` and the recorded Torch environment.
Exact history replay also requires the original CPU architecture and numerical environment.
Matching package versions alone does not guarantee identical floating-point results on different hardware.
Do not relax replay checks to accept a different trajectory.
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

For parallel work, replace the full training command with slices defined by `--job-start` and `--job-count`.
Run one slice without `--resume` first to create the manifest, then wait for that slice to finish.
Start the remaining disjoint slices with `--resume`, one CPU thread each, and at most six workers.
For example, six 35-job slices start at 0, 35, 70, 105, 140, and 175.
Apply the same initialization rule when splitting checkpoint evaluation across workers.
Use `--resume` only for the identical configuration, implementation, runtime, and source.
Completed jobs undergo checks; failed partial directories remain available for inspection.
Do not remove a job lock while its worker runs.
After a crash, confirm the worker has stopped before removing its stale `.lock` directory; preserve every `.partial-*` directory.
Resume reruns an incomplete job and checks completed jobs. It does not continue a partial optimizer state.

4. Select control rates from validation cross-entropy.

```sh
python train_followup_controls.py \
  --source runs/fresh-2026-11-27 \
  --config experiments/configs/followup-2026-11-28.json \
  --output runs/followup-2026-11-28/controls --phase select
```

5. Commit an exact copy at `experiments/frozen/followup-2026-11-28-selection.json` before new control test scoring.
6. Record that file's SHA-256 value as `selection_hash`.
7. Evaluate every candidate with that frozen hash.

The command requires the SHA-256 of the exact file bytes, not the hash of parsed or reformatted JSON.
Producer records also use a canonical JSON hash for internal links; that value differs from the file hash.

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
  --frozen-selection experiments/frozen/followup-2026-11-28-selection.json \
  --output experiments/results/followup-2026-11-28
```

This workflow analyzes previously exposed test sets. It does not create an untouched benchmark through new seeds or additional controls.
The report includes every arm and rate in its cap table, plus training and nontraining alignment statistics.
Shuffled full minus true no-KL is descriptive; the missing shuffled no-KL arm prevents attribution of a fraction of the KL effect.
A fresh training reproduction needs new raw-input pins and a separately frozen configuration; it must preserve its own provenance.

## Retain full local artifacts

A verified local archive preserves both raw run folders outside the Codex worktree.
See the [retention receipt](review-iterations-retention-2026-11-28.json) for its path, manifest hash, and verification counts.
The archive contains all 18,596 source files, plus a compressed SHA-256 manifest and restore instructions.
It protects against worktree deletion. It is on the same device and does not protect against device loss.
The compact PR alone still cannot replay tensor-level alignment; use the retained raw artifacts or rerun the documented experiments.
