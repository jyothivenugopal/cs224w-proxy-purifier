# Fresh Cora and WikiCS study

This study tests whether the full proxy-purifier improves held-out classification over matched controls.
It starts from main commit `99b023db0bd1194816faa0306fe1c6460910d85b`.
We fix the configuration before we compute test scores.

## Scope and comparisons

Cora uses its public split and five new seeds: 101–105.
WikiCS uses all 20 official splits and the same five seeds.
Both datasets use GCN and GraphSAGE, with two layers and 64-dimensional graph representations.
Each of the 210 fresh backbones supports five paired variants:

- Joint backbone and its original classifier.
- Frozen backbone with a fresh linear classifier.
- Linear proxy with a fresh classifier.
- Proxy-purifier without KL, with a fresh classifier.
- Full proxy-purifier with KL, with a fresh classifier.

The primary comparisons are full minus frozen probe and full minus purifier without KL.
Test accuracy is the primary metric. Macro-F1 is secondary.
Full minus joint, full minus proxy, and proxy minus frozen probe provide context.
This yields 1,050 final model evaluations.
RelBench is outside this run; we do not reproduce teammate results here.

## Teacher and data

The teacher is `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
This adapts the method with a sentence encoder. The [paper](https://aclanthology.org/2026.acl-long.1398.pdf) uses Vicuna, so this is not a full replication.
Both datasets receive fresh teacher vectors, with row and source checks.
The pilot and study share these newly generated, fixed teacher vectors; neither uses the November 22 teacher cache.
Cora uses the verified title and abstract mapping in this repository.
WikiCS uses each title and the first 300 article words, with tokenizer truncation at 256 tokens.
Class fields do not enter the teacher text.
Alignment uses training nodes only. Graph features and edges remain transductive.

WikiCS raw data and metadata use pinned revision `f5207315d649377f936edb66d7d93f5342f01d81`.
The loader checks their hashes and matches PyG's undirected graph construction.
The [official protocol](https://github.com/pmernyei/wiki-cs-dataset#loading-via-pytorch-geometric) defines the split masks.

## Training and selection

The JSON configuration is authoritative for every numeric setting.
Backbones use Adam, at most 500 epochs, and patience 100.
Proxy alignment uses 200 epochs. The full variant uses KL weight 0.001.
Each fresh classifier tests learning rates 0.0005, 0.002, and 0.01.
Each candidate has a 6,000-epoch limit and patience 150.
The larger limit addresses the earlier 1,500-epoch budget concern without claiming convergence in advance.

WikiCS stopping masks select epochs; validation masks select learning rates.
Cora uses its validation mask for both, which is a limitation.
One learning rate per dataset, architecture, and variant minimizes mean validation cross-entropy across all configured jobs.
Each variant selects its own rate, so comparisons include that tuning choice.
Exact ties choose the lower rate. All candidate checkpoints remain available.
Matched variants share the same trained backbone.
Shape-matched heads start from the same parameters for every candidate rate.
Purifier variants share their initial parameters. Separate seed offsets control backbone, alignment, and head initialization.

A seed-100 pilot checks execution and runtime before the study.
The pilot receives no test evaluation and contributes no reported study result.
Teacher generation and the pilot use four CPU threads. Study training uses one thread per process, with six separate training slices.
A timing check favored this setup for total throughput; it does not change the model or selection rules.
Final inference timings run sequentially after all training finishes.
No additional search or cap extension occurs after study test scores become available.
The report lists any remaining cap hits as budget limits.

## Evidence and interpretation

Training writes no test scores. Selection freezes the configuration and hashes of all training records.
Evaluation verifies those records, reloads selected models, and saves predictions and logits.
Each checkpoint contains the graph model, representation, and classifier; inference needs no text teacher.
An independent NumPy check recomputes accuracy and macro-F1 from saved predictions.
The published archive contains compact predictions, masks, and labels to recompute accuracy and macro-F1.
Full checkpoints, teacher vectors, and logits remain in the local run folder, with hashes in the published evidence.

WikiCS results first average splits within each seed, then report the mean and sample standard deviation across five seed means.
The report also saves per-split means and paired seed differences.
The splits share a graph and test nodes. They are not 100 independent datasets.
No significance claim follows from these descriptive summaries.
Previous test results informed the follow-up question, so this is not an untouched benchmark study.
A linear proxy and linear head add no linear expressivity; gains alone cannot establish transfer of teacher knowledge.

The report distinguishes training that reaches its epoch limit from a best checkpoint at that limit.
CPU latency covers warm, full-graph inference. It excludes teacher generation, loading, and preprocessing.
Each selected model receives three warm-up passes and ten timed passes. Timing summaries are descriptive, not hardware comparisons.

## Plan review

The requested `/thanos` plan review ran through Cursor with the requested Claude Fable 5.2 and Gemini 4 Carbon IDs.
Both returned responses, but the wrapper rejected their runtime labels as ambiguous.
Reconciliation did not run. These responses do not establish verified model identities or cross-model agreement.
Independent review and tests checked the useful suggestions: mask roles, frozen selection, seed pairing, cap flags, and compact evidence.
We retained global validation selection and added an intermediate learning rate.
We fixed the head budget at 6,000 epochs before training.

A later code and results review used the same requested models after an exact, CLI-version-specific display-name fix.
Both independent reviews and Claude reconciliation completed on the frozen PR head `c2d1f7f`.
The follow-up tightened claims about the linear proxy and training limits, and added checks across the published evidence.
The study's training source, frozen selection, and measured results remain unchanged.

## Reproduction

Use the recorded package versions in the run manifest and an existing compatible environment.
Set `DATA_DIR` to the graph data folder and `TEXT_DIR` to the repository's `data` folder.
The data loader verifies source identities before training.

```sh
python - "$DATA_DIR" "$TEXT_DIR" <<'PY'
import sys
from pathlib import Path
from run_benchmark import initialize_run, prepare_inputs, read_json
from train_cora import setup

config = read_json(Path("experiments/configs/fresh-2026-11-27.json"))
output = Path("runs/fresh-2026-11-27")
initialize_run(output, config)
setup({"seed": 0, "cpu_threads": 4}, "cpu")
prepare_inputs(output, config, Path(sys.argv[1]), Path(sys.argv[2]), resume=False)
PY
python -m experiments.cora_wikics.run_benchmark --config experiments/configs/fresh-2026-11-27.json \
  --output runs/fresh-2026-11-27 --data-dir "$DATA_DIR" --text-root "$TEXT_DIR" --phase train --resume
python -m experiments.cora_wikics.run_benchmark --config experiments/configs/fresh-2026-11-27.json \
  --output runs/fresh-2026-11-27 --data-dir "$DATA_DIR" --text-root "$TEXT_DIR" --phase select
python -m experiments.cora_wikics.run_benchmark --config experiments/configs/fresh-2026-11-27.json \
  --output runs/fresh-2026-11-27 --data-dir "$DATA_DIR" --text-root "$TEXT_DIR" --phase evaluate
python -m experiments.cora_wikics.summarize_benchmark runs/fresh-2026-11-27
```

Use `--resume` only with the same code, settings, runtime, and input identities.
Separate training slices use `--job-start` and `--job-count` after one process prepares the shared inputs.
Training locks prevent duplicate writers. The runner rejects overwrites of final test results.
