# Published benchmark evidence

Read [RESULTS.md](RESULTS.md) for the measured results.

This folder contains compact integer predictions for every model and node. Labels, all four split masks, and row indices appear once per dataset and split. The compact audit recomputes test and validation scores with NumPy.

Run `python export_benchmark.py --verify experiments/results/<run-id>` from the repository root. This checks every exported file and recomputes each score. It also checks validation choices, selected-model metadata, summaries, and the report.

Use `export_benchmark.py`, `benchmark_evidence_audit.py`, and `summarize_benchmark.py` from the same reviewed commit and recorded environment. Summary and report checks reuse that commit's renderer. Archived training-source checks use only stored source and the run manifest; they do not compare the current training checkout.

Verbose JSON uses lossless gzip in format v2. Decompression restores the original JSON bytes. The verifier also accepts format v1.

The original result and training records retain relative paths and hashes for raw evidence. Raw checkpoints, full logits, teacher tensors, graph tensors, and complete curves remain local. They are not included or downloadable from this PR. The compact archive cannot rerun model inference or audit calibration.

`training_evidence.json.gz` includes all candidate metadata and sampled curves. Each curve retains up to 51 evenly spaced rows and the selected best epoch. `source_snapshot.json.gz` stores the exact source files named in the run manifest. `raw_artifacts.json.gz` lists verified hashes and sizes of the original artifacts. `export_manifest.json` hashes every published artifact except itself, and carries its own content hash. For compressed JSON, it records both container and uncompressed hashes and sizes.
