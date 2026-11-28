# cs224w-proxy-purifier

Proxy-Purifier and knowledge-compression loss for text-attributed graphs, with Cora and WikiCS evaluation.

## Run

```sh
pip install -r requirements.txt
pip install -e '.[test]'
python run_cora.py --device auto
python train_distillation.py --run-dir runs/<embedding-run> --device auto
```

`auto` uses CUDA when available and CPU otherwise. Use `--device cuda` to require a GPU, including a Colab T4. Keep Colab's preinstalled CUDA-enabled PyTorch; the requirements do not force an upgrade.

For Colab, download this branch's ZIP and upload `cora_experiments.ipynb`. Select **Runtime → Change runtime type → T4 GPU**, then run all cells and upload the ZIP when prompted. Both notebooks require CUDA in Colab and check a GCN forward/backward pass before training; local runs use the available device. `Cora.ipynb` retains the Steps 1–2 experiment.

The November 5, 2026 experiment ran on a Tesla T4: **55 tests passed**, including CUDA checkpoint portability. `cora_experiments.ipynb` contains that run's results and three plots. The download includes runtime details, checkpoints, embeddings, metrics, plots, and test output.

## Paired Cora and WikiCS benchmark

The [paired benchmark protocol](experiments/PROTOCOL.md) compares five variants using matched backbones and five new seeds.
WikiCS covers all 20 official splits with separate stopping and validation masks.
Training, learning-rate selection, and final test scoring run as separate phases.
The protocol includes commands for fresh teacher generation, training, selection, and evaluation.

### November 28 follow-up

The [follow-up analysis](experiments/FOLLOWUP_ANALYSIS.md) adds shuffled-teacher controls, KL without the purifier, a direct teacher classifier, and a fixed head-budget increase.
It checks every original seed, split, and head rate. The new work fits 3,034 heads and publishes 6,300 candidate prediction sets.

Full exceeds no-KL on WikiCS at every matching rate, before and after the budget increase.
Correct teacher-row pairing helps full, but full still lacks a consistent advantage over the simpler probe and proxy controls.
No selected full/no-KL head remains capped; 70 unselected full/no-KL candidates still reach 12,000 epochs.
Alignment and teacher-only limits remain. These are descriptive, post-hoc results on previously exposed test sets.

The [follow-up verifier](experiments/FOLLOWUP_REPRODUCTION.md) recomputes all saved classification scores with NumPy.
The suite passed 206 tests, with four CUDA skips. The original November 27 publication remains byte-identical.

### November 27 results

The fresh CPU study completed 210 backbone fits and 1,050 model evaluations.
These MiniLM runs show no consistent advantage for the full model over the frozen probe or linear proxy within these training budgets.
The full model's mean accuracy exceeded the frozen probe on Cora and fell below it on WikiCS.
The simpler linear proxy matched or exceeded the full model's mean accuracy in all four groups.

| Dataset | Backbone | Frozen probe accuracy | Full accuracy | Full minus probe, points |
|---|---|---:|---:|---:|
| Cora | GCN | 79.62 ± 0.67 | 80.40 ± 1.36 | +0.78 ± 1.00 |
| Cora | GraphSAGE | 78.40 ± 1.30 | 79.08 ± 0.84 | +0.68 ± 1.95 |
| WikiCS | GCN | 78.80 ± 0.08 | 78.55 ± 0.08 | −0.26 ± 0.08 |
| WikiCS | GraphSAGE | 78.77 ± 0.06 | 78.20 ± 0.15 | −0.58 ± 0.16 |

Accuracy uses percent. Each entry shows the mean and sample SD across five seed means.
WikiCS first averages its 20 splits within each seed. The splits share a graph and test nodes; no significance claim follows.

The full model and proxy tied at 80.40% on Cora GCN; the proxy scored slightly higher on Cora GraphSAGE.
Variation across seeds exceeded the full model's mean Cora gains over the frozen probe.
On WikiCS, the frozen probe exceeded the full model in all five seed means for both backbones.
Full inference also took longer than the frozen probe in all four groups on this CPU.

The full model exceeded the no-KL variant in all four group means.
Only two of five Cora seeds favored full over no-KL for each backbone; all five WikiCS seed means favored full.
The original WikiCS pipeline comparisons include different selected head rates.
The November 28 follow-up adds matching-rate comparisons and the fixed budget sensitivity.

Seventy-two of 840 selected heads reached 6,000 epochs, and 20 chose that final epoch.
Most cap hits occurred in WikiCS GCN full (47 of 100) and WikiCS GraphSAGE no-KL (23 of 100).
Those groups account for all 20 final-epoch selections: 17 and three, respectively.
The study does not establish full convergence. MiniLM replaces the paper's teacher; RelBench was not rerun.

Read the [full results](experiments/results/fresh-2026-11-27/RESULTS.md),
[figure](experiments/results/fresh-2026-11-27/results.png), and
[published evidence guide](experiments/results/fresh-2026-11-27/PUBLICATION.md).
Independent checks recomputed scores from all 1,050 saved prediction sets.
The [original result audit](experiments/results-audit-2026-11-27.json) independently compared 1,216 summary fields and summarizes the stored reload checks.
The original evaluation recorded zero logit drift and zero prediction changes after reload for all 1,050 models.

```sh
python export_benchmark.py --verify experiments/results/fresh-2026-11-27
```

The command checks file hashes, source snapshots, all 16 rate choices, and all 2,520 candidate records.
It recomputes test and validation accuracy and macro-F1 with NumPy, then checks 1,269 summary values and the exact report text.
The two audit counts differ because they cover different fields.

Use the exporter, `benchmark_evidence_audit.py`, and `summarize_benchmark.py` from the same checked-out commit as the archive.
The semantic check reuses that commit's summary renderer; later changes to its output can make an unchanged archive fail verification.
Validation used Python 3.13.5 and NumPy 2.5.5 on macOS; other runtime versions and operating systems remain unverified.
Only the archived training-source check is independent of the current training checkout.

The 12.39 MB archive compresses five large JSON files; all decoded evidence matches the original export.
Both archive versions remain readable. The [preservation audit](experiments/publication-preservation-2026-11-28.json) records the byte comparisons.
Full checkpoints and logits remain local; the PR includes their hashes and compact predictions.

### Benchmark modules

| File | Purpose |
|---|---|
| `benchmark_data.py` | Verify graph/text rows and generate teacher vectors |
| `benchmark_models.py` | Match GCN and GraphSAGE controls and reload checkpoints |
| `run_benchmark.py` | Fit the full matrix, freeze validation choices, then score test predictions |
| `summarize_benchmark.py` | Recompute scores and summarize paired results |
| `benchmark_evidence_audit.py` | Check published selections, summaries, and report text against saved records |
| `export_benchmark.py` | Publish compact evidence and verify it with NumPy |

The [environment record](experiments/environment-2026-11-27.json) lists the CPU and package versions.
The [validation record](experiments/validation-2026-11-28.json) records 160 passing tests and four CUDA skips.
The [selection audit](experiments/selection-audit-2026-11-27.json) checks all 16 selected rates before test scoring.
The [result audit](experiments/results-audit-2026-11-27.json) independently checks the final matrix and summary.
The [supporting-evidence audit](experiments/supporting-evidence-audit-2026-11-28.json) checks teacher identities, recorded raw-artifact hashes, prediction metadata, and sampled curves.
The [precision audit](experiments/score-precision-2026-11-27.json) explains the float32 allowance used when checking macro-F1.

## Modules

| File | Purpose |
|---|---|
| `gnn.py` | Reusable GCN encoder/classifier and freezing utilities |
| `train_cora.py` | Train the baseline and export frozen GCN embeddings |
| `embed_cora.py` | Generate frozen, row-aligned teacher embeddings |
| `train_distillation.py` | Train alignment and classifier stages; load teacher-free inference |
| `proxy_purifier/` | Proxy and residual purifier |
| `knowledge_compression_loss/` | Instance alignment and diagonal-Gaussian KL loss |

```python
import torch
from proxy_purifier import ProxyPurifier
from knowledge_compression_loss import KnowledgeCompressionLoss

model = ProxyPurifier(graph_dim=64, text_dim=384)
loss_fn = KnowledgeCompressionLoss(lambda_kl=1e-3)
z, teacher = torch.randn(8, 64), torch.randn(8, 384)
loss = loss_fn(model(z), teacher.detach())
loss.backward()
```

For saved Cora tensors, pass `index=train_mask` to restrict alignment to training nodes.

## November 5 single-seed protocol

Cora's public split: 140 training, 500 validation, 1,000 test nodes. The runner selects a GCN checkpoint by validation loss and freezes it. Alignment uses only training-node teacher embeddings for 200 epochs. The runner then freezes each representation. A fresh linear classifier trains for up to 300 epochs, with validation loss used for epoch selection.

Compare GCN linear probe, proxy only, purifier with instance loss, and full instance-plus-KL training. The report lists the original jointly trained GCN checkpoint separately. These November 5 results use one seed; all heads selected the final allowed epoch, so those comparisons are preliminary. Timing covers all 2,708 nodes through GCN → representation → head on the recorded device; it excludes teacher generation and file I/O.

GCN embeddings are `[2708, 64]`; teacher embeddings are `[2708, 384]`. Checks cover graph identity, rows, masks, frozen stages, and checkpoint reloads. Checkpoints, embeddings, metrics, and plots stay under ignored `runs/` folders.

Teacher: pinned [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), mean pooling, L2 normalization, 256-token limit. This is a sentence-encoder substitution for the paper's teacher. The pipeline aligns [TAPE text](https://github.com/XiaoxinHe/TAPE#1-download-tag-datasets) with features and citation edges; 25 ambiguous paper-ID rows have identical text across all matches. See `data/text_metadata.json`.

```sh
python -m pytest tests -q
```

Reference: [Chen et al., ACL 2026](https://aclanthology.org/2026.acl-long.1398/).
