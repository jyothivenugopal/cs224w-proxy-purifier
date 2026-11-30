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

## Cora and WikiCS results

The [follow-up analysis](experiments/FOLLOWUP_ANALYSIS.md) covers five seeds, two backbones, and all 20 WikiCS splits.
It adds shuffled teacher rows, KL without the purifier, a teacher-only classifier, and longer head training.
Full beats no-KL on WikiCS at matched rates, but still trails the simpler probe and linear proxy in accuracy.
Cora gains vary across seeds. These post-hoc MiniLM results do not establish convergence or reproduce the paper's Vicuna setup.
**Caveat:** under the 200-epoch, 1e-4 alignment schedule, every trained representation matched the teacher worse than a constant teacher-mean vector.
The [alignment-schedule study](experiments/ALIGNMENT_STUDY.md) refits Stage 1 up to 4,000 steps across Cora and all 200 WikiCS jobs: Stage 1 now beats the constant baseline on WikiCS for proxy and no-KL, true pairing beats shuffled rows by 9–10 points for no-KL, all aligned variants still trail the frozen probe on WikiCS, and the KL-by-pairing interaction is negative in all four groups.
RelBench was not rerun.

- [Original results](experiments/results/fresh-2026-11-27/RESULTS.md) and [follow-up tables](experiments/results/followup-2026-11-28/RESULTS.md)
- [Training protocol](experiments/PROTOCOL.md) and [follow-up execution guide](experiments/FOLLOWUP_REPRODUCTION.md)
- [Saved objective diagnostics](experiments/ALIGNMENT_OBJECTIVE_DIAGNOSTICS.md) and [audit records](experiments/AUDITS.md)
- [Alignment-schedule study](experiments/ALIGNMENT_STUDY.md): Stage 1 refit up to 4,000 steps plus a shuffled no-KL arm; Cora and all 200 WikiCS jobs complete

### Verify the results

Use the recorded Python 3.13.5 / NumPy 2.5.5 environment. The suite passes 253 tests; four CUDA checks skip on CPU. The code needs Python 3.11 or newer; the verifiers are only checked on the recorded versions.
Both compact verifiers work without the raw runs. They check saved predictions and evidence; they do not rerun training or inference.

```sh
python -m pytest tests -q
python -I export_benchmark.py --verify experiments/results/fresh-2026-11-27
python -I summarize_followup.py --verify experiments/results/followup-2026-11-28 \
  --frozen-selection experiments/frozen/followup-2026-11-28-selection.json
```

Use the verifier and renderer from the same publication revision. Later rendering changes can make an unchanged archive fail verification.
Full checkpoints and tensors remain local; the [retention record](experiments/review-iterations-retention-2026-11-28.json) gives the archive location.

## Modules

| File | Purpose |
|---|---|
| `gnn.py` | Reusable GCN encoder/classifier and freezing utilities |
| `train_cora.py` | Train the baseline and export frozen GCN embeddings |
| `embed_cora.py` | Generate frozen, row-aligned teacher embeddings |
| `train_distillation.py` | Train alignment and classifier stages; load teacher-free inference |
| `proxy_purifier/` | Proxy and residual purifier |
| `knowledge_compression_loss/` | Instance alignment and diagonal-Gaussian KL loss |
| `benchmark_data.py` | Row-verified Cora/WikiCS inputs and fingerprinted MiniLM teacher targets |
| `benchmark_models.py` | Architecture-aware, teacher-free checkpoints for the paired benchmark |
| `run_benchmark.py` | Train, freeze validation choices, then evaluate the paired Cora/WikiCS benchmark |
| `summarize_benchmark.py` | Descriptive paired summaries of a complete benchmark run |
| `export_benchmark.py` | Publish compact benchmark evidence and verify it without loading models |
| `benchmark_evidence_audit.py` | Cross-check published benchmark records |
| `train_followup_controls.py` | Shuffled-teacher, proxy+KL and teacher-only controls; head-budget refits |
| `evaluate_followup.py` | Score every frozen head rate and measure alignment fit |
| `summarize_followup.py` | Publish and independently verify the follow-up without importing Torch |
| `followup_common.py` | Read-only, verified access to benchmark and follow-up outputs |
| `diagnostics_saved.py` | Descriptive diagnostics from saved predictions and logs |
| `plot_diagnostics.py`, `plot_followup.py` | Figures from the saved diagnostics and follow-up summary |
| `run_alignment_study.py` | Validation-selected Stage 1 schedule, shuffled no-KL arm, paired re-evaluation |
| `train_relbench.py` | Train a temporal GraphSAGE backbone on RelBench `rel-f1/driver-dnf`; run frozen purifier comparisons |
| `train_relbench_distillation.py` | RelBench Stage 1 (KCL alignment) and Stage 2 (validation-tuned linear head) for every variant |
| `run_relbench_sweep.py` | Repeat the matched RelBench comparison across backbones and seeds; write `summary.md` |
| `relbench_stats.py` | Paired test bootstrap and multi-run summaries |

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

## RelBench

`train_relbench.py` trains the GraphSAGE backbone (`--epochs N --output DIR`) or, with `--frozen-checkpoint`, compares a frozen control with purifier variants. Add `--compare-types`, `--compare-relations` and `--kcl-ablations` for the type-aware, relation-aware and proxy-only / no-KL variants; `--compare-relations` also adds a control given the same relation counts. Use `run_relbench_sweep.py` to repeat the comparison over several backbones and seeds before reading small gaps. See [`writeup/relbench_ablation_gaps.md`](writeup/relbench_ablation_gaps.md) for the protocol and the reasons behind it.

Reference: [Chen et al., ACL 2026](https://aclanthology.org/2026.acl-long.1398/).
