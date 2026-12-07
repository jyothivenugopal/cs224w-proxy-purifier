# cs224w-proxy-purifier

This CS 224W project implements the Proxy-Purifier module and knowledge-compression loss proposed by Chen et al. in [*Compressing LLM Knowledge into Graph Representations for Text-attributed Graphs Learning* (ACL 2026)](https://aclanthology.org/2026.acl-long.1398/).

We evaluate the method on Cora and WikiCS using cached MiniLM embeddings as training targets. At prediction time, the trained purifier uses graph embeddings alone. In our [RelBench experiments](#relbench-experiments), we explore how adding node-type and relation information affects predictions on `driver-dnf` and `driver-top3`.

## Run the Cora pipeline

```sh
pip install -r requirements.txt
pip install -e '.[test]'
python -m experiments.cora.run_cora --device auto
python train_distillation.py --run-dir "runs/YOUR_EMBEDDING_RUN" --device auto
```

Replace `runs/YOUR_EMBEDDING_RUN` with the actual output directory printed by `run_cora.py`.

`auto` uses CUDA when available and CPU otherwise. Use `--device cuda` to require a GPU, including a Colab T4. Keep Colab's preinstalled CUDA-enabled PyTorch; the requirements do not force an upgrade.

For Colab, download this branch's ZIP and upload [cora_experiments.ipynb](experiments/cora/cora_experiments.ipynb). Select **Runtime → Change runtime type → T4 GPU**, then run all cells and upload the ZIP when prompted. Both notebooks require CUDA in Colab and check a GCN forward/backward pass before training; local runs use the available device. [Cora.ipynb](experiments/cora/Cora.ipynb) retains the Steps 1–2 experiment.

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
- [Teacher screen](experiments/results/teacher-screen-2026-12-01/RESULTS.md): teacher-only accuracy for MiniLM, mpnet and bge-base on Cora, WikiCS and ogbn-arxiv, plus a node-features-only baseline; mpnet is strongest everywhere, and only on arXiv does text clearly beat the node features

### Verify the results

Use the recorded Python 3.13.5 / NumPy 2.5.5 environment. The suite passes 253 tests; four CUDA checks skip on CPU. The code needs Python 3.11 or newer; the verifiers are only checked on the recorded versions.
Both compact verifiers work without the raw runs. They check saved predictions and evidence; they do not rerun training or inference.

```sh
python -m pytest tests -q
python -I experiments/cora_wikics/export_benchmark.py --verify experiments/results/fresh-2026-11-27
python -I experiments/cora_wikics/summarize_followup.py --verify experiments/results/followup-2026-11-28 \
  --frozen-selection experiments/frozen/followup-2026-11-28-selection.json
```

Use the verifier and renderer from the same publication revision. Later rendering changes can make an unchanged archive fail verification.
Full checkpoints and tensors remain local; the [retention record](experiments/review-iterations-retention-2026-11-28.json) gives the archive location.

## ogbn-arxiv results

The graph-only model beat the full purifier on all five seeds for both GCN and GraphSAGE. MPNet alone had the highest test accuracy at 68.80%. [Results and figures](experiments/results/arxiv-trinity-2026-12-01/README.md) · [Run the study](experiments/arxiv/README.md)

## Modules

| File | Purpose |
|---|---|
| `gnn.py` | Reusable GCN encoder/classifier and freezing utilities |
| `train_cora.py` | Train the baseline and export frozen GCN embeddings |
| `embed_cora.py` | Generate frozen, row-aligned teacher embeddings |
| `train_distillation.py` | Train alignment and classifier stages; load teacher-free inference |
| `proxy_purifier/` | Proxy and residual purifier |
| `knowledge_compression_loss/` | Instance alignment and diagonal-Gaussian KL loss |
| `experiments/cora_wikics/benchmark_data.py` | Row-verified Cora/WikiCS inputs and fingerprinted MiniLM teacher targets |
| `experiments/cora_wikics/benchmark_models.py` | Architecture-aware, teacher-free checkpoints for the paired benchmark |
| `experiments/cora_wikics/run_benchmark.py` | Train, freeze validation choices, then evaluate the paired Cora/WikiCS benchmark |
| `experiments/cora_wikics/summarize_benchmark.py` | Descriptive paired summaries of a complete benchmark run |
| `experiments/cora_wikics/export_benchmark.py` | Publish compact benchmark evidence and verify it without loading models |
| `experiments/cora_wikics/benchmark_evidence_audit.py` | Cross-check published benchmark records |
| `experiments/cora_wikics/train_followup_controls.py` | Shuffled-teacher, proxy+KL and teacher-only controls; head-budget refits |
| `experiments/cora_wikics/evaluate_followup.py` | Score every frozen head rate and measure alignment fit |
| `experiments/cora_wikics/summarize_followup.py` | Publish and independently verify the follow-up without importing Torch |
| `experiments/cora_wikics/followup_common.py` | Read-only, verified access to benchmark and follow-up outputs |
| `experiments/cora_wikics/diagnostics_saved.py` | Descriptive diagnostics from saved predictions and logs |
| `experiments/cora_wikics/plot_diagnostics.py`, `experiments/cora_wikics/plot_followup.py` | Figures from the saved diagnostics and follow-up summary |
| `experiments/cora_wikics/run_alignment_study.py` | Validation-selected Stage 1 schedule, shuffled no-KL arm, paired re-evaluation |
| `experiments/relbench/train_relbench.py` | Train a temporal GraphSAGE backbone on RelBench `rel-f1` (`driver-dnf` or `driver-top3`); run frozen purifier comparisons |
| `experiments/relbench/train_relbench_distillation.py` | RelBench Stage 1 (KCL alignment) and Stage 2 (validation-tuned linear head) for every variant |
| `experiments/relbench/run_relbench_sweep.py` | Repeat the matched RelBench comparison across backbones and seeds; write `summary.md` |
| `experiments/relbench/relbench_stats.py` | Paired test bootstrap and multi-run summaries |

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

See the [runnable Proxy-Purifier example](examples/README.md#proxy-purifier-with-cached-embeddings) for training with cached teacher embeddings and generating purified embeddings from graph inputs alone.

## Cora evaluation protocol (November 5, single seed)

Cora's public split: 140 training, 500 validation, 1,000 test nodes. The runner selects a GCN checkpoint by validation loss and freezes it. Alignment uses only training-node teacher embeddings for 200 epochs. The runner then freezes each representation. A fresh linear classifier trains for up to 300 epochs, with validation loss used for epoch selection.

Compare GCN linear probe, proxy only, purifier with instance loss, and full instance-plus-KL training. The report lists the original jointly trained GCN checkpoint separately. These November 5 results use one seed; all heads selected the final allowed epoch, so those comparisons are preliminary. Timing covers all 2,708 nodes through GCN → representation → head on the recorded device; it excludes teacher generation and file I/O.

GCN embeddings are `[2708, 64]`; teacher embeddings are `[2708, 384]`. Checks cover graph identity, rows, masks, frozen stages, and checkpoint reloads. Checkpoints, embeddings, metrics, and plots stay under ignored `runs/` folders.

Teacher: pinned [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), mean pooling, L2 normalization, 256-token limit. This is a sentence-encoder substitution for the paper's teacher. The pipeline aligns [TAPE text](https://github.com/XiaoxinHe/TAPE#1-download-tag-datasets) with features and citation edges; 25 ambiguous paper-ID rows have identical text across all matches. See `data/text_metadata.json`.

## RelBench experiments

Run these commands from the repository root in a fresh Python 3.13 environment.
The CPU setup below uses the versions tested on Apple silicon. For other platforms
or CUDA, install the `pyg-lib` wheel matching your PyTorch build.
RelBench and MiniLM download and cache their assets on first use.

```sh
python -m pip install torch==2.10.0 torch-geometric==2.8.1 relbench==3.1.0 \
  pytorch-frame==0.3.0 transformers==4.57.1 huggingface-hub==0.36.2 safetensors==0.6.2
python -m pip install pyg-lib==0.8.0 -f 'https://data.pyg.org/whl/torch-2.10.0+cpu.html'
```

Check one training batch per task before running the full comparison.

```sh
python -m experiments.relbench.train_relbench --task driver-dnf
python -m experiments.relbench.train_relbench --task driver-top3
```

Train the baseline and run the frozen control and B–D on each official split
with seed 42. Use new output directories for repeat runs.

```sh
for task in driver-dnf driver-top3; do
  python -m experiments.relbench.train_relbench --task "$task" --epochs 3 --batch-size 128 \
    --seed 42 --output "runs/relbench/$task/baseline" || break
  python -m experiments.relbench.train_relbench --task "$task" --epochs 30 --alignment-epochs 30 \
    --batch-size 128 --seed 42 --compare-types --compare-relations \
    --frozen-checkpoint "runs/relbench/$task/baseline/checkpoint.pt" \
    --output "runs/relbench/$task/comparison" || break
done
```

The baseline and comparison each write test ROC-AUC to `metrics.json`.
Omitting `--task` selects `driver-dnf`. Frozen comparisons require a checkpoint
from the selected task.

### Ablations and multi-seed sweep

Add `--kcl-ablations` for the proxy-only and no-KL variants. `--compare-relations` also adds a control that receives the same relation counts as the relation-aware purifier. Every Stage 2 head now uses standardized features and a validation-selected learning-rate and weight-decay grid. Stage 1 defaults to 200 steps and records a convergence flag; the commands above pass `--alignment-epochs 30`, as in the original runs.

Single-seed gaps of a few thousandths of ROC-AUC sit inside seed noise, so repeat the matched comparison over several backbones and fitting seeds:

```sh
python -m experiments.relbench.run_relbench_sweep --task driver-dnf \
  --root runs/relbench_sweep/driver-dnf --device cuda --backbone-epochs 3 --head-epochs 200 \
  --compare-types --compare-relations --kcl-ablations
```

The sweep writes `summary.md` with mean ± SD per variant and paired gaps to the frozen control. See [`writeup/relbench_ablation_gaps.md`](writeup/relbench_ablation_gaps.md) for the protocol and the reasons behind each change.
