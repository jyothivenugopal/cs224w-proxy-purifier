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

The full experiment ran on a Tesla T4 on November 5, 2026: **55 tests passed**, including CUDA checkpoint portability. `cora_experiments.ipynb` contains that run's results and three plots. The download includes runtime details, checkpoints, embeddings, metrics, plots, and test output.

## Paired Cora and WikiCS benchmark

The [paired benchmark protocol](experiments/PROTOCOL.md) compares five variants using matched backbones and five new seeds.
WikiCS covers all 20 official splits with separate stopping and validation masks.
Training, learning-rate selection, and final test scoring run as separate phases.
The protocol includes commands for fresh teacher generation, training, selection, and evaluation.

| File | Purpose |
|---|---|
| `benchmark_data.py` | Verify graph/text rows and generate teacher vectors |
| `benchmark_models.py` | Match GCN and GraphSAGE controls and reload checkpoints |
| `run_benchmark.py` | Fit the full matrix, freeze validation choices, then score test predictions |
| `summarize_benchmark.py` | Recompute scores and summarize paired results |
| `export_benchmark.py` | Publish compact evidence and verify it with NumPy |

The [environment record](experiments/environment-2026-11-27.json) lists the CPU and package versions.
The [validation record](experiments/validation-2026-11-27.json) records 112 passing tests and four CUDA skips.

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
