# cs224w-proxy-purifier

This CS 224W project implements the Proxy-Purifier module and knowledge-compression loss proposed by Chen et al. in [*Compressing LLM Knowledge into Graph Representations for Text-attributed Graphs Learning* (ACL 2026)](https://aclanthology.org/2026.acl-long.1398/).

We evaluate the method on Cora using cached MiniLM embeddings as training targets. At prediction time, the trained purifier uses graph embeddings alone. In our [RelBench experiments](#relbench-experiments), we explore how adding node-type and relation information affects predictions on `driver-dnf` and `driver-top3`.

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

The full experiment ran on a Tesla T4 on November 5, 2026: **55 tests passed**, including CUDA checkpoint portability. `cora_experiments.ipynb` contains that run's results and three plots. The download includes runtime details, checkpoints, embeddings, metrics, plots, and test output.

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

See the [runnable Proxy-Purifier example](examples/README.md#proxy-purifier-with-cached-embeddings) for training with cached teacher embeddings and generating purified embeddings from graph inputs alone.

## Cora evaluation protocol

Cora's public split: 140 training, 500 validation, 1,000 test nodes. The GCN checkpoint is selected by validation loss and frozen. Alignment uses only training-node teacher embeddings for 200 epochs. Each representation is then frozen; a fresh linear classifier trains for up to 300 epochs, selected by validation loss.

Compare GCN linear probe, proxy only, purifier with instance loss, and full instance-plus-KL training. The original jointly trained GCN checkpoint is reported separately. Current results use one seed; all heads selected the final allowed epoch, so comparisons are preliminary. Timing covers all 2,708 nodes through GCN → representation → head on the recorded device; it excludes teacher generation and file I/O.

GCN embeddings are `[2708, 64]`; teacher embeddings are `[2708, 384]`. Graph identity, rows, masks, frozen stages, and checkpoint reloads are checked. Checkpoints, embeddings, metrics, and plots stay under ignored `runs/` folders.

Teacher: pinned [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), mean pooling, L2 normalization, 256-token limit. This is a sentence-encoder substitution for the paper's teacher. [TAPE text](https://github.com/XiaoxinHe/TAPE#1-download-tag-datasets) is aligned by features and citation edges; 25 ambiguous paper-ID rows have identical text across all matches. See `data/text_metadata.json`.

```sh
python -m pytest tests -q
```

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
