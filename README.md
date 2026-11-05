# cs224w-proxy-purifier

PyTorch implementation of the hierarchical Proxy-Purifier model for
text-attributed graphs:

- `ProxyPurifier`: a linear proxy and a two-layer ReLU/dropout purifier with a
  learnable per-feature residual scale.
- `KnowledgeCompressionLoss`: the stage 1 alignment objective, an
  instance-level squared-distance term plus a weighted distribution-level KL
  regularizer.

## Structure

```text
proxy_purifier/
    __init__.py
    proxy_purifier.py
knowledge_compression_loss/
    __init__.py
    knowledge_compression_loss.py
tests/
    __init__.py
    test_proxy_purifier.py
    test_knowledge_compression_loss.py
    test_integration.py
examples/
    README.md
pyproject.toml
Cora.ipynb
run_cora.py
train_cora.py
prepare_cora_text.py
embed_cora.py
requirements.txt
data/
    cora_text.jsonl
    text_metadata.json
```

The Cora workflow below prepares frozen GCN and teacher embeddings.
Knowledge-compression loss training and the combined end-to-end experiment
remain follow-up work.

## Setup

From the repository root, with the project environment activated:

```bash
conda activate cs224w
python -m pip install -e ".[test]"
```

## Usage

```python
import torch
from proxy_purifier import ProxyPurifier

from knowledge_compression_loss import KnowledgeCompressionLoss

model = ProxyPurifier(graph_dim=128, text_dim=768)
loss_fn = KnowledgeCompressionLoss(lambda_kl=1e-3)

graph_embeddings = torch.randn(8, 128)  # GNN output z
text_embeddings = torch.randn(8, 768)   # frozen LLM targets t
purified_embeddings = model(graph_embeddings)  # shape: (8, 768)
loss = loss_fn(purified_embeddings, text_embeddings.detach())
loss.backward()
```

Pass `index=` (indices or a boolean mask) to restrict the loss to an alignment
set, and `return_parts=True` to also get the unweighted instance and KL terms.

## Cora: Steps 1 and 2

Train a two-layer GCN, freeze it, and save `[2708, 64]` node embeddings. Generate MiniLM text embeddings `[2708, 384]` in the same node order.

```sh
pip install -r requirements.txt
python run_cora.py
```

For Colab, download this branch (**Code → Download ZIP**), unzip it, and upload `Cora.ipynb` to Colab. Run all cells and upload the repository ZIP when prompted. CPU is enough.

`Cora.ipynb` includes executed CPU results, training curves, a test confusion matrix, and PCA views of both embeddings. Each run saves its checkpoint, graph, embeddings, and metrics under `runs/`. Notebook runs also save plots. Model artifacts stay out of Git. Validated seed-42 run, public split: **79.50% accuracy, 0.7769 Macro-F1**, selected by validation loss at epoch 76.

```python
from pathlib import Path
import torch

output = sorted(Path("runs").glob("cora_*/teacher_embeddings.pt"))[-1].parent
gcn = torch.load(output / "embeddings.pt", weights_only=True)
teacher = torch.load(output / "teacher_embeddings.pt", weights_only=True)
assert gcn["graph_id"] == teacher["graph_id"]
assert torch.equal(gcn["node_index"], teacher["node_index"])
z_gcn, z_teacher = gcn["embeddings"], teacher["embeddings"]
train_mask = gcn["train_mask"]
```

Use `train_mask` for teacher alignment. The teacher bundle contains the completed text mapping; Step 1's unresolved text-status field predates Step 2. Reload the GCN with `GCNEncoderClassifier` and `freeze()` from `train_cora.py`.

Text is matched using features and citation edges. All 2,708 rows have text; 25 have ambiguous original IDs but identical text across all matches. Details: `data/text_metadata.json`.

Teacher: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), pinned revision, mean pooling, L2 normalization, 256-token limit. Text: [TAPE's Cora release](https://github.com/XiaoxinHe/TAPE#1-download-tag-datasets). `prepare_cora_text.py` rebuilds the mapping from the original archive.

## Tests

From the repository root:

```bash
python -m pytest tests -v
```

## Reference

Chen et al., *Compressing LLM Knowledge into Graph Representations for
Text-attributed Graphs Learning* (ACL 2026), equations (2)-(6), (10)-(11)
and Appendix C:
https://aclanthology.org/2026.acl-long.1398/
