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
```

The end-to-end Cora training example is not yet included.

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
