# cs224w-proxy-purifier

PyTorch implementation of the hierarchical Proxy-Purifier module for
text-attributed graphs. The module uses a linear proxy and a two-layer
ReLU/dropout purifier with a learnable per-feature residual scale.

## Structure

```text
proxy_purifier/
    __init__.py
    proxy_purifier.py
tests/
    __init__.py
    test_proxy_purifier.py
examples/
    README.md
pyproject.toml
```

The knowledge-compression loss and end-to-end Cora training example are not
yet included. Add the loss to `proxy_purifier/` when it is integrated.

## Setup

From the repository root, with the project environment activated:

```bash
conda activate cs224w
python -m pip install -e .
```

## Usage

```python
import torch
from proxy_purifier import ProxyPurifier

model = ProxyPurifier(graph_dim=128, text_dim=768)
graph_embeddings = torch.randn(8, 128)
purified_embeddings = model(graph_embeddings)  # shape: (8, 768)
```

## Tests

From the repository root:

```bash
python -m unittest discover -s tests -v
```

## Reference

Chen et al., *Compressing LLM Knowledge into Graph Representations for
Text-attributed Graphs Learning* (ACL 2026), equations (2)-(3) and Appendix C:
https://aclanthology.org/2026.acl-long.1398/
