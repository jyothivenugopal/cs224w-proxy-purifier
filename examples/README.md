# Cora experiment

Run [cora_experiments.ipynb](../experiments/cora/cora_experiments.ipynb) for the full experiment and plots. It imports the reusable Python modules.

See the [README](../README.md#run) for setup, T4 selection, and command-line usage.

## Proxy-Purifier with cached embeddings

From the repository root, run the example with PyTorch installed:

```sh
python -m examples.proxy_purifier
```

The default uses synthetic tensors and needs no dataset or teacher model download.
To use your own cached embeddings, save a dictionary with two tensors, `graph`
and `teacher`, using `torch.save`. Rows must be aligned so each graph embedding
matches the text embedding for the same example. Run:

```sh
python -m examples.proxy_purifier --embeddings cached_embeddings.pt
```

The example fits the purifier on all rows except the last. It then uses the
last graph embedding alone to generate a purified embedding. A downstream
classifier can take that embedding as input.
