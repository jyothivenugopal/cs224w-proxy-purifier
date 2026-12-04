# ogbn-arxiv on Trinity

The Trinity study used Daniel Suh’s notebook to compare two graph models across five seeds. All runs used the official time split for ogbn-arxiv. [Results and figures](../results/arxiv-trinity-2026-12-01/README.md)

## Run the study

From the repository root, use the project dependencies and a fresh output directory. The original run used an Apple GPU. [Package versions](../results/arxiv-trinity-2026-12-01/verification.json)

```sh
python -m experiments.arxiv.run_trinity --device mps --data-dir ../arxiv-data --output ../arxiv-results
```

The runner downloads the graph and paper text, checks both files, and encodes the titles and abstracts with three text models. It picks the teacher with the lowest validation loss. Pilot seed 100 sets the training schedule. Seeds 101 through 105 compare six methods on each backbone.

The runner writes the graph results to `alignment-arxiv/RESULTS.md` under the output directory. Use `--device cuda` for an NVIDIA GPU.

## Notebook source

The runner reads the settings and six study cells from a local copy. The cells retain their original numbers. This keeps the Trinity run reproducible after edits to the shared Colab notebook. [Study cells](trinity_cells.ipynb) · [Daniel’s original notebook](https://github.com/jyothivenugopal/cs224w-proxy-purifier/blob/033c9c6c9d52f970fd63a6a15d1e2f1765cb1879/experiments/colab/gpu_runs.ipynb)

The adapter sets the device and writes the run settings in the output directory. It calls the teacher screen and the shared alignment study from their new folders. The original receipt records the cell hashes used on Trinity. [Notebook receipt](../results/arxiv-trinity-2026-12-01/notebook-provenance.json)
