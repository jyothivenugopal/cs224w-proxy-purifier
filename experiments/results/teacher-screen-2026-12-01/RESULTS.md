# Teacher screen: Cora, WikiCS and ogbn-arxiv

How much class information does each text teacher carry on its own? Each row is a linear classifier trained on frozen vectors only (no graph), with the November 27 teacher-only protocol: rates 0.0005 / 0.002 / 0.01, up to 6,000 epochs with patience 150 on the stopping mask, one rate per dataset and teacher by mean validation loss, seeds 101–105, every WikiCS split.

## Summary (test accuracy, %)

| Input to the linear classifier | Cora | WikiCS | ogbn-arxiv |
|---|---:|---:|---:|
| minilm text vectors (384-d) | 74.78 | 72.97 | 67.32 |
| bge-base text vectors (768-d) | 76.20 | 74.26 | 65.13 |
| mpnet text vectors (768-d) | 76.90 | 76.34 | 68.80 |
| Node features only (no text, no graph) | 60.36 | 72.59 | 50.43 |
| *Frozen graph probe, GCN / GraphSAGE (alignment study)* | 79.62 / 78.40 | 78.80 / 78.77 | pending (arXiv study) |

Node-feature dimensions: Cora 1,433 (bag of words), WikiCS 300 (averaged GloVe), ogbn-arxiv 128 (skip-gram). Standard deviations across seeds are at most 0.04 points for every teacher row: the vectors are fixed, so only head initialization varies. Full tables follow.

## What this shows

- **On arXiv, text is far stronger than the node features.** mpnet's vectors reach 68.80% against 50.43% for the 128-d features with the same classifier. That is the gap Cora and WikiCS lack, and the reason arXiv is the real test of the purifier.
- **On Cora and WikiCS, no teacher beats the graph.** The best teacher, mpnet, reaches 76.90% and 76.34%, below the frozen graph probes (79.62 and 78.80 with GCN). This supports the alignment study's reading: aligning to a teacher that knows less than the graph costs accuracy. On WikiCS the text does beat the node features (76.34% vs 72.59%), but the graph adds more.
- **mpnet is the strongest teacher everywhere; bge-base is not a safe upgrade.** bge-base beats MiniLM on Cora and WikiCS but trails it on arXiv, and its macro-F1 is lower than MiniLM's on WikiCS and arXiv.
- **Macro-F1 on arXiv is low for every teacher (0.28–0.36).** arXiv has 40 unevenly sized subjects; a linear classifier on text gets the large ones right and misses many small ones.
- **arXiv teacher for the alignment study: mpnet.** It has the lowest validation loss (1.1559 vs bge-base 1.4230, minilm 1.2142). Test accuracy was not used for this choice. `experiments/configs/alignment-arxiv.json` now names it.

## Checks

- All nine teacher vector files match the SHA-256 in their manifests, have one row per node, and are unit-norm.
- MiniLM reproduces the earlier teacher-only controls: Cora 74.78% (November 28: 74.78%) and WikiCS 72.97% (November 28: 72.97%).
- The ogbn-arxiv rows match [`arxiv-trinity-2026-12-01/screen`](../arxiv-trinity-2026-12-01/screen/summary.json) exactly. That copy is the one the arXiv alignment study used to pick its teacher.
- Teacher vectors (about 1.4 GB) are not committed. Regenerate them with `python -m experiments.arxiv.teacher_screen --phase encode`; each manifest records the model revision, vector hash, device and encoding speed.

Cora was encoded and scored on a 2-core CPU (Linux); WikiCS and arXiv on a Colab T4 GPU. Encoding speeds are therefore comparable only within a dataset.

## Full tables

### Cora

Frozen graph probe: GCN 79.62, SAGE 78.40

| Teacher | Dim | Accuracy | Macro-F1 | Head rate | Heads at limit | Encode speed (texts/s) |
|---|---:|---:|---:|---:|---:|---:|
| bge-base | 768 | 76.20 ± 0.00 | 0.7441 ± 0.0001 | 0.01 | 0/5 | 8.2 |
| minilm | 384 | 74.78 ± 0.04 | 0.7232 ± 0.0004 | 0.0005 | 5/5 | 47.2 |
| mpnet | 768 | 76.90 ± 0.00 | 0.7503 ± 0.0000 | 0.01 | 0/5 | 6.1 |

### WikiCS

Frozen graph probe: GCN 78.80, SAGE 78.77

| Teacher | Dim | Accuracy | Macro-F1 | Head rate | Heads at limit | Encode speed (texts/s) |
|---|---:|---:|---:|---:|---:|---:|
| bge-base | 768 | 74.26 ± 0.00 | 0.6794 ± 0.0000 | 0.01 | 0/100 | 61.5 |
| minilm | 384 | 72.97 ± 0.00 | 0.6937 ± 0.0000 | 0.002 | 63/100 | 272.5 |
| mpnet | 768 | 76.34 ± 0.00 | 0.7355 ± 0.0000 | 0.002 | 52/100 | 59.0 |

### ogbn-arxiv

Frozen graph probe: pending (arXiv alignment study)

| Teacher | Dim | Accuracy | Macro-F1 | Head rate | Heads at limit | Encode speed (texts/s) |
|---|---:|---:|---:|---:|---:|---:|
| bge-base | 768 | 65.13 ± 0.00 | 0.2792 ± 0.0000 | 0.01 | 0/5 | 57.5 |
| minilm | 384 | 67.32 ± 0.00 | 0.3309 ± 0.0000 | 0.01 | 0/5 | 250.1 |
| mpnet | 768 | 68.80 ± 0.00 | 0.3552 ± 0.0000 | 0.01 | 0/5 | 54.6 |

Encode speeds come from whichever machine encoded each dataset (see each manifest); compare them within a dataset, not across machines.

## Reproduce

Encode each dataset with each teacher (minutes per teacher on a GPU; WikiCS and arXiv ran on a Colab T4 through [`experiments/colab/gpu_runs.ipynb`](https://github.com/jyothivenugopal/cs224w-proxy-purifier/blob/dc40df6477465bc770ec199b9a6ffa0b8b8fa1ac/experiments/colab/gpu_runs.ipynb) on branch `daniel/teacher-screen-arxiv` (commit `dc40df6`)), then score:

```sh
for dataset in cora wikics arxiv; do
  for teacher in minilm mpnet bge-base; do
    python -m experiments.arxiv.teacher_screen --phase encode --output runs/screen --data-dir "$DATA_DIR" \
      --text-root data --dataset "$dataset" --teacher "$teacher" --device cuda
  done
done
python -m experiments.arxiv.teacher_screen --phase score --output runs/screen --data-dir "$DATA_DIR" --text-root data --device cuda
python -m experiments.arxiv.teacher_screen --phase features --output runs/screen --data-dir "$DATA_DIR" --text-root data
```

`node_features.json` holds the node-features-only baseline. It ran on a 2-core CPU: about 1 minute for Cora, 25 minutes for WikiCS and 47 minutes for arXiv. The two arXiv runs of that baseline (run separately) agree exactly.
