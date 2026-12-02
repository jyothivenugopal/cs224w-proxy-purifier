# ogbn-arxiv results

Against the graph probe, the full model changed mean test accuracy by -1.680 percentage points on GCN and -1.593 on GraphSAGE.

MPNet had the lowest mean validation loss (1.1559). Both graph backbones used this teacher.

![Paired accuracy differences for five seeds per backbone. The full purifier trails the graph baseline in all ten comparisons and beats the purifier without KL in all ten.](paired-accuracy.png)

The KL term improved the purifier’s mean accuracy by about one percentage point on each backbone. The graph-only baseline still led on every seed. [Download the vector figure](paired-accuracy.pdf)

## Teacher screen

Each linear classifier used frozen title and abstract embeddings. Each entry gives the mean and sample standard deviation across five seeds.

| Teacher | Validation loss | Test accuracy (%) | Test macro-F1 |
|---|---:|---:|---:|
| MiniLM | 1.2142 | 67.32 ± 0.00 | 0.3309 ± 0.0000 |
| MPNet | 1.1559 | 68.80 ± 0.00 | 0.3552 ± 0.0000 |
| BGE-base | 1.4230 | 65.13 ± 0.00 | 0.2792 ± 0.0000 |

## Graph results

![Mean accuracy and macro-F1 for MPNet and the graph models. MPNet leads on accuracy at 68.80 percent. The graph baselines lead on macro-F1 at 0.412 for GCN and 0.417 for GraphSAGE.](accuracy-and-macro-f1.png)

MPNet classified the most papers correctly. Both graph-only models scored higher than MPNet when each subject received equal weight. [Download the vector figure](accuracy-and-macro-f1.pdf)

Each entry gives the mean and sample standard deviation across the same five seeds.

| Backbone | Method | Test accuracy (%) | Test macro-F1 |
|---|---|---:|---:|
| GCN | Graph probe | 67.31 ± 0.22 | 0.4122 ± 0.0024 |
| GCN | Proxy only | 64.06 ± 0.22 | 0.2652 ± 0.0010 |
| GCN | Purifier without KL | 64.53 ± 0.12 | 0.2731 ± 0.0008 |
| GCN | Full model | 65.63 ± 0.24 | 0.3019 ± 0.0020 |
| GCN | Shuffled teacher without KL | 5.86 ± 0.00 | 0.0028 ± 0.0000 |
| GCN | Shuffled full model | 41.77 ± 2.93 | 0.1159 ± 0.0157 |
| GraphSAGE | Graph probe | 67.18 ± 0.19 | 0.4173 ± 0.0032 |
| GraphSAGE | Proxy only | 64.10 ± 0.20 | 0.2692 ± 0.0012 |
| GraphSAGE | Purifier without KL | 64.55 ± 0.09 | 0.2758 ± 0.0009 |
| GraphSAGE | Full model | 65.58 ± 0.11 | 0.3071 ± 0.0018 |
| GraphSAGE | Shuffled teacher without KL | 5.86 ± 0.00 | 0.0028 ± 0.0000 |
| GraphSAGE | Shuffled full model | 43.53 ± 3.92 | 0.1184 ± 0.0238 |

## Paired differences

Each difference subtracts accuracy within a seed, in percentage points. A positive value favors the first method.

| Contrast | GCN | GraphSAGE |
|---|---:|---:|
| Full minus graph probe | -1.680 ± 0.081 | -1.593 ± 0.169 |
| Full minus purifier without KL | 1.099 ± 0.160 | 1.035 ± 0.083 |
| Full minus shuffled full | 23.865 ± 2.874 | 22.047 ± 3.898 |

## Reading these numbers

All seeds share the official time split. The spread measures variation across training seeds on that split. It does not measure variation across new paper samples or other datasets.

The study uses two-layer graph networks with 64 hidden units. Validation also supplies the early-stopping labels. Pilot seed 100 sets the training schedule. Test scores use heads chosen by mean validation loss across seeds 101 through 105.

The verifier recomputed the 60 selected graph results from saved predictions and the 48,603 official test labels. Macro-F1 gives each of the 40 classes equal weight. Prediction arrays follow ascending test node index.

The teacher screen saved aggregate test scores. It did not save per-seed teacher predictions for a second calculation.

## Evidence and reproduction

The per-seed table includes the selected rates, correct predictions, and both test metrics. [Per-seed results](per_seed.csv) · [Verification receipt](verification.json)

To redraw the figures from the saved scores, run `python experiments/arxiv/plot_results.py` from the repository root. Add `--format pdf` for the vector versions.

The archive contains both pilot records, both selection files, and each job's training record and predictions. [Download the evidence](alignment-evidence.tar.gz)

Archive SHA-256: `07bc6e8051c1cc71195730ae028c9580d62282d762d1071f8e2dd7eb8f071692`

From the repository root, run the notebook adapter with the package versions in the verification receipt. Use an empty output directory for each independent run.

```sh
python experiments/arxiv/run_trinity.py --device mps --data-dir ../arxiv-data --output ../arxiv-results
```

After an interruption, preserve the prior output. Run the same command with a new output directory to retry from scratch. GPU reruns can give slightly different scores.

[Notebook provenance](notebook-provenance.json) · [Run settings](alignment-config.json) · [Teacher choice](teacher-selection.json) · [Teacher summary](screen/summary.json) · [Graph summary](alignment-arxiv/summary.json)
