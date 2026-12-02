# ogbn-arxiv and the GPU teacher screen

ogbn-arxiv is the dataset where a text teacher has the most room to help: its node features are 128-d skip-gram averages, much weaker than modern sentence embeddings. It is also the dataset with the paper's largest reported gain. This folder adds:

- `arxiv_data.py`: a verified loader. It uses the official OGB release plus OGB's title/abstract file, both pinned by SHA-256, and does not need the `ogb` package. 169,343 papers, 40 subjects, official time split (90,941 / 29,799 / 48,603). Node text is title + newline + abstract.
- `experiments/configs/alignment-arxiv.json`: the alignment-schedule study protocol (pilot seed 100 picks the Stage 1 schedule on validation nodes; seeds 101–105; GCN and GraphSAGE; all six arms), set to run on a GPU.

Everything below was tested end to end on CPU with a tiny configuration. The real runs need a GPU: arXiv's 90,941 training nodes make Stage 1 roughly 150× costlier per step than WikiCS.

## Run the notebook on an Apple GPU

From the repository root, use a fresh output directory for each run. The adapter reads the experiment cells from Daniel’s Colab notebook.

```sh
python experiments/arxiv/run_trinity.py --device mps --data-dir ../arxiv-data --output ../arxiv-results
```

The run screens three text models, selects one by validation loss, and compares six arms across five seeds for GCN and GraphSAGE. The output includes the selected settings, per-seed training records, predictions, and the final report in `alignment-arxiv/RESULTS.md`.

## Colab runbook (T4 GPU)

**Easiest path:** open [`experiments/colab/gpu_runs.ipynb`](../colab/gpu_runs.ipynb) in Colab and choose **Run all**. It runs the cells below (and an optional RelBench sweep) with resume support and picks the arXiv teacher automatically from validation loss. The cells below are the same steps, for running by hand.

Choose **Runtime → Change runtime type → T4 GPU**. Keep the outputs on Google Drive: Colab sessions disconnect, and every phase skips finished work when rerun.

```python
# 1. Code and packages (upload this branch's ZIP first, as for cora_experiments.ipynb)
!unzip -q -o cs224w-proxy-purifier-*.zip -d /content && mv /content/cs224w-proxy-purifier-* /content/repo
%cd /content/repo
!pip -q install torch-geometric==2.8.1 transformers==4.57.1 huggingface-hub==0.36.0 safetensors==0.6.2

from google.colab import drive; drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/cs224w'
DATA = '/content/data'   # ogbn-arxiv and WikiCS download here (about 150 MB)
```

```python
# 2. Teacher screen on WikiCS and arXiv (encode once per teacher; minutes each on a T4)
for dataset in ['wikics', 'arxiv']:
    for teacher in ['minilm', 'mpnet', 'bge-base']:
        !python teacher_screen.py --phase encode --output {OUT}/screen --data-dir {DATA} \
            --dataset {dataset} --teacher {teacher} --device cuda --batch-size 128
!python teacher_screen.py --phase score --output {OUT}/screen --data-dir {DATA} --device cuda
```

`score` writes `screen/RESULTS.md`: teacher-only accuracy per teacher, next to the frozen graph probe where one exists.

```python
# 3. Pick the arXiv teacher: set "teacher" in experiments/configs/alignment-arxiv.json
#    (default "minilm"). Do this before step 4; the schedule is locked to the config's hash.
#    The study reads vectors from the screen's folder, so encode that teacher in step 2 first.
ARX = f'{OUT}/alignment-arxiv'
CFG = 'experiments/configs/alignment-arxiv.json'
COMMON = f'--config {CFG} --output {ARX} --data-dir {DATA} --teacher-dir {OUT}/screen/teachers --datasets arxiv'

# 4. Stage 1 schedule pilot (seed 100, validation nodes only)
!python run_alignment_study.py --phase schedule {COMMON}
# 5. Study jobs: 2 backbones x 5 seeds; rerun the same cell after a disconnect
!python run_alignment_study.py --phase train {COMMON}
# 6. Freeze head choices, then score test once
!python run_alignment_study.py --phase select --config {CFG} --output {ARX} --datasets arxiv
!python run_alignment_study.py --phase evaluate --config {CFG} --output {ARX} --data-dir {DATA}
```

Copy `{ARX}` (without `jobs/*/test_predictions.npz` if size matters) and `{OUT}/screen` into `experiments/results/` when finished.

## Expected cost on a T4 (estimates, to check against the first job)

| Step | Estimate |
|---|---|
| Encode 169k texts | a few minutes (MiniLM) to ~15 min (base-size teachers) |
| Schedule pilot | ~1 hour (2 backbones × 3 variants × 3 rates × 4,000 steps) |
| Study jobs | ~20–30 min per job, ~4 hours for all 10 |

If time runs short, keep GCN only: set `"architectures": ["gcn"]` before step 4.

## Protocol notes

- Same rules as the Cora/WikiCS alignment study: schedules from pilot seed 100 on validation nodes; head rates chosen by mean validation loss; test scored once after the selection is frozen and hashed.
- The backbone keeps the 2-layer, 64-dimensional setting used everywhere else in the project, so its accuracy will sit below published arXiv GCN results (which typically use 3 layers and 256 units). The comparison of interest is between arms on the same backbone.
- GPU kernels for graph scatter operations are not bit-for-bit deterministic, so reruns can differ slightly; compare results at the summary level.
