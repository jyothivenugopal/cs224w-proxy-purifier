# Teacher screen

Teacher-only linear classifiers on frozen text vectors (no graph). Accuracy in percent, mean ± sample SD across seed means; WikiCS averages its 20 splits within each seed first.
Frozen-probe accuracy (graph only, same splits and seeds) from the alignment study is shown for context.

## cora

Frozen graph probe: GCN 79.62, SAGE 78.40

| Teacher | Dim | Accuracy | Macro-F1 | Head rate | Heads at limit | Encode speed (texts/s) |
|---|---:|---:|---:|---:|---:|---:|
| bge-base | 768 | 76.20 ± 0.00 | 0.7441 ± 0.0001 | 0.01 | 0/5 | 8.2 |
| minilm | 384 | 74.78 ± 0.04 | 0.7232 ± 0.0004 | 0.0005 | 5/5 | 47.2 |
| mpnet | 768 | 76.90 ± 0.00 | 0.7503 ± 0.0000 | 0.01 | 0/5 | 6.1 |

Encode speeds come from whichever machine encoded each dataset (see each manifest); compare them within a dataset, not across machines.
## Reading the Cora screen

- **The protocol reproduces the earlier control.** MiniLM scores 74.78% with macro-F1 0.7232, matching the November 28 teacher-only result (74.78%, 0.72319).
- **Stronger teachers help, but not enough.** mpnet (+2.1 points over MiniLM) and bge-base (+1.4) narrow the gap to the frozen graph probe, but both still trail it: by 2.7 points on GCN and 1.5 on GraphSAGE for mpnet. On Cora, no affordable teacher carries more class information than the graph already has.
- **Cost.** The two 768-d teachers encoded 6–8 papers per second on a 2-core CPU, against 47 for MiniLM (each run shared the CPU with other work). On a GPU all three take minutes.
- **Still to run (GPU).** WikiCS and ogbn-arxiv, using the Colab runbook in `experiments/arxiv/README.md`. arXiv is the real test: its shallow features are much weaker than text embeddings.

Teacher vectors are not committed (regenerate with `teacher_screen.py --phase encode`); each `manifest.json` records the model revision, vector hash and timing.
