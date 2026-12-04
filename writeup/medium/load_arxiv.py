import gzip
import tarfile
from zipfile import ZipFile
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import index_to_mask, to_undirected

with ZipFile("arxiv.zip") as archive:
    def read_csv(name, dtype=np.int64, **options):
        with archive.open(f"arxiv/{name}.csv.gz") as entry, gzip.open(entry, "rt") as rows:
            return torch.from_numpy(np.loadtxt(rows, dtype=dtype, delimiter=",", **options))
    x = read_csv("raw/node-feat", np.float32)
    edges = read_csv("raw/edge").t()
    data = Data(x=x, y=read_csv("raw/node-label"), edge_index=to_undirected(edges, num_nodes=len(x)))
    mapping = read_csv("mapping/nodeidx2paperid", skiprows=1)
    for key, split in [("train_mask", "train"), ("val_mask", "valid"), ("test_mask", "test")]:
        data[key] = index_to_mask(read_csv(f"split/time/{split}"), size=len(x))

if not torch.equal(mapping[:, 0], torch.arange(data.num_nodes)):
    raise ValueError("Expected one mapping row per graph node in node order.")
graph_paper_ids = mapping[:, 1].tolist()  # Keep the 64-bit paper IDs.
if len(set(graph_paper_ids)) != data.num_nodes:
    raise ValueError("Duplicate graph paper ID.")

by_id = {}
with tarfile.open("titleabs.tsv.gz", "r:gz") as archive:
    # This TSV has no header. Only a physical file newline ends a record.
    for row, raw in enumerate(archive.extractfile("titleabs.tsv"), start=1):
        line = raw.removesuffix(b"\n").removesuffix(b"\r").decode("utf-8")
        fields = line.split("\t")
        if len(fields) != 3 or not fields[0].isascii() or not fields[0].isdigit():
            raise ValueError(f"Malformed title/abstract record at row {row}.")
        raw_id, title, abstract = fields
        if not title.strip() or not abstract.strip():
            raise ValueError(f"Missing title or abstract at row {row}.")
        paper_id = int(raw_id)
        if paper_id in by_id:
            raise ValueError(f"Duplicate text for paper {paper_id}.")
        by_id[paper_id] = f"{title}\n{abstract}"
missing = set(graph_paper_ids) - by_id.keys()
if missing:
    raise ValueError(f"Missing text for {len(missing)} graph papers.")
texts = [by_id[paper_id] for paper_id in graph_paper_ids]

print("Train, validation, test:", *(int(data[k].sum()) for k in ("train_mask", "val_mask", "test_mask")))
print("Node 1:", graph_paper_ids[1], texts[1].partition("\n")[0])
