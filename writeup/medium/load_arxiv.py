import gzip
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
    graph_paper_ids = read_csv("mapping/nodeidx2paperid", skiprows=1)[:, 1]
    for key, split in [("train_mask", "train"), ("val_mask", "valid"), ("test_mask", "test")]:
        data[key] = index_to_mask(read_csv(f"split/time/{split}"), size=len(x))
num_classes = 40
print(tuple(data.x.shape), tuple(data.edge_index.shape), *(int(data[k].sum()) for k in ("train_mask", "val_mask", "test_mask")))
