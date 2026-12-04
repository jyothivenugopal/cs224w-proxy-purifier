"""Verified ogbn-arxiv graph plus title/abstract text, without the ``ogb`` package.

Sources (pinned by SHA-256, downloaded once into ``<data_dir>/ogbn_arxiv/``):

* ``arxiv.zip``: the official OGB release: 169,343 papers, 128-d skip-gram
  features, directed citation edges, 40 subject labels, time-based split
  (train up to 2017, validation 2018, test 2019).
* ``titleabs.tsv.gz``: OGB's title/abstract file (a gzipped tar holding
  ``titleabs.tsv``), keyed by Microsoft Academic Graph paper id.

The graph follows the usual PyG/OGB processing (edges made undirected). Node
text is ``strip(title + newline + abstract)``, the Cora recipe; the teacher
tokenizer truncates it. The validation split doubles as the stopping mask, as
on Cora. Labels never enter the text.
"""

import csv
import gzip
import hashlib
import io
import json
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

SOURCES = {
    "arxiv.zip": ("http://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip",
                  "49f85c801589ecdcc52cfaca99693aaea7b8af16a9ac3f41dd85a5f3193fe276"),
    "titleabs.tsv.gz": ("https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz",
                        "7bce99ab3e1604277f12dd49f6e17a0d89867b29ea152f072c0e709ae0bc8ed7"),
}
NUM_NODES, NUM_CLASSES, FEATURE_DIM = 169343, 40, 128
SPLIT_SIZES = {"train": 90941, "valid": 29799, "test": 48603}
RECIPE = "strip(title + newline + abstract); tokenizer truncates at 256 tokens"
MASK_KEYS = ("train_mask", "stopping_mask", "val_mask", "test_mask")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def hash_tensor(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def fetch(directory, name):
    """Download a pinned source once; refuse a file whose hash does not match."""
    url, expected = SOURCES[name]
    path = directory / name
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(name + ".download")
        with urlopen(url, timeout=600) as source, partial.open("wb") as target:
            while block := source.read(1 << 20):
                target.write(block)
        partial.replace(path)
    require(sha256_file(path) == expected, f"{name}: SHA-256 mismatch; delete it and retry")
    return path


def _csv_gz(archive, member, dtype=int):
    with archive.open(member) as handle:
        rows = csv.reader(io.TextIOWrapper(gzip.GzipFile(fileobj=handle), encoding="utf-8"))
        return [[dtype(value) for value in row] for row in rows]


def _read_titleabs(path):
    """Paper id -> (title, abstract) from the gzipped tar."""
    with tarfile.open(path, mode="r:gz") as archive:
        member = next(m for m in archive.getmembers() if m.name.endswith("titleabs.tsv"))
        text = archive.extractfile(member).read().decode("utf-8")
    table = {}
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[0].strip().isdigit():
            table[int(parts[0])] = (parts[1], "\t".join(parts[2:]))
    return table


@dataclass
class ArxivDataset:
    name: str
    data: Data
    texts: list
    row_ids: list
    metadata: dict
    num_classes: int = NUM_CLASSES
    split_count: int = 1

    def split(self, split_index=0):
        require(split_index == 0, "ogbn-arxiv has one official (time-based) split")
        result = self.data.clone()
        result.num_classes = self.num_classes
        return result


def build(directory):
    zip_path, text_path = fetch(directory, "arxiv.zip"), fetch(directory, "titleabs.tsv.gz")
    with zipfile.ZipFile(zip_path) as archive:
        features = torch.tensor(_csv_gz(archive, "arxiv/raw/node-feat.csv.gz", float), dtype=torch.float32)
        edges = torch.tensor(_csv_gz(archive, "arxiv/raw/edge.csv.gz"), dtype=torch.long).t().contiguous()
        labels = torch.tensor(_csv_gz(archive, "arxiv/raw/node-label.csv.gz"), dtype=torch.long).view(-1)
        mapping = _csv_gz(archive, "arxiv/mapping/nodeidx2paperid.csv.gz", str)[1:]
        splits = {name: torch.tensor(_csv_gz(archive, f"arxiv/split/time/{name}.csv.gz"), dtype=torch.long).view(-1)
                  for name in SPLIT_SIZES}
    require(features.shape == (NUM_NODES, FEATURE_DIM) and labels.shape == (NUM_NODES,),
            "Unexpected ogbn-arxiv feature or label shape")
    require(int(labels.min()) == 0 and int(labels.max()) == NUM_CLASSES - 1, "Unexpected label range")
    require([int(node) for node, _ in mapping] == list(range(NUM_NODES)), "Node index mapping is not 0..N-1")
    paper_ids = [int(paper) for _, paper in mapping]

    masks = {}
    for name, index in splits.items():
        require(len(index) == SPLIT_SIZES[name], f"{name} split size changed")
        mask = torch.zeros(NUM_NODES, dtype=torch.bool)
        mask[index] = True
        masks[name] = mask
    require(not (masks["train"] & masks["valid"]).any() and not (masks["train"] & masks["test"]).any()
            and not (masks["valid"] & masks["test"]).any(), "Splits overlap")
    require(bool((masks["train"] | masks["valid"] | masks["test"]).all()), "Splits do not cover every node")

    titleabs = _read_titleabs(text_path)
    missing = [paper for paper in paper_ids if paper not in titleabs]
    require(not missing, f"{len(missing)} papers have no title/abstract")
    texts = [f"{titleabs[p][0]}\n{titleabs[p][1]}".strip() for p in paper_ids]
    require(all(texts), "Empty node text")

    data = Data(x=features, y=labels, edge_index=to_undirected(edges, num_nodes=NUM_NODES),
                train_mask=masks["train"], val_mask=masks["valid"], test_mask=masks["test"],
                stopping_mask=masks["valid"].clone())
    metadata = {
        "dataset": "arxiv", "num_nodes": NUM_NODES, "num_classes": NUM_CLASSES,
        "num_undirected_edge_entries": int(data.edge_index.shape[1]),
        "sources": {name: {"url": url, "sha256": sha} for name, (url, sha) in SOURCES.items()},
        "graph_processing": "OGB raw CSVs; to_undirected=True; features as released (128-d skip-gram)",
        "split": "official time split; validation also serves as the stopping mask",
        "teacher_input_recipe": RECIPE, "labels_in_teacher_text": False,
        "graph_sha256": hash_json({key: hash_tensor(data[key]) for key in ("x", "edge_index", "y")}),
        "splits_sha256": hash_json({key: hash_tensor(data[key]) for key in MASK_KEYS}),
        "texts_sha256": hash_json(texts), "row_ids_sha256": hash_json(paper_ids),
    }
    return data, texts, paper_ids, metadata


def load_arxiv(data_dir):
    """Load (building and caching on first use) the verified ogbn-arxiv dataset."""
    directory = Path(data_dir) / "ogbn_arxiv"
    cache = directory / "processed.pt"
    if cache.exists():
        saved = torch.load(cache, map_location="cpu", weights_only=False)
        data, texts, paper_ids, metadata = saved["data"], saved["texts"], saved["row_ids"], saved["metadata"]
        require(metadata["sources"] == {n: {"url": u, "sha256": s} for n, (u, s) in SOURCES.items()},
                "Cached ogbn-arxiv was built from other sources; delete processed.pt")
        require(hash_json(texts) == metadata["texts_sha256"]
                and hash_json({k: hash_tensor(data[k]) for k in ("x", "edge_index", "y")}) == metadata["graph_sha256"],
                "Cached ogbn-arxiv changed after it was built; delete processed.pt")
    else:
        data, texts, paper_ids, metadata = build(directory)
        torch.save({"data": data, "texts": texts, "row_ids": paper_ids, "metadata": metadata}, cache)
    return ArxivDataset("arxiv", data, texts, paper_ids, metadata, num_classes=NUM_CLASSES)
