"""ogbn-arxiv loader on a miniature archive in the official file layout."""

import csv
import gzip
import io
import tarfile
import zipfile

import pytest
import torch

from experiments.arxiv import arxiv_data as arxiv

N, CLASSES = 6, 3


def gz_csv(rows):
    buffer = io.StringIO()
    csv.writer(buffer).writerows(rows)
    return gzip.compress(buffer.getvalue().encode())


def build_fixture(directory, *, drop_text_for=None):
    papers = [1000 + i for i in range(N)]
    files = {
        "arxiv/raw/node-feat.csv.gz": gz_csv([[float(i), float(i) * 2] for i in range(N)]),
        "arxiv/raw/edge.csv.gz": gz_csv([[0, 1], [1, 2], [3, 4], [5, 0]]),
        "arxiv/raw/node-label.csv.gz": gz_csv([[i % CLASSES] for i in range(N)]),
        "arxiv/mapping/nodeidx2paperid.csv.gz": gz_csv([["node idx", "paper id"]] + [[i, p] for i, p in enumerate(papers)]),
        "arxiv/split/time/train.csv.gz": gz_csv([[0], [1], [2]]),
        "arxiv/split/time/valid.csv.gz": gz_csv([[3], [4]]),
        "arxiv/split/time/test.csv.gz": gz_csv([[5]]),
    }
    directory.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(directory / "arxiv.zip", "w") as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)
    lines = ["paper id\ttitle\tabstract"] + [f"{p}\ttitle {p}\tabstract of {p}" for p in papers if p != drop_text_for]
    data = "\n".join(lines).encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo("titleabs.tsv")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    (directory / "titleabs.tsv.gz").write_bytes(buffer.getvalue())
    return papers


@pytest.fixture
def small_arxiv(monkeypatch, tmp_path):
    monkeypatch.setattr(arxiv, "NUM_NODES", N)
    monkeypatch.setattr(arxiv, "NUM_CLASSES", CLASSES)
    monkeypatch.setattr(arxiv, "FEATURE_DIM", 2)
    monkeypatch.setattr(arxiv, "SPLIT_SIZES", {"train": 3, "valid": 2, "test": 1})

    def pin(directory):
        monkeypatch.setattr(arxiv, "SOURCES", {
            name: ("unused://", arxiv.sha256_file(directory / name)) for name in ("arxiv.zip", "titleabs.tsv.gz")})
    return tmp_path, pin


def test_builds_verified_graph_text_and_split(small_arxiv):
    root, pin = small_arxiv
    papers = build_fixture(root / "ogbn_arxiv")
    pin(root / "ogbn_arxiv")
    dataset = arxiv.load_arxiv(root)
    data = dataset.split(0)
    assert dataset.row_ids == papers and data.num_classes == CLASSES
    assert dataset.texts[2] == f"title {papers[2]}\nabstract of {papers[2]}"
    assert data.edge_index.shape[1] == 8  # 4 directed citations, made undirected
    assert [int(data[m].sum()) for m in ("train_mask", "val_mask", "test_mask")] == [3, 2, 1]
    assert torch.equal(data.stopping_mask, data.val_mask)
    assert not dataset.metadata["labels_in_teacher_text"]
    # The cached copy reloads with the same content.
    again = arxiv.load_arxiv(root)
    assert again.texts == dataset.texts and torch.equal(again.data.x, dataset.data.x)


def test_rejects_changed_downloads_and_missing_text(small_arxiv):
    root, pin = small_arxiv
    build_fixture(root / "ogbn_arxiv")
    pin(root / "ogbn_arxiv")
    (root / "ogbn_arxiv" / "titleabs.tsv.gz").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        arxiv.load_arxiv(root)

    other = root / "second"
    build_fixture(other / "ogbn_arxiv", drop_text_for=1003)
    pin(other / "ogbn_arxiv")
    with pytest.raises(ValueError, match="no title/abstract"):
        arxiv.load_arxiv(other)


def test_only_one_official_split(small_arxiv):
    root, pin = small_arxiv
    build_fixture(root / "ogbn_arxiv")
    pin(root / "ogbn_arxiv")
    with pytest.raises(ValueError, match="one official"):
        arxiv.load_arxiv(root).split(1)
