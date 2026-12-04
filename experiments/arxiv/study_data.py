"""One loader for every dataset the studies use.

Cora and WikiCS come from ``benchmark_data`` (row-verified text and graphs).
ogbn-arxiv comes from ``experiments/arxiv/arxiv_data.py``. Every loader returns
an object with ``name``, ``data``, ``texts``, ``row_ids``, ``metadata``,
``num_classes``, ``split_count`` and ``split(i)``.
"""

DATASETS = ("cora", "wikics", "arxiv")


def load_study_dataset(name, data_dir, *, text_root=None):
    if name in ("cora", "wikics"):
        from experiments.cora_wikics.benchmark_data import load_dataset
        return load_dataset(name, data_dir, text_root=text_root)
    if name == "arxiv":
        from experiments.arxiv.arxiv_data import load_arxiv
        return load_arxiv(data_dir)
    raise ValueError(f"Unknown dataset {name!r}; choose from {DATASETS}")
