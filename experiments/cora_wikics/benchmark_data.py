"""Row-verified Cora/WikiCS inputs and fresh, fingerprinted MiniLM targets.

The teacher reads titles and article text only. Labels verify source alignment;
they never enter teacher text. WikiCS keeps stopping and validation masks apart.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
from urllib.request import urlopen

import torch
import transformers
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from embed_cora import MODEL, REVISION, encode, load_teacher, validate_embeddings
from train_cora import graph_fingerprint, load_cora


WIKICS_REVISION = "f5207315d649377f936edb66d7d93f5342f01d81"
WIKICS_FILES = {
    "data.json": "9bf8cb3ef8eeae81b25e6ccbe0ea195600c205d7edf63ce04f2ec8d9c7dcb3d8",
    "metadata.json": "fd9e8ea7b384a72183ca04d03db50d22e78b6f18735df494acb570098969fd2f",
}
MASK_KEYS = ("train_mask", "stopping_mask", "val_mask", "test_mask")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def hash_tensor(value):
    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_masks(data, *, stopping_is_validation=False):
    n = data.num_nodes
    masks = [data[key] for key in MASK_KEYS]
    require(all(m.dtype == torch.bool and m.shape == (n,) and bool(m.any()) for m in masks),
            "Every split mask must be a nonempty boolean vector.")
    if stopping_is_validation:
        require(torch.equal(data.stopping_mask, data.val_mask),
                "Cora stopping mask must equal its validation mask.")
        masks = [data.train_mask, data.val_mask, data.test_mask]
    require(not bool(torch.stack(masks).sum(0).gt(1).any()), "Split masks overlap.")


@dataclass
class BenchmarkDataset:
    name: str
    data: Data
    texts: list[str]
    row_ids: list[str]
    metadata: dict
    num_classes: int
    split_count: int

    def split(self, split_index=0):
        require(type(split_index) is int and 0 <= split_index < self.split_count,
                "Invalid official split index.")
        result = self.data.clone()
        for key in MASK_KEYS:
            if result[key].ndim == 2:
                result[key] = result[key][:, split_index].clone()
        validate_masks(result, stopping_is_validation=self.name == "cora")
        return result


def _metadata(name, data, texts, row_ids, sources, recipe):
    require(data.x.dtype == torch.float32 and data.x.ndim == 2
            and bool(torch.isfinite(data.x).all()), "Invalid graph features.")
    require(data.y.dtype == torch.long and data.y.shape == (data.num_nodes,), "Invalid labels.")
    require(data.edge_index.dtype == torch.long and data.edge_index.shape[0] == 2
            and int(data.edge_index.min()) >= 0
            and int(data.edge_index.max()) < data.num_nodes, "Invalid graph edges.")
    require(len(texts) == len(row_ids) == data.num_nodes
            and len(set(row_ids)) == data.num_nodes, "Text row identities do not match graph.")
    require(all(isinstance(t, str) and bool(t.strip()) for t in texts), "Empty teacher text.")
    return {
        "dataset": name, "node_count": data.num_nodes,
        "feature_count": data.num_features, "directed_edge_entries": data.num_edges,
        "graph_sha256": hash_json({key: hash_tensor(data[key]) for key in ("x", "edge_index", "y")}),
        "splits_sha256": hash_json({key: hash_tensor(data[key]) for key in MASK_KEYS}),
        "texts_sha256": hash_json(texts), "row_ids_sha256": hash_json(row_ids),
        "sources": sources, "teacher_input_recipe": recipe,
        "labels_in_teacher_text": False,
        "stopping_mask_role": "checkpoint epoch selection",
        "validation_mask_role": "classifier learning-rate selection",
        "stopping_reuses_validation": name == "cora",
    }


def _cora_text(data, text_root):
    text_root = Path(text_root)
    path, meta_path = text_root / "cora_text.jsonl", text_root / "text_metadata.json"
    raw = path.read_bytes()
    metadata = json.loads(meta_path.read_text())
    require(hashlib.sha256(raw).hexdigest() == metadata.get("text_sha256"),
            "Cora text checksum does not match its verified metadata.")
    require(metadata.get("text_alignment_verified") is True
            and metadata.get("graph_id") == graph_fingerprint(data)
            and metadata.get("node_count") == data.num_nodes
            and bool(metadata.get("sources")) and bool(metadata.get("mapping_method")),
            "Cora verified text/graph identity mismatch.")
    records = [json.loads(line) for line in raw.decode().splitlines()]
    require(len(records) == data.num_nodes, "Cora text row count mismatch.")
    texts, row_ids = [], []
    for index, record in enumerate(records):
        require(record.get("node_index") == index, "Cora text row order mismatch.")
        require(isinstance(record.get("title"), str) and isinstance(record.get("abstract"), str),
                "Cora title and abstract must be text.")
        candidates = record.get("paper_id_candidates")
        require(isinstance(candidates, list) and bool(candidates)
                and all(isinstance(item, str) and item for item in candidates),
                "Cora paper identity is missing.")
        paper_id = record.get("paper_id")
        require((paper_id is None and len(candidates) > 1) or candidates == [paper_id],
                "Cora paper identity is inconsistent.")
        texts.append((record["title"].strip() + "\n" + record["abstract"].strip()).strip())
        row_ids.append(f"{index}:" + ",".join(candidates))
    return texts, row_ids, {
        "text_sha256": hashlib.sha256(raw).hexdigest(),
        "alignment_metadata_sha256": hash_file(meta_path),
        "mapping_method": metadata["mapping_method"],
        "original_sources": metadata["sources"],
    }


def _checked_wikics_file(raw_dir, filename):
    path = Path(raw_dir) / filename
    url = (f"https://raw.githubusercontent.com/pmernyei/wiki-cs-dataset/"
           f"{WIKICS_REVISION}/dataset/{filename}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # Download into a temporary sibling, verify it, then publish it.
        temporary = path.with_name(path.name + ".download")
        if temporary.exists():
            raise FileExistsError(f"Incomplete download already exists: {temporary.name}")
        try:
            with urlopen(url, timeout=120) as source, temporary.open("xb") as target:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    target.write(chunk)
            require(hash_file(temporary) == WIKICS_FILES[filename],
                    f"WikiCS {filename} checksum mismatch.")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    require(hash_file(path) == WIKICS_FILES[filename], f"WikiCS {filename} checksum mismatch.")
    return json.loads(path.read_text()), {"url": url, "sha256": WIKICS_FILES[filename]}


def wikics_text(raw, metadata):
    """Validate page-ID/outlink mapping, then build text without class labels."""
    nodes = metadata["nodes"]
    n = len(raw["labels"])
    require(len(nodes) == n, "WikiCS metadata row count mismatch.")
    page_to_row = {node["id"]: i for i, node in enumerate(nodes)}
    require(len(page_to_row) == n, "WikiCS page identities are not unique.")
    label_map = {int(key): value for key, value in metadata["labels"].items()}
    texts, row_ids = [], []
    for i, node in enumerate(nodes):
        require(label_map[raw["labels"][i]] == node["label"],
                f"WikiCS metadata label mapping mismatch at row {i}.")
        mapped = sorted(page_to_row[page] for page in node["outlinks"] if page in page_to_row)
        require(mapped == sorted(raw["links"][i]), f"WikiCS outlink/row mapping mismatch at row {i}.")
        require(isinstance(node["title"], str) and isinstance(node["tokens"], list)
                and all(isinstance(token, str) for token in node["tokens"]),
                "WikiCS title or tokens are invalid.")
        texts.append((node["title"].strip() + "\n" + " ".join(node["tokens"][:300])).strip())
        row_ids.append(str(node["id"]))
    return texts, row_ids


def load_dataset(name, data_root, *, text_root=None):
    """Load verified inputs; data_root is a cache root, text_root holds Cora text."""
    name = name.lower()
    require(name in ("cora", "wikics"), "Unknown benchmark dataset.")
    data_root = Path(data_root)
    if name == "cora":
        data = load_cora(data_root)
        texts, row_ids, sources = _cora_text(data, text_root or data_root)
        data.stopping_mask = data.val_mask.clone()
        recipe = "strip(title + newline + abstract); tokenizer truncates at 256 tokens"
        classes, splits = 7, 1
    else:
        raw, data_source = _checked_wikics_file(data_root / "WikiCS" / "raw", "data.json")
        meta, meta_source = _checked_wikics_file(data_root / "WikiCS" / "raw", "metadata.json")
        texts, row_ids = wikics_text(raw, meta)
        edges = [(i, j) for i, links in enumerate(raw["links"]) for j in links]
        x = torch.tensor(raw["features"], dtype=torch.float32)
        edge_index = to_undirected(torch.tensor(edges, dtype=torch.long).t().contiguous(),
                                   num_nodes=x.shape[0])
        data = Data(x=x, y=torch.tensor(raw["labels"], dtype=torch.long), edge_index=edge_index,
                    test_mask=torch.tensor(raw["test_mask"], dtype=torch.bool), **{
                        key + "_mask": torch.tensor(raw[key + "_masks"], dtype=torch.bool).t().contiguous()
                        for key in ("train", "stopping", "val")})
        require(data.x.shape == (11701, 300)
                and all(data[key].shape == (11701, 20) for key in MASK_KEYS[:-1]),
                "WikiCS graph or official split shape mismatch.")
        sources = {"revision": WIKICS_REVISION, "data": data_source, "metadata": meta_source,
                   "graph_processing": "PyG WikiCS equivalent; to_undirected=True, no feature normalization",
                   "row_mapping": "all page IDs unique; every directed outlink and class agrees with raw data"}
        recipe = "strip(title + newline + first 300 article tokens); tokenizer truncates at 256 tokens"
        classes, splits = 10, 20
    data.num_classes = classes
    metadata = _metadata(name, data, texts, row_ids, sources, recipe)
    result = BenchmarkDataset(name, data, texts, row_ids, metadata, classes, splits)
    for split_index in range(splits):
        result.split(split_index)
    return result


def _identity(dataset):
    require(hash_json(dataset.texts) == dataset.metadata["texts_sha256"]
            and hash_json(dataset.row_ids) == dataset.metadata["row_ids_sha256"],
            "Dataset text or row identities changed after validation.")
    require(hash_json({key: hash_tensor(dataset.data[key]) for key in ("x", "edge_index", "y")})
            == dataset.metadata["graph_sha256"], "Dataset graph changed after validation.")
    require(hash_json({key: hash_tensor(dataset.data[key]) for key in MASK_KEYS})
            == dataset.metadata["splits_sha256"], "Dataset splits changed after validation.")
    return {key: dataset.metadata[key] for key in (
        "graph_sha256", "splits_sha256", "texts_sha256", "row_ids_sha256")}


def prepare_teacher(dataset, output_dir, *, batch_size=64, device="cpu"):
    """Generate fresh targets once per dataset; never silently reuse old outputs."""
    identity = _identity(dataset)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / name for name in ("teacher.pt", "teacher_manifest.json", "graph.pt")]
    require(type(batch_size) is int and batch_size > 0, "Teacher batch size must be positive.")
    for path in paths:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path.name}")
    started = time.perf_counter()
    tokenizer, model = load_teacher(device)
    embeddings = encode(dataset.texts, tokenizer, model, batch_size=batch_size, progress=True)
    validate_embeddings(embeddings, dataset.data.num_nodes)
    sample = sorted({0, dataset.data.num_nodes // 2, dataset.data.num_nodes - 1})
    independent = encode([dataset.texts[i] for i in sample], tokenizer, model, batch_size=1)
    torch.testing.assert_close(embeddings[sample], independent, rtol=1e-4, atol=1e-5)
    artifact = {"schema_version": 1, "embeddings": embeddings, "row_ids": dataset.row_ids,
                "node_index": torch.arange(dataset.data.num_nodes), **identity,
                "model": MODEL, "revision": REVISION}
    torch.save(artifact, paths[0])
    torch.save({"schema_version": 1, "dataset": dataset.name, "num_classes": dataset.num_classes,
                "row_ids": dataset.row_ids, "node_index": torch.arange(dataset.data.num_nodes),
                **{key: dataset.data[key].detach().cpu() for key in ("x", "edge_index", "y", *MASK_KEYS)},
                **identity}, paths[2])
    manifest = {
        "schema_version": 1, "dataset": dataset.name, **identity,
        "model": MODEL, "revision": REVISION, "embedding_shape": list(embeddings.shape),
        "embeddings_sha256": hash_tensor(embeddings), "artifact_sha256": hash_file(paths[0]),
        "graph_artifact_sha256": hash_file(paths[2]),
        "input_recipe": dataset.metadata["teacher_input_recipe"], "labels_in_teacher_text": False,
        "pooling": "attention-mask mean", "normalization": "L2", "max_tokens": 256,
        "fresh_generation": True, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generation_seconds": time.perf_counter() - started, "device": str(device),
        "batch_size": batch_size, "sample_reload_rows": sample,
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "transformers": str(transformers.__version__)},
        "data_provenance": dataset.metadata,
    }
    manifest["manifest_sha256"] = hash_json(manifest)
    paths[1].write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return load_prepared_teacher(dataset, output_dir)


def load_prepared_teacher(dataset, output_dir):
    """Load only a teacher whose saved tensor and complete identities still match."""
    identity = _identity(dataset)
    output_dir = Path(output_dir)
    manifest = json.loads((output_dir / "teacher_manifest.json").read_text())
    require(manifest.get("manifest_sha256") == hash_json({key: value for key, value in manifest.items()
                                                        if key != "manifest_sha256"}),
            "Teacher manifest checksum mismatch.")
    require(manifest.get("dataset") == dataset.name
            and all(manifest.get(key) == value for key, value in identity.items())
            and manifest.get("model") == MODEL and manifest.get("revision") == REVISION,
            "Teacher source identity mismatch.")
    path = output_dir / "teacher.pt"
    require(hash_file(path) == manifest.get("artifact_sha256"), "Teacher artifact checksum mismatch.")
    require(hash_file(output_dir / "graph.pt") == manifest.get("graph_artifact_sha256"),
            "Saved graph artifact checksum mismatch.")
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    require(artifact.get("schema_version") == 1 and artifact.get("row_ids") == dataset.row_ids
            and torch.equal(artifact["node_index"], torch.arange(dataset.data.num_nodes))
            and all(artifact.get(key) == value for key, value in identity.items())
            and artifact.get("model") == MODEL and artifact.get("revision") == REVISION,
            "Teacher row or source identity mismatch.")
    embeddings = artifact["embeddings"]
    validate_embeddings(embeddings, dataset.data.num_nodes)
    require(hash_tensor(embeddings) == manifest.get("embeddings_sha256"),
            "Teacher embedding checksum mismatch.")
    return embeddings, manifest
