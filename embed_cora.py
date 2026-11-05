"""Generate frozen, row-aligned Cora teacher embeddings."""
import argparse
import hashlib
import json
import os
import platform
import tempfile
import time
from collections import Counter
from pathlib import Path

import huggingface_hub
import safetensors
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModel, AutoTokenizer

from gnn import resolve_device, synchronize
from train_cora import graph_fingerprint, setup

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MASKS = ("train_mask", "val_mask", "test_mask")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_inputs(run_dir, text_path, metadata_path):
    graph = torch.load(run_dir / "graph.pt", map_location="cpu", weights_only=True)
    gcn = torch.load(run_dir / "embeddings.pt", map_location="cpu", weights_only=True)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    raw = text_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    graph_id = graph_fingerprint(graph)
    require(graph_id == graph["graph_id"] == gcn["graph_id"] == metadata["graph_id"],
            "Graph fingerprints do not match.")
    require(metadata.get("text_alignment_verified") is True, "Verified text alignment is required.")
    require(bool(metadata.get("mapping_method")), "Mapping method is required.")
    require(metadata.get("text_sha256") == digest, "Text file checksum does not match.")
    require(bool(metadata.get("sources") or metadata.get("source")), "Text provenance is required.")
    n = graph["x"].shape[0]
    require(metadata.get("node_count") == n, "Metadata node count does not match.")
    rows = torch.arange(n)
    require(n > 0 and torch.equal(graph["node_index"], rows)
            and torch.equal(gcn["node_index"], rows), "Node row order does not match.")
    require(gcn["embeddings"].ndim == 2 and gcn["embeddings"].shape[0] == n,
            "GCN embedding rows do not match.")
    require(torch.equal(graph["y"], gcn["y"]), "Saved labels do not match.")
    for key in MASKS:
        require(graph[key].dtype == torch.bool and graph[key].shape == (n,)
                and torch.equal(graph[key], gcn[key]), f"Invalid {key}.")
    require(not torch.stack([graph[key] for key in MASKS]).sum(0).gt(1).any(),
            "Split masks overlap.")
    records = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    require(len(records) == n, "Text row count does not match graph.")
    paper_ids, candidate_lists, texts, candidate_groups = [], [], [], {}
    for i, record in enumerate(records):
        require(isinstance(record, dict) and set(record) == {
            "node_index", "paper_id", "paper_id_candidates", "title", "abstract"},
            f"Invalid text fields at row {i}.")
        require(type(record["node_index"]) is int and record["node_index"] == i,
                f"Text is not in graph row order at row {i}.")
        require(all(isinstance(record[key], str) for key in ("title", "abstract")),
                f"Invalid text types at row {i}.")
        paper_id, candidates = record["paper_id"], record["paper_id_candidates"]
        require(isinstance(candidates, list) and bool(candidates)
                and all(isinstance(value, str) and bool(value.strip()) for value in candidates)
                and len(candidates) == len(set(candidates)), f"Invalid paper ID candidates at row {i}.")
        require((paper_id is None and len(candidates) > 1)
                or (isinstance(paper_id, str) and candidates == [paper_id]),
                f"Paper ID does not match candidates at row {i}.")
        group = (frozenset(candidates), record["title"], record["abstract"])
        for candidate in candidates:
            require(candidate not in candidate_groups
                    or (paper_id is None and candidate_groups[candidate] == group),
                    f"Inconsistent candidate mapping at row {i}.")
            candidate_groups[candidate] = group
        text = (record["title"].strip() + "\n" + record["abstract"].strip()).strip()
        require(bool(text), f"Missing paper text at row {i}.")
        paper_ids.append(paper_id)
        candidate_lists.append(candidates)
        texts.append(text)
    require(metadata.get("ambiguous_id_rows") == paper_ids.count(None),
            "Ambiguous paper ID count does not match.")
    ambiguous = [i for i, paper_id in enumerate(paper_ids) if paper_id is None]
    require(metadata.get("unique_id_rows") == n - len(ambiguous),
            "Unique paper ID count does not match.")
    require(metadata.get("ambiguous_node_indices") == ambiguous,
            "Ambiguous node indices do not match.")
    groups = Counter(frozenset(candidates) for candidates in candidate_lists)
    require(all(count == len(candidates) for candidates, count in groups.items()),
            "Candidate group size does not match its row count.")
    missing = {"missing_titles": sum(not record["title"].strip() for record in records),
               "missing_abstracts": sum(not record["abstract"].strip() for record in records)}
    require(all(metadata.get(key) == count for key, count in missing.items()),
            "Missing text field counts do not match.")
    require(metadata.get("empty_combined_texts") == 0, "Empty text count does not match.")
    special = ambiguous[:1]
    for key in ("title", "abstract"):
        special.extend(next(([i] for i, record in enumerate(records) if not record[key].strip()), []))
    return graph, metadata, digest, paper_ids, candidate_lists, texts, missing, special


def load_teacher(device="cpu"):
    device = resolve_device(device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False)
    model = AutoModel.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=False,
        use_safetensors=True, attn_implementation="eager",
    ).to(device).eval().requires_grad_(False)
    require(model.config._commit_hash == REVISION, "Teacher revision does not match.")
    return tokenizer, model


@torch.inference_mode()
def encode(texts, tokenizer, model, batch_size=32, progress=False):
    require(batch_size > 0, "Batch size must be positive.")
    require(not model.training and all(not p.requires_grad for p in model.parameters()),
            "Teacher must be frozen and in evaluation mode.")
    batches = []
    device = next(model.parameters()).device
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                           max_length=256, return_tensors="pt")
        tokens = {key: value.to(device) for key, value in tokens.items()}
        hidden = model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        batches.append(F.normalize(pooled, p=2, dim=1).float().cpu())
        if progress and ((start // batch_size + 1) % 10 == 0 or start + batch_size >= len(texts)):
            print(f"Encoded {min(start + batch_size, len(texts))}/{len(texts)} papers", flush=True)
    return torch.cat(batches)


def validate_embeddings(embeddings, n):
    require(embeddings.shape == (n, 384) and embeddings.dtype == torch.float32
            and embeddings.device.type == "cpu", "Invalid teacher tensor shape, dtype, or device.")
    require(not embeddings.requires_grad and bool(torch.isfinite(embeddings).all()),
            "Teacher embeddings must be finite and detached.")
    torch.testing.assert_close(embeddings.norm(dim=1), torch.ones(n), rtol=1e-5, atol=1e-6)


def generate(run_dir, text_path, metadata_path, output=None, batch_size=32, device="cpu"):
    device = setup({"seed": 42, "cpu_threads": 2}, device)
    run_dir, text_path, metadata_path = map(Path, (run_dir, text_path, metadata_path))
    output = Path(output) if output is not None else run_dir / "teacher_embeddings.pt"
    metrics_name = "teacher_metrics.json" if output.name == "teacher_embeddings.pt" else f"{output.stem}_metrics.json"
    metrics_path = output.with_name(metrics_name)
    require(batch_size > 0, "Batch size must be positive.")
    for path in (output, metrics_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    graph, metadata, digest, paper_ids, candidates, texts, missing, special = load_inputs(
        run_dir, text_path, metadata_path)
    synchronize(device)
    started = time.perf_counter()
    tokenizer, model = load_teacher(device)
    token_lengths = [len(ids) for ids in tokenizer(
        texts, padding=False, truncation=False, verbose=False)["input_ids"]]
    preprocessing = {**missing, "truncated_rows": sum(length > 256 for length in token_lengths),
                     "max_original_tokens": max(token_lengths), "token_count_includes_specials": True}
    embeddings = encode(texts, tokenizer, model, batch_size, progress=True)
    validate_embeddings(embeddings, len(texts))
    sample = sorted({0, len(texts) // 2, len(texts) - 1, *special,
                     token_lengths.index(min(token_lengths)), token_lengths.index(max(token_lengths))})
    fresh = encode([texts[i] for i in sample], tokenizer, model, batch_size=1)
    rtol, atol = (1e-4, 1e-5) if device.type == "cuda" else (1e-5, 1e-6)
    torch.testing.assert_close(embeddings[sample], fresh, rtol=rtol, atol=atol)
    synchronize(device)
    runtime = {"device": str(device), "cpu_threads": torch.get_num_threads(),
               "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
               "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
               "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    versions = {"python": platform.python_version(), **{
        module.__name__: str(module.__version__)
        for module in (torch, transformers, huggingface_hub, safetensors)}}
    artifact = {
        "schema_version": 1, "embeddings": embeddings, "paper_ids": paper_ids,
        "paper_id_candidates": candidates,
        "node_index": graph["node_index"], **{key: graph[key] for key in MASKS},
        "alignment_mask": graph["train_mask"].clone(), "graph_id": graph["graph_id"],
        "node_index_kind": "pyg_planetoid_row", "text_sha256": digest,
        "text_metadata": metadata, "model": MODEL, "revision": REVISION,
        "pooling": "attention_mask_mean", "normalization": "l2", "max_length": 256,
        "versions": versions, "preprocessing": preprocessing, "runtime": runtime,
        "mapping_evidence": "Verified preprocessing metadata; graph fingerprint and text checksum checked.",
    }
    metrics = {
        "passed": True, "embedding_shape": list(embeddings.shape), "graph_id": graph["graph_id"],
        "text_sha256": digest, "model": MODEL, "revision": REVISION,
        "generation_seconds": time.perf_counter() - started, "batch_size": batch_size,
        "cpu_threads": torch.get_num_threads(), "alignment_nodes": int(graph["train_mask"].sum()),
        "ambiguous_id_rows": paper_ids.count(None), **preprocessing,
        "sample_indices": sample, "sample_max_abs_difference": float((embeddings[sample] - fresh).abs().max()),
        "sample_rtol": rtol, "sample_atol": atol, "runtime": runtime,
        "checks": ["graph and text identity", "row order and masks", "frozen teacher",
                   "finite unit vectors", "sample re-encoding", "artifact reload"],
        "versions": versions,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary, published = [], []
    try:
        for destination in (output, metrics_path):
            fd, name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=output.parent)
            os.close(fd)
            temporary.append(Path(name))
        torch.save(artifact, temporary[0])
        saved = torch.load(temporary[0], map_location="cpu", weights_only=True)
        validate_embeddings(saved["embeddings"], len(texts))
        for key, value in artifact.items():
            require(torch.equal(saved[key], value) if isinstance(value, torch.Tensor)
                    else saved[key] == value, f"Reload mismatch: {key}")
        temporary[1].write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        # Hard links publish completed files atomically without replacing an existing file.
        for source, destination in zip(temporary, (output, metrics_path)):
            os.link(source, destination)
            published.append(destination)
    except BaseException:
        for path in published:
            path.unlink(missing_ok=True)
        raise
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)
    print(f"Saved {output}: {list(embeddings.shape)}; alignment uses {metrics['alignment_nodes']} train nodes.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--text-meta", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    generate(args.run_dir, args.text, args.text_meta, args.output, args.batch_size, args.device)


if __name__ == "__main__":
    main()
