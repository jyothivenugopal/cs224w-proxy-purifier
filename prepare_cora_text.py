"""Align original Cora text to an existing Planetoid graph without changing its rows."""
import argparse
import collections
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from train_cora import graph_fingerprint

ARCHIVE_URL = "https://drive.google.com/file/d/1hxE0OPR7VLEHesr48WisynuoNMhXJbpl/view"
ARCHIVE_SHA256 = "4449b98350598f1e5ed1726923410adf116a6ac3c8fd5dcea40e67ad296869fa"
TEXT_TEMPLATE = "Strip title and abstract, join with one newline, then strip the result; no added labels."


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def groups(signatures):
    result = collections.defaultdict(list)
    for row, signature in enumerate(signatures):
        result[signature].append(row)
    return dict(result)


def refine(signatures, neighbors):
    return [sha256((signatures[i] + "".join(sorted(signatures[j] for j in adjacent))).encode())
            for i, adjacent in enumerate(neighbors)]


def prepare(archive_path, graph_path, output_dir):
    output_dir = Path(output_dir)
    for name in ("cora_text.jsonl", "extraction_provenance.json", "text_metadata.json"):
        if (output_dir / name).exists():
            raise FileExistsError(f"Refusing to overwrite {output_dir / name}")
    archive_path = Path(archive_path)
    digest = hashlib.sha256()
    with archive_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    require(digest.hexdigest() == ARCHIVE_SHA256, "Original Cora archive checksum mismatch")
    graph_bytes = Path(graph_path).read_bytes()
    graph = torch.load(io.BytesIO(graph_bytes), map_location="cpu", weights_only=True)
    graph_id = graph_fingerprint(graph)
    require(graph_id == graph["graph_id"], "Saved graph fingerprint mismatch")
    node_count, feature_count = graph["x"].shape
    require(torch.equal(graph["node_index"], torch.arange(node_count)), "Unexpected graph row indices")

    with zipfile.ZipFile(archive_path) as archive:
        source_files = {name: archive.read("cora_orig/" + name) for name in ("cora.content", "cora.cites", "mccallum/cora/papers")}
        content = np.loadtxt(io.StringIO(source_files["cora.content"].decode()), dtype=str)
        paper_ids = content[:, 0].tolist()
        require(content.shape == (node_count, feature_count + 2), "Cora content shape mismatch")
        require(len(set(paper_ids)) == node_count, "Duplicate content paper IDs")
        raw_features = content[:, 1:-1].astype(np.float32)
        require(np.isin(raw_features, (0, 1)).all(), "Expected binary Cora features")
        pyg_features = (graph["x"].numpy() > 0).astype(np.uint8)
        id_to_row = {pid: i for i, pid in enumerate(paper_ids)}
        raw_neighbors = [set() for _ in paper_ids]
        pyg_neighbors = [set() for _ in paper_ids]
        for left, right in np.loadtxt(io.StringIO(source_files["cora.cites"].decode()), dtype=str):
            i, j = id_to_row[left], id_to_row[right]
            if i != j:
                raw_neighbors[i].add(j)
                raw_neighbors[j].add(i)
        for i, j in graph["edge_index"].T.tolist():
            pyg_neighbors[i].add(j)
        raw_signatures = [sha256(row.tobytes()) for row in raw_features.astype(np.uint8)]
        pyg_signatures = [sha256(row.tobytes()) for row in pyg_features]
        refinement = []
        for iteration in range(3):
            require(collections.Counter(raw_signatures) == collections.Counter(pyg_signatures), "Feature/neighbor signatures differ")
            raw_groups, pyg_groups = groups(raw_signatures), groups(pyg_signatures)
            refinement.append({"iteration": iteration, "unique_rows": sum(len(g) == 1 for g in pyg_groups.values()),
                               "ambiguous_rows": sum(len(g) for g in pyg_groups.values() if len(g) > 1)})
            if iteration < 2:
                raw_signatures = refine(raw_signatures, raw_neighbors)
                pyg_signatures = refine(pyg_signatures, pyg_neighbors)

        # A graph-equivalence witness is not a claimed identity for duplicate rows.
        witness = {p: r for signature, rows in pyg_groups.items() for p, r in zip(rows, raw_groups[signature])}
        raw_edges = {(i, j) for i, adjacent in enumerate(raw_neighbors) for j in adjacent}
        mapped_edges = {(witness[i], witness[j]) for i, j in graph["edge_index"].T.tolist()}
        require(raw_edges == mapped_edges, "Mapped citation edges differ from saved graph")
        require(len(raw_edges) == graph["edge_index"].shape[1], "Duplicate saved graph edges")
        normalized = torch.tensor(raw_features)
        normalized = normalized / normalized.sum(1, keepdim=True).clamp(min=1)
        require(torch.equal(normalized[[witness[i] for i in range(node_count)]], graph["x"]), "Normalized features differ")
        for raw_rows in raw_groups.values():
            for a in raw_rows:
                for b in raw_rows:
                    if a >= b:
                        continue
                    require(torch.equal(normalized[a], normalized[b]), "Candidate feature rows differ")
                    swapped = {(b if i == a else a if i == b else i,
                                b if j == a else a if j == b else j) for i, j in raw_edges}
                    require(swapped == raw_edges, "Unresolved candidates are not interchangeable graph nodes")

        # Use the last filename per ID, as TAPE does; parse every file independently.
        filenames = {}
        for line in source_files["mccallum/cora/papers"].decode("utf-8").splitlines():
            fields = line.split("\t")
            filenames[fields[0]] = fields[1]
        texts, extraction_provenance = [], []
        for pid in paper_ids:
            name = "cora_orig/mccallum/cora/extractions/" + filenames[pid]
            payload = archive.read(name)
            lines = payload.decode("utf-8").splitlines()
            titles = [line[len("Title:"):].strip() for line in lines if line.startswith("Title:")]
            abstracts = [line[len("Abstract:"):].strip() for line in lines if line.startswith("Abstract:")]
            require(len(titles) <= 1 and len(abstracts) <= 1, "Multiple title/abstract fields")
            title, abstract = titles[0] if titles else "", abstracts[0] if abstracts else ""
            require(bool(title or abstract), "No title or abstract for paper " + pid)
            texts.append((title, abstract))
            extraction_provenance.append({"paper_id": pid, "file": name, "sha256": sha256(payload)})
        records = []
        for row, signature in enumerate(pyg_signatures):
            candidates = raw_groups[signature]
            require(len({texts[i] for i in candidates}) == 1, "Candidate IDs have different text")
            title, abstract = texts[candidates[0]]
            records.append({"node_index": row, "paper_id": paper_ids[candidates[0]] if len(candidates) == 1 else None,
                            "paper_id_candidates": [paper_ids[i] for i in candidates], "title": title, "abstract": abstract})

    canonical = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for r in records).encode("utf-8")
    metadata = {
        "schema_version": 1, "graph_id": graph_id, "text_sha256": sha256(canonical),
        "text_sha256_scope": "Exact UTF-8 bytes of cora_text.jsonl", "text_alignment_verified": True,
        "sources": {"archive_url": ARCHIVE_URL, "archive_sha256": ARCHIVE_SHA256, "archive_bytes": archive_path.stat().st_size,
                    "loader_reference": "https://github.com/XiaoxinHe/TAPE/blob/main/core/data_utils/load_cora.py",
                    "graph_pt_sha256": sha256(graph_bytes), "files_sha256": {k: sha256(v) for k, v in source_files.items()}},
        "mapping_method": "Binary feature signatures refined twice with neighbor-signature multisets; exact normalized-feature and full-edge comparison; all permutations within remaining groups verified as graph automorphisms; identical title/abstract across every remaining candidate.",
        "text_source_rule": "Last filename per paper ID in original papers file; independently parse Title/Abstract; omit missing fields without carrying text between records.",
        "teacher_input_template": TEXT_TEMPLATE,
        "node_count": node_count, "unique_id_rows": sum(r["paper_id"] is not None for r in records),
        "ambiguous_id_rows": sum(r["paper_id"] is None for r in records),
        "ambiguous_node_indices": [r["node_index"] for r in records if r["paper_id"] is None],
        "missing_titles": sum(not r["title"] for r in records), "missing_abstracts": sum(not r["abstract"] for r in records),
        "empty_combined_texts": sum(not (r["title"] or r["abstract"]) for r in records),
        "proof": {"normalized_features_exact": True, "all_directed_edges_exact": True, "directed_edge_entries": len(raw_edges),
                  "row_order_and_saved_masks_unchanged": True, "labels_used_for_mapping": False,
                  "all_remaining_candidate_permutations_preserve_graph": True, "all_candidate_texts_identical_per_row": True,
                  "refinement": refinement, "ambiguous_groups": [{"pyg_rows": rows, "candidate_paper_ids": [paper_ids[i] for i in raw_groups[sig]]}
                                                                for sig, rows in pyg_groups.items() if len(rows) > 1]},
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "cora_text.jsonl").write_bytes(canonical)
    (output_dir / "extraction_provenance.json").write_text(json.dumps(extraction_provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "text_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: metadata[key] for key in ("graph_id", "text_sha256", "node_count", "unique_id_rows", "ambiguous_id_rows", "missing_titles", "missing_abstracts", "empty_combined_texts")}, indent=2))
    return records, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.graph, args.output_dir)
