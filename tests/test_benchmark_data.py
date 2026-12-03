"""Checks for benchmark row identity, teacher provenance, and split roles."""
import copy
import json

import pytest
import torch
from torch_geometric.data import Data

from experiments.cora_wikics import benchmark_data as bd


def small_dataset(name="wikics"):
    masks = torch.eye(4, dtype=torch.bool)
    data = Data(x=torch.arange(12).reshape(4, 3).float(), y=torch.tensor([0, 1, 0, 1]),
                edge_index=torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]]),
                train_mask=masks[0], stopping_mask=masks[1], val_mask=masks[2], test_mask=masks[3])
    if name == "cora":
        data.stopping_mask = data.val_mask.clone()
    texts = [f"title {i}\narticle {i}" for i in range(4)]
    ids = [str(i + 20) for i in range(4)]
    metadata = bd._metadata(name, data, texts, ids, {"fixture": True}, "titles and articles only")
    return bd.BenchmarkDataset(name, data, texts, ids, metadata, 2, 1)


def fake_teacher(monkeypatch):
    calls = []

    def encode(texts, tokenizer, model, batch_size, progress=False):
        calls.extend(texts)
        rows = []
        for text in texts:
            value = int(bd.hash_json(text)[:6], 16)
            row = torch.arange(384, dtype=torch.float32) + value % 19 + 1
            rows.append(torch.nn.functional.normalize(row, dim=0))
        return torch.stack(rows)

    monkeypatch.setattr(bd, "load_teacher", lambda device: (None, None))
    monkeypatch.setattr(bd, "encode", encode)
    return calls


def test_wikics_stopping_and_validation_are_distinct_and_split_indexed():
    dataset = small_dataset()
    for key in ("train_mask", "stopping_mask", "val_mask"):
        dataset.data[key] = torch.stack((dataset.data[key], dataset.data[key].roll(1)), dim=1)
    # Keep the test mask disjoint in both splits; rotate only the three training-side rows.
    for key in ("train_mask", "stopping_mask", "val_mask"):
        dataset.data[key][:3, 1] = dataset.data[key][:3, 0].roll(1)
        dataset.data[key][3, 1] = False
    dataset.split_count = 2
    first, second = dataset.split(0), dataset.split(1)
    assert not torch.equal(first.stopping_mask, first.val_mask)
    assert not torch.equal(first.train_mask, second.train_mask)
    assert torch.equal(first.test_mask, second.test_mask)
    assert dataset.data.train_mask.ndim == 2
    with pytest.raises(ValueError, match="split index"):
        dataset.split(2)
    dataset.data.stopping_mask[:, 1] = dataset.data.train_mask[:, 1]
    with pytest.raises(ValueError, match="overlap"):
        dataset.split(1)


def test_cora_explicitly_reuses_validation_for_stopping():
    dataset = small_dataset("cora")
    graph = dataset.split(0)
    assert torch.equal(graph.stopping_mask, graph.val_mask)
    graph.stopping_mask = graph.train_mask.clone()
    with pytest.raises(ValueError, match="must equal"):
        bd.validate_masks(graph, stopping_is_validation=True)


def wiki_text_fixture():
    raw = {"labels": [0, 1, 0], "links": [[1, 2], [2], []]}
    meta = {"labels": {"0": "SECRET_CLASS_ZERO", "1": "SECRET_CLASS_ONE"}, "nodes": [
        {"id": 10, "title": "First", "label": "SECRET_CLASS_ZERO", "outlinks": [20, 30, 999],
         "tokens": [f"article{index}" for index in range(350)]},
        {"id": 20, "title": "Second", "label": "SECRET_CLASS_ONE", "outlinks": [30], "tokens": ["second"]},
        {"id": 30, "title": "Third", "label": "SECRET_CLASS_ZERO", "outlinks": [], "tokens": ["third"]},
    ]}
    return raw, meta


def test_wikics_text_excludes_label_and_truncates_before_tokenizer():
    raw, metadata = wiki_text_fixture()
    texts, ids = bd.wikics_text(raw, metadata)
    assert ids == ["10", "20", "30"]
    assert texts[0].startswith("First\narticle0 ")
    assert "article299" in texts[0] and "article300" not in texts[0]
    assert not any("SECRET_CLASS" in text for text in texts)
    changed = copy.deepcopy(metadata)
    changed["nodes"][0], changed["nodes"][2] = changed["nodes"][2], changed["nodes"][0]
    with pytest.raises(ValueError, match="outlink/row"):
        bd.wikics_text(raw, changed)


def test_checked_wikics_source_rejects_local_tampering(tmp_path):
    (tmp_path / "metadata.json").write_text('{"nodes": []}')
    with pytest.raises(ValueError, match="checksum"):
        bd._checked_wikics_file(tmp_path, "metadata.json")


def test_cora_text_checks_saved_hash_and_explicit_row_order(tmp_path):
    graph = small_dataset("cora").data
    records = [{"node_index": i, "paper_id": str(i), "paper_id_candidates": [str(i)],
                "title": f"Paper {i}", "abstract": "Some words"} for i in range(4)]
    text = tmp_path / "cora_text.jsonl"
    text.write_text("\n".join(json.dumps(row) for row in records) + "\n")
    metadata = {"text_sha256": bd.hash_file(text), "text_alignment_verified": True,
                "graph_id": bd.graph_fingerprint(graph), "node_count": 4,
                "sources": {"fixture": True}, "mapping_method": "fixture"}
    meta = tmp_path / "text_metadata.json"
    meta.write_text(json.dumps(metadata))
    assert len(bd._cora_text(graph, tmp_path)[0]) == 4
    text.write_text(text.read_text() + " ")
    with pytest.raises(ValueError, match="checksum"):
        bd._cora_text(graph, tmp_path)
    records.reverse()
    text.write_text("\n".join(json.dumps(row) for row in records) + "\n")
    metadata["text_sha256"] = bd.hash_file(text)
    meta.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="row order"):
        bd._cora_text(graph, tmp_path)


def test_fresh_teacher_readback_refuses_overwrite_and_changed_source(monkeypatch, tmp_path):
    calls = fake_teacher(monkeypatch)
    dataset = small_dataset()
    embeddings, manifest = bd.prepare_teacher(dataset, tmp_path)
    assert embeddings.shape == (4, 384)
    assert calls[:4] == dataset.texts
    assert manifest["fresh_generation"] is True
    assert manifest["labels_in_teacher_text"] is False
    assert manifest["manifest_sha256"]
    assert bd.load_prepared_teacher(dataset, tmp_path)[1] == manifest
    with pytest.raises(FileExistsError, match="overwrite"):
        bd.prepare_teacher(dataset, tmp_path)
    dataset.texts[0] = "changed input"
    with pytest.raises(ValueError, match="text or row identities changed"):
        bd.load_prepared_teacher(dataset, tmp_path)


def test_teacher_artifact_and_row_tampering_are_rejected(monkeypatch, tmp_path):
    fake_teacher(monkeypatch)
    dataset = small_dataset()
    bd.prepare_teacher(dataset, tmp_path)
    artifact_path = tmp_path / "teacher.pt"
    artifact = torch.load(artifact_path, weights_only=True)
    artifact["row_ids"].reverse()
    torch.save(artifact, artifact_path)
    with pytest.raises(ValueError, match="artifact checksum"):
        bd.load_prepared_teacher(dataset, tmp_path)
    # Even a rebuilt file checksum must not make reordered rows valid.
    manifest_path = tmp_path / "teacher_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifact_sha256"] = bd.hash_file(artifact_path)
    manifest.pop("manifest_sha256")
    manifest["manifest_sha256"] = bd.hash_json(manifest)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="row or source identity"):
        bd.load_prepared_teacher(dataset, tmp_path)


def test_teacher_manifest_tampering_is_rejected(monkeypatch, tmp_path):
    fake_teacher(monkeypatch)
    dataset = small_dataset()
    bd.prepare_teacher(dataset, tmp_path)
    manifest_path = tmp_path / "teacher_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["revision"] = "another-model"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest checksum"):
        bd.load_prepared_teacher(dataset, tmp_path)
