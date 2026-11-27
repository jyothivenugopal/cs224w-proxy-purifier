"""Compact exports preserve scores and reject damaged or mismatched evidence."""
import gzip
import json

import numpy as np
import pytest

from export_benchmark import (VARIANTS, audit_compact, export_run, json_digest,
                              sample_curve, sha256, verify_export, write_json)


@pytest.fixture
def run(tmp_path):
    root, code = tmp_path / "raw", tmp_path / "code"
    root.mkdir()
    code.mkdir()
    (code / "model.py").write_text("# Exact source for this fixture.\n")
    config = {"datasets": {"wikics": {"splits": [0], "seeds": [42, 43]}},
              "architectures": ["gcn"]}
    config_hash = json_digest(config)
    source_files = {"model.py": sha256(code / "model.py")}
    manifest = {"config": config, "config_sha256": config_hash,
                "source": {"file_sha256": source_files, "source_sha256": json_digest(source_files)}}
    write_json(root / "config.json", config)
    write_json(root / "manifest.json", manifest)
    dataset = root / "datasets" / "wikics"
    dataset.mkdir(parents=True)
    (dataset / "teacher.pt").write_bytes(b"teacher tensor remains local")
    (dataset / "graph.pt").write_bytes(b"graph tensor remains local")
    teacher = {"dataset": "wikics", "model": "pinned-teacher", "revision": "abc",
               "artifact_sha256": sha256(dataset / "teacher.pt"),
               "graph_artifact_sha256": sha256(dataset / "graph.pt"),
               "data_provenance": {"name": "wikics", "note": "caf\u00e9"}}
    teacher["manifest_sha256"] = json_digest(teacher, ensure_ascii=False)
    write_json(dataset / "teacher_manifest.json", teacher)
    selection = {"config_sha256": config_hash, "training_record_sha256": {}, "selections": {}}
    records = []
    labels = np.array([0, 1, 0, 1, 0, 1])
    predictions = np.array([0, 1, 0, 0, 1, 1])
    masks = {name: np.array([i in nodes for i in range(6)]) for name, nodes in {
        "train_mask": [0], "stopping_mask": [1], "val_mask": [2, 3], "test_mask": [4, 5]}.items()}
    for seed in [42, 43]:
        job = {"dataset": "wikics", "architecture": "gcn", "split": 0, "seed": seed}
        key = f"wikics-gcn-split00-seed{seed}"
        train_dir, eval_dir = root / "jobs" / key, root / "evaluation" / key
        train_dir.mkdir(parents=True)
        eval_dir.mkdir(parents=True)
        history = [{"epoch": n, "train_loss": 1 / n, "val_loss": 1 / (n + 1)} for n in range(1, 81)]
        with gzip.open(train_dir / "backbone_history.json.gz", "wt") as stream:
            json.dump(history, stream)
        (train_dir / "backbone.pt").write_bytes(b"local model tensor")
        training = {**job, "config_sha256": config_hash, "joint": {"best_epoch": 37}, "variants": {},
                    "input_identity": {"teacher": teacher, "dataset": teacher["data_provenance"]},
                    "artifact_sha256": {path.name: sha256(path) for path in train_dir.iterdir()}}
        write_json(train_dir / "training.json", training)
        selection["training_record_sha256"][key] = sha256(train_dir / "training.json")
        for variant in VARIANTS:
            checkpoint = eval_dir / f"{variant}_model.pt"
            checkpoint.write_bytes(b"selected model tensor")
            path = eval_dir / f"{variant}_predictions.npz"
            np.savez_compressed(path, logits=np.eye(2)[predictions], predictions=predictions,
                                labels=labels, node_index=np.arange(6), **masks)
            metric = {"accuracy": .5, "macro_f1": 1 / 3, "n_nodes": 2}
            records.append({**job, "variant": variant, "test": metric, "validation": metric,
                            "predictions_path": path.relative_to(root).as_posix(),
                            "predictions_sha256": sha256(path),
                            "checkpoint_path": checkpoint.relative_to(root).as_posix(),
                            "checkpoint_sha256": sha256(checkpoint)})
    write_json(root / "selection.json", selection)
    write_json(root / "results.json", {"config_sha256": config_hash,
                                       "selection_sha256": sha256(root / "selection.json"), "records": records})
    write_json(root / "summary.json", {"results_sha256": sha256(root / "results.json")})
    write_json(root / "prediction_audit.json", {"status": "passed", "records_checked": 10})
    (root / "RESULTS.md").write_text("# Results\n\nSynthetic audit fixture.\n")
    (root / "results.png").write_bytes(b"fixture chart bytes")
    return root, code, tmp_path / "published"


def test_roundtrip_copies_evidence_and_recomputes_scores_without_tensors(run):
    root, code, output = run
    audit = export_run(root, output, source_dir=code)
    assert audit == verify_export(output)
    assert audit["records_checked"] == 10
    assert audit["records"][0]["test"]["macro_f1"] == pytest.approx(1 / 3)
    assert (output / "results.json").read_bytes() == (root / "results.json").read_bytes()
    with np.load(output / "predictions.npz", allow_pickle=False) as values:
        assert len(values.files) == 16  # Ten models share six split arrays.
        assert all("logits" not in key for key in values.files)
        assert values["wikics-gcn-split00-seed42-joint__predictions"].dtype == np.uint8
    assert not list(output.rglob("*.pt"))
    with gzip.open(output / "training_evidence.json.gz", "rt") as stream:
        training = json.load(stream)
    curve = training["wikics-gcn-split00-seed42"]["curves"]["backbone_history.json.gz"]
    assert curve["total_epochs"] == 80
    assert len(curve["points"]) <= 52
    assert 37 in {row["epoch"] for row in curve["points"]}
    assert str(root) not in (output / "raw_artifacts.json").read_text()
    with pytest.raises(FileExistsError):
        export_run(root, output, source_dir=code)


def test_detects_published_file_tamper(run):
    root, code, output = run
    export_run(root, output, source_dir=code)
    (output / "RESULTS.md").write_text("Changed results")
    with pytest.raises(ValueError, match="checksum"):
        verify_export(output)


def test_independent_audit_rejects_wrong_metrics_even_without_hash_check(run):
    root, code, output = run
    export_run(root, output, source_dir=code)
    results = json.loads((output / "results.json").read_text())
    results["records"][0]["test"]["macro_f1"] = .5
    write_json(output / "results.json", results)
    with pytest.raises(ValueError, match="metric"):
        audit_compact(output)


@pytest.mark.parametrize("kind", ["prediction", "training", "source", "path"])
def test_export_rejects_changed_raw_evidence_and_leaves_no_partial_output(run, kind):
    root, code, output = run
    if kind == "prediction":
        next((root / "evaluation").rglob("*.npz")).write_bytes(b"corrupt")
    elif kind == "training":
        next((root / "jobs").rglob("*.pt")).write_bytes(b"changed")
    elif kind == "source":
        (code / "model.py").write_text("# changed source\n")
    else:
        (root / "RESULTS.md").write_text("Saved at /Users/example/private-run\n")
    with pytest.raises(ValueError):
        export_run(root, output, source_dir=code)
    assert not output.exists()
    assert not list(output.parent.glob(".benchmark-export-*"))


def test_curve_keeps_endpoints_and_best_epoch():
    history = [{"epoch": i, "loss": 1 / i} for i in range(1, 1001)]
    sampled = sample_curve(history, best_epoch=57)
    epochs = {row["epoch"] for row in sampled["points"]}
    assert {1, 57, 1000} <= epochs
    assert len(epochs) <= 52


@pytest.mark.parametrize("kind", ["shared_labels", "argmax", "row_order"])
def test_rejects_semantic_corruption_even_with_updated_file_checksums(run, kind):
    root, code, output = run
    results = json.loads((root / "results.json").read_text())
    row = results["records"][1]
    path = root / row["predictions_path"]
    with np.load(path, allow_pickle=False) as values:
        arrays = {key: values[key] for key in values.files}
    if kind == "shared_labels":
        arrays["labels"][0] = 1
    elif kind == "argmax":
        arrays["predictions"][0] = 1
    else:
        arrays["node_index"][[0, 1]] = arrays["node_index"][[1, 0]]
    np.savez_compressed(path, **arrays)
    row["predictions_sha256"] = sha256(path)
    write_json(root / "results.json", results)
    write_json(root / "summary.json", {"results_sha256": sha256(root / "results.json")})
    with pytest.raises(ValueError, match="rows or masks|disagree|node order"):
        export_run(root, output, source_dir=code)
    assert not output.exists()


@pytest.mark.parametrize("kind", ["teacher.pt", "graph.pt", "manifest_checksum", "manifest_rehashed",
                                  "tensor_and_manifest_rehashed"])
def test_dataset_artifacts_must_match_frozen_training_identity(run, kind):
    root, code, output = run
    dataset = root / "datasets" / "wikics"
    path = dataset / "teacher_manifest.json"
    teacher = json.loads(path.read_text())
    if kind in ("teacher.pt", "graph.pt"):
        (dataset / kind).write_bytes(b"changed tensor")
    else:
        teacher["model"] = "different-teacher"
        if kind == "tensor_and_manifest_rehashed":
            (dataset / "teacher.pt").write_bytes(b"different teacher tensor")
            teacher["artifact_sha256"] = sha256(dataset / "teacher.pt")
        if kind != "manifest_checksum":
            teacher.pop("manifest_sha256")
            teacher["manifest_sha256"] = json_digest(teacher, ensure_ascii=False)
        write_json(path, teacher)
    with pytest.raises(ValueError, match="checksum mismatch|data/teacher identity mismatch"):
        export_run(root, output, source_dir=code)
    assert not output.exists()


def test_every_training_job_must_match_the_dataset_manifest(run):
    root, code, output = run
    key = "wikics-gcn-split00-seed43"
    path = root / "jobs" / key / "training.json"
    training = json.loads(path.read_text())
    training["input_identity"]["teacher"]["revision"] = "different"
    write_json(path, training)
    selection = json.loads((root / "selection.json").read_text())
    selection["training_record_sha256"][key] = sha256(path)
    write_json(root / "selection.json", selection)
    results = json.loads((root / "results.json").read_text())
    results["selection_sha256"] = sha256(root / "selection.json")
    write_json(root / "results.json", results)
    write_json(root / "summary.json", {"results_sha256": sha256(root / "results.json")})
    with pytest.raises(ValueError, match="data/teacher identity mismatch.*seed43"):
        export_run(root, output, source_dir=code)
    assert not output.exists()
