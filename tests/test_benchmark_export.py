"""Compact exports preserve scores and reject damaged or mismatched evidence."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from experiments.cora_wikics.export_benchmark import (COMPRESSED_JSON, VARIANTS, audit_compact, export_run, json_digest,
                              read_json, read_json_bytes, sample_curve, sha256, verify_export, write_json)
from experiments.cora_wikics.summarize_benchmark import report_markdown, summarize
from tests.test_benchmark_evidence_audit import make_analysis_fixture


@pytest.fixture
def run(tmp_path):
    root, code = tmp_path / "raw", tmp_path / "code"
    root.mkdir()
    code.mkdir()
    (code / "model.py").write_text("# Exact source for this fixture.\n")
    analysis = make_analysis_fixture()
    config = analysis["config"]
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
    selection = analysis["selection"]
    selection["training_record_sha256"] = {}
    source_rows = {(row["seed"], row["variant"]): row for row in analysis["results"]["records"]}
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
        training = analysis["training_evidence"][key]["record"]
        training.update(input_identity={"teacher": teacher, "dataset": teacher["data_provenance"]},
                        artifact_sha256={path.name: sha256(path) for path in train_dir.iterdir()})
        write_json(train_dir / "training.json", training)
        selection["training_record_sha256"][key] = sha256(train_dir / "training.json")
        for variant in VARIANTS:
            checkpoint = eval_dir / f"{variant}_model.pt"
            checkpoint.write_bytes(b"selected model tensor")
            path = eval_dir / f"{variant}_predictions.npz"
            np.savez_compressed(path, logits=np.eye(2)[predictions], predictions=predictions,
                                labels=labels, node_index=np.arange(6), **masks)
            metric = {"accuracy": .5, "macro_f1": 1 / 3, "n_nodes": 2}
            records.append({**source_rows[(seed, variant)], "test": metric, "validation": metric,
                            "predictions_path": path.relative_to(root).as_posix(),
                            "predictions_sha256": sha256(path),
                            "checkpoint_path": checkpoint.relative_to(root).as_posix(),
                            "checkpoint_sha256": sha256(checkpoint)})
    write_json(root / "selection.json", selection)
    results = {**analysis["results"], "selection_sha256": sha256(root / "selection.json"), "records": records}
    write_json(root / "results.json", results)
    summary = {**summarize(results, config), "results_sha256": sha256(root / "results.json")}
    write_json(root / "summary.json", summary)
    write_json(root / "prediction_audit.json", {"status": "passed", "records_checked": 10})
    (root / "RESULTS.md").write_bytes(report_markdown(summary).encode("utf-8"))
    (root / "results.png").write_bytes(b"fixture chart bytes")
    return root, code, tmp_path / "published"


def test_roundtrip_copies_evidence_and_recomputes_scores_without_tensors(run):
    root, code, output = run
    audit = export_run(root, output, source_dir=code)
    assert audit == verify_export(output)
    assert audit["records_checked"] == 10
    assert audit["records"][0]["test"]["macro_f1"] == pytest.approx(1 / 3)
    assert read_json_bytes(output / "results.json") == (root / "results.json").read_bytes()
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
    assert str(root) not in read_json_bytes(output / "raw_artifacts.json").decode()
    with pytest.raises(FileExistsError):
        export_run(root, output, source_dir=code)


@pytest.mark.parametrize("stage", ["export", "verify"])
def test_text_io_uses_utf8_lf_when_platform_defaults_differ(run, monkeypatch, stage):
    root, code, output = run
    report = (root / "RESULTS.md").read_bytes()
    assert "±" in report.decode("utf-8")
    with pytest.raises(UnicodeDecodeError):
        report.decode("ascii")
    if stage == "verify":
        export_run(root, output, source_dir=code)
    read_text = Path.read_text
    write_text = Path.write_text

    def ascii_default_read(path, encoding=None, errors=None, **kwargs):
        return read_text(path, encoding=encoding or "ascii", errors=errors, **kwargs)

    def platform_default_write(path, data, encoding=None, errors=None, newline=None):
        return write_text(path, data, encoding=encoding or "ascii", errors=errors,
                          newline="\r\n" if newline is None else newline)

    monkeypatch.setattr(Path, "read_text", ascii_default_read)
    monkeypatch.setattr(Path, "write_text", platform_default_write)
    audit = export_run(root, output, source_dir=code) if stage == "export" else verify_export(output)
    assert audit["records_checked"] == 10
    assert audit["analysis_checks"]["report_checked"] is True
    assert (output / "RESULTS.md").read_bytes() == report
    assert b"\r\n" not in (output / "PUBLICATION.md").read_bytes()


def test_detects_published_file_tamper(run):
    root, code, output = run
    export_run(root, output, source_dir=code)
    (output / "RESULTS.md").write_text("Changed results")
    with pytest.raises(ValueError, match="checksum"):
        verify_export(output)


def test_independent_audit_rejects_wrong_metrics_even_without_hash_check(run):
    root, code, output = run
    export_run(root, output, source_dir=code)
    results = read_json(output / "results.json")
    results["records"][0]["test"]["macro_f1"] = .5
    write_json(output / "results.json.gz", results)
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


def refresh_export_manifest(root, *, version=None):
    """Refresh outer checksums so a test can exercise the inner contracts."""
    path = root / "export_manifest.json"
    manifest = read_json(path)
    manifest.pop("manifest_sha256")
    if version is not None:
        manifest.update(schema_version=version, format=f"cs224w-compact-evidence-v{version}")
    files = {}
    for item in root.rglob("*"):
        if not item.is_file() or item == path:
            continue
        evidence = {"sha256": sha256(item), "bytes": item.stat().st_size}
        if manifest["schema_version"] == 2 and item.name.endswith(".json.gz"):
            data = gzip.decompress(item.read_bytes())
            evidence.update(uncompressed_sha256=hashlib.sha256(data).hexdigest(), uncompressed_bytes=len(data))
        files[item.relative_to(root).as_posix()] = evidence
    manifest["files"] = files
    manifest["run_manifest_sha256"] = hashlib.sha256(read_json_bytes(root / "manifest.json")).hexdigest()
    manifest["manifest_sha256"] = json_digest(manifest)
    write_json(path, manifest)


def test_v2_gzip_preserves_original_json_bytes_and_records_both_hashes(run):
    root, code, output = run
    # Preserve actual Unicode, CRLF, spacing, and trailing whitespace exactly.
    data = b'{\r\n   "status": "passed", "note": "caf\xc3\xa9", "records_checked": 10\r\n}\r\n  '
    (root / "prediction_audit.json").write_bytes(data)
    export_run(root, output, source_dir=code)
    manifest = read_json(output / "export_manifest.json")
    assert (manifest["schema_version"], manifest["format"]) == (2, "cs224w-compact-evidence-v2")
    for name in COMPRESSED_JSON:
        assert not (output / name).exists()
        packed = output / (name + ".gz")
        original = gzip.decompress(packed.read_bytes())
        entry = manifest["files"][packed.name]
        assert entry["sha256"] == sha256(packed)
        assert entry["uncompressed_sha256"] == hashlib.sha256(original).hexdigest()
        assert entry["uncompressed_bytes"] == len(original)
        assert packed.read_bytes()[4:8] == b"\0\0\0\0"  # Stable gzip timestamp.
        if (root / name).exists():
            assert original == (root / name).read_bytes()
    assert read_json_bytes(output / "prediction_audit.json.gz") == data
    for name in ("config.json", "selection.json", "summary.json", "manifest.json", "RESULTS.md"):
        assert (output / name).is_file()


def test_plain_v1_export_remains_verifiable_without_raw_run_or_checkout(run):
    root, code, output = run
    expected = export_run(root, output, source_dir=code)
    for name in COMPRESSED_JSON:
        packed = output / (name + ".gz")
        (output / name).write_bytes(gzip.decompress(packed.read_bytes()))
        packed.unlink()
    refresh_export_manifest(output, version=1)
    shutil.rmtree(root)
    shutil.rmtree(code)
    assert verify_export(output) == expected


@pytest.mark.parametrize("name", ["results.json", "raw_artifacts.json"])
def test_duplicate_plain_and_gzip_forms_fail_even_in_valid_inventory(run, name):
    root, code, output = run
    export_run(root, output, source_dir=code)
    (output / name).write_bytes(read_json_bytes(output / name))
    refresh_export_manifest(output)
    for path in (output / name, output / (name + ".gz")):
        with pytest.raises(ValueError, match="Ambiguous JSON"):
            read_json(path)
    with pytest.raises(ValueError, match="Ambiguous JSON"):
        verify_export(output)


def test_truncated_gzip_fails_after_container_checksums_are_refreshed(run):
    root, code, output = run
    export_run(root, output, source_dir=code)
    path = output / "results.json.gz"
    path.write_bytes(path.read_bytes()[:30])
    manifest = read_json(output / "export_manifest.json")
    manifest["files"][path.name].update(sha256=sha256(path), bytes=path.stat().st_size)
    manifest.pop("manifest_sha256")
    manifest["manifest_sha256"] = json_digest(manifest)
    write_json(output / "export_manifest.json", manifest)
    with pytest.raises(ValueError, match="Invalid gzip evidence"):
        verify_export(output)


def test_uncompressed_gzip_checksum_is_checked(run):
    root, code, output = run
    export_run(root, output, source_dir=code)
    manifest = read_json(output / "export_manifest.json")
    manifest["files"]["results.json.gz"]["uncompressed_sha256"] = "0" * 64
    manifest.pop("manifest_sha256")
    manifest["manifest_sha256"] = json_digest(manifest)
    write_json(output / "export_manifest.json", manifest)
    with pytest.raises(ValueError, match="Uncompressed publication checksum"):
        verify_export(output)


@pytest.mark.parametrize("change", ["text_and_hash", "missing", "extra", "source_map_digest"])
def test_archived_source_must_match_run_manifest_after_outer_rehash(run, change):
    root, code, output = run
    export_run(root, output, source_dir=code)
    snapshots = read_json(output / "source_snapshot.json")
    if change == "text_and_hash":
        snapshots["model.py"] = {"text": "# Different source\n",
                                 "sha256": hashlib.sha256(b"# Different source\n").hexdigest()}
    elif change == "missing":
        snapshots.pop("model.py")
    elif change == "extra":
        snapshots["extra.py"] = snapshots["model.py"].copy()
    else:
        manifest = read_json(output / "manifest.json")
        manifest["source"]["source_sha256"] = "0" * 64
        write_json(output / "manifest.json", manifest)
    write_json(output / "source_snapshot.json.gz", snapshots)
    refresh_export_manifest(output)
    with pytest.raises(ValueError, match="Source (snapshot|manifest)"):
        verify_export(output)


def test_source_snapshot_preserves_unicode_and_crlf_without_live_checkout(run):
    root, code, output = run
    source = b'# caf\xc3\xa9\r\nvalue = "example"\r\n'
    (code / "model.py").write_bytes(source)
    manifest = read_json(root / "manifest.json")
    manifest["source"]["file_sha256"]["model.py"] = sha256(code / "model.py")
    manifest["source"]["source_sha256"] = json_digest(manifest["source"]["file_sha256"])
    write_json(root / "manifest.json", manifest)
    expected = export_run(root, output, source_dir=code)
    assert read_json(output / "source_snapshot.json")["model.py"]["text"].encode() == source
    (code / "model.py").write_text("# A later checkout may differ.\n")
    shutil.rmtree(root)
    shutil.rmtree(code)
    assert verify_export(output) == expected


@pytest.mark.parametrize("version,format_name", [(3, "cs224w-compact-evidence-v3"),
                                                 (1, "cs224w-compact-evidence-v2")])
def test_unknown_or_inconsistent_export_version_fails(run, version, format_name):
    root, code, output = run
    export_run(root, output, source_dir=code)
    manifest = read_json(output / "export_manifest.json")
    manifest.update(schema_version=version, format=format_name)
    manifest.pop("manifest_sha256")
    manifest["manifest_sha256"] = json_digest(manifest)
    write_json(output / "export_manifest.json", manifest)
    with pytest.raises(ValueError, match="Unsupported export"):
        verify_export(output)


@pytest.mark.parametrize("claim", ["summary", "report", "selection", "candidate_mean"])
def test_semantic_audit_rejects_changed_claims_after_all_hash_links_are_refreshed(run, claim):
    root, code, output = run
    export_run(root, output, source_dir=code)
    summary = read_json(output / "summary.json")
    if claim == "summary":
        summary["groups"]["wikics/gcn"]["variants"]["full"]["accuracy_percent"]["mean"] += .01
    elif claim == "report":
        report = output / "RESULTS.md"
        report.write_text(report.read_text().replace("50.00", "51.00", 1))
    else:
        selection = read_json(output / "selection.json")
        chosen = selection["selections"]["wikics/gcn/full"]
        if claim == "selection":
            chosen["selected_index"] = 1
            chosen["learning_rate"] = selection["selections"]["wikics/gcn/full"]["candidates"][1]["learning_rate"]
        else:
            chosen["candidates"][0]["mean_validation_loss"] += .01
        write_json(output / "selection.json", selection)
        results = read_json(output / "results.json")
        results["selection_sha256"] = sha256(output / "selection.json")
        write_json(output / "results.json.gz", results)
        summary["results_sha256"] = hashlib.sha256(read_json_bytes(output / "results.json")).hexdigest()
    write_json(output / "summary.json", summary)
    refresh_export_manifest(output)
    with pytest.raises(ValueError, match="Published analysis mismatch|Published selection mean"):
        verify_export(output)


@pytest.mark.parametrize("link", ["run_manifest", "configuration", "selection", "results"])
def test_original_byte_identity_links_are_checked_after_container_rehash(run, link):
    root, code, output = run
    export_run(root, output, source_dir=code)
    if link == "configuration":
        manifest = read_json(output / "manifest.json")
        manifest["config_sha256"] = "0" * 64
        write_json(output / "manifest.json", manifest)
    elif link == "selection":
        results = read_json(output / "results.json")
        results["selection_sha256"] = "0" * 64
        write_json(output / "results.json.gz", results)
        summary = read_json(output / "summary.json")
        summary["results_sha256"] = hashlib.sha256(read_json_bytes(output / "results.json")).hexdigest()
        write_json(output / "summary.json", summary)
    elif link == "results":
        summary = read_json(output / "summary.json")
        summary["results_sha256"] = "0" * 64
        write_json(output / "summary.json", summary)
    refresh_export_manifest(output)
    if link == "run_manifest":
        manifest = read_json(output / "export_manifest.json")
        manifest["run_manifest_sha256"] = "0" * 64
        manifest.pop("manifest_sha256")
        manifest["manifest_sha256"] = json_digest(manifest)
        write_json(output / "export_manifest.json", manifest)
    with pytest.raises(ValueError, match="checksum mismatch|Configuration identity mismatch"):
        verify_export(output)
