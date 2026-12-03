"""Publish compact benchmark evidence and audit saved claims without loading models.

python -m experiments.cora_wikics.export_benchmark RUN_DIR experiments/results/RUN_ID
python -m experiments.cora_wikics.export_benchmark --verify experiments/results/RUN_ID
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import tempfile
import zlib

import numpy as np

VARIANTS = ("joint", "probe", "proxy", "purifier", "full")
MASKS = ("train_mask", "stopping_mask", "val_mask", "test_mask")
SHARED = ("labels", "node_index", *MASKS)
COPIED = ("config.json", "manifest.json", "selection.json", "results.json",
          "summary.json", "RESULTS.md", "results.png", "prediction_audit.json")
COMPRESSED_JSON = ("results.json", "raw_artifacts.json",
                   "prediction_audit.json", "compact_audit.json", "compact_index.json")
# Allow bounded float32 F1 division/reduction error for at most ten classes.
# Accuracy has one rounded division; node counts must match exactly.
METRIC_TOLERANCES = {"accuracy": 1e-7, "macro_f1": 1e-6, "n_nodes": 0}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_digest(value, *, ensure_ascii=True):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=ensure_ascii, allow_nan=False).encode()).hexdigest()


def gunzip(data, name):
    try:
        return gzip.decompress(data)
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"Invalid gzip evidence: {name}") from exc


def read_json_bytes(path):
    """Read a logical JSON name in either format without choosing between duplicates."""
    path = Path(path)
    plain = path.with_suffix("") if path.suffix == ".gz" else path
    packed = plain.with_name(plain.name + ".gz")
    if plain.exists() and packed.exists():
        raise ValueError(f"Ambiguous JSON evidence: {plain.name} and {packed.name}")
    if packed.exists():
        return gunzip(packed.read_bytes(), packed.name)
    return plain.read_bytes()


def read_json(path):
    return json.loads(read_json_bytes(path))


def write_json(path, value):
    data = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
    Path(path).write_bytes(gzip.compress(data, mtime=0) if Path(path).suffix == ".gz" else data)


def portable(value):
    """Reject machine paths rather than alter the original hashed evidence."""
    if isinstance(value, dict):
        for key, item in value.items():
            portable(key)
            portable(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            portable(item)
    elif isinstance(value, str):
        if (value.startswith(("/", "~/")) or
                re.search(r'(?:^|[\s"\'(])(?:/(?:Users|home|private|tmp|var|Volumes|mnt)/|[A-Za-z]:\\)', value)):
            raise ValueError("Publication evidence contains a machine path")


def within(root, relative):
    root = Path(root).resolve()
    if Path(relative).is_absolute():
        raise ValueError("Evidence path must be relative")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError("Evidence path escapes its root")
    return path


def job_key(row):
    return f"{row['dataset']}-{row['architecture']}-split{row['split']:02d}-seed{row['seed']}"


def record_key(row):
    return f"{job_key(row)}-{row['variant']}"


def matrix_keys(config):
    return {f"{name}-{arch}-split{split:02d}-seed{seed}-{variant}"
            for name, grid in config["datasets"].items()
            for arch in config["architectures"] for split in grid["splits"]
            for seed in grid["seeds"] for variant in VARIANTS}


def validate_shared(arrays, num_classes, dataset):
    labels, rows = arrays["labels"], arrays["node_index"]
    if (labels.ndim != 1 or labels.dtype.kind not in "iu" or rows.dtype.kind not in "iu" or
            not np.array_equal(rows, np.arange(len(labels))) or
            np.any(labels < 0) or np.any(labels >= num_classes)):
        raise ValueError("Invalid labels or node order")
    masks = [arrays[name] for name in MASKS]
    if any(mask.dtype != bool or mask.shape != labels.shape or not mask.any() for mask in masks):
        raise ValueError("Invalid split masks")
    if dataset == "cora":
        if not np.array_equal(arrays["stopping_mask"], arrays["val_mask"]):
            raise ValueError("Cora stopping and validation masks must match")
        masks = [arrays[name] for name in ("train_mask", "val_mask", "test_mask")]
    if np.any(np.sum(np.stack(masks), axis=0) > 1):
        raise ValueError("Split masks overlap")


def score(predictions, labels, mask, classes):
    """Independent confusion matrix with zero F1 for absent classes."""
    if (predictions.shape != labels.shape or predictions.dtype.kind not in "iu" or
            np.any(predictions < 0) or np.any(predictions >= classes)):
        raise ValueError("Invalid compact predictions")
    truth, pred = labels[mask].astype(np.int64), predictions[mask].astype(np.int64)
    confusion = np.bincount(truth * classes + pred, minlength=classes ** 2).reshape(classes, classes)
    denom = confusion.sum(0) + confusion.sum(1)
    f1 = np.divide(2 * confusion.diagonal(), denom, out=np.zeros(classes), where=denom != 0)
    return {"accuracy": float(np.mean(truth == pred)), "macro_f1": float(f1.mean()),
            "n_nodes": int(mask.sum())}


def check_metrics(actual, expected):
    if any(not np.isfinite(expected[name]) or abs(value - expected[name]) > METRIC_TOLERANCES[name]
           for name, value in actual.items()):
        raise ValueError("Published metric differs from per-node predictions")


def audit_compact(root):
    root = Path(root)
    config, results = read_json(root / "config.json"), read_json(root / "results.json")
    index = read_json(root / "compact_index.json")
    records = {record_key(row): row for row in results["records"]}
    if len(records) != len(results["records"]) or set(records) != matrix_keys(config):
        raise ValueError("Incomplete or duplicate result matrix")
    if set(index["records"]) != set(records):
        raise ValueError("Compact archive record matrix differs")
    checked = []
    with np.load(root / "predictions.npz", allow_pickle=False) as archive:
        expected_arrays = set()
        shared_cache = {}
        for key, row in records.items():
            item = index["records"][key]
            split_key = f"{row['dataset']}-split{row['split']:02d}"
            if item["shared_key"] != split_key:
                raise ValueError("Compact split identity mismatch")
            info = index["splits"][split_key]
            if split_key not in shared_cache:
                data = {name: archive[f"{split_key}__{name}"] for name in SHARED}
                validate_shared(data, info["num_classes"], row["dataset"])
                shared_cache[split_key] = data
            data = shared_cache[split_key]
            expected_arrays.update(f"{split_key}__{name}" for name in SHARED)
            pred_key = f"{key}__predictions"
            expected_arrays.add(pred_key)
            metrics = {}
            for partition, mask in (("test", "test_mask"), ("validation", "val_mask")):
                metrics[partition] = score(archive[pred_key], data["labels"], data[mask], info["num_classes"])
                check_metrics(metrics[partition], row[partition])
            checked.append({"record": key, **metrics})
        if set(archive.files) != expected_arrays or set(index["splits"]) != set(shared_cache):
            raise ValueError("Unexpected or missing compact arrays")
    return {"status": "passed", "records_checked": len(checked), "metric_tolerances": METRIC_TOLERANCES,
            "method": "NumPy confusion matrices from compact integer predictions and shared labels/masks; no training code, Torch, or logits.",
            "records": checked}


def verify_export(root):
    """Check archived bytes, source, selected models, summaries, reports, and scores."""
    root = Path(root)
    manifest = read_json(root / "export_manifest.json")
    signature = manifest.pop("manifest_sha256")
    if json_digest(manifest) != signature:
        raise ValueError("Export manifest checksum mismatch")
    if (manifest.get("schema_version"), manifest.get("format")) not in (
            (1, "cs224w-compact-evidence-v1"), (2, "cs224w-compact-evidence-v2")):
        raise ValueError("Unsupported export format or schema version")
    actual_files = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    if any(name.endswith(".json") and name + ".gz" in actual_files for name in actual_files):
        raise ValueError("Ambiguous JSON evidence: both plain and gzip files exist")
    if actual_files != set(manifest["files"]) | {"export_manifest.json"}:
        raise ValueError("Publication file inventory differs")
    for name, evidence in manifest["files"].items():
        path = within(root, name)
        if path.stat().st_size != evidence["bytes"] or sha256(path) != evidence["sha256"]:
            raise ValueError(f"Publication checksum mismatch: {name}")
        if manifest["schema_version"] == 2 and name.endswith(".json.gz"):
            data = gunzip(path.read_bytes(), name)
            if (len(data) != evidence.get("uncompressed_bytes") or
                    hashlib.sha256(data).hexdigest() != evidence.get("uncompressed_sha256")):
                raise ValueError(f"Uncompressed publication checksum mismatch: {name}")
    run_bytes = read_json_bytes(root / "manifest.json")
    if hashlib.sha256(run_bytes).hexdigest() != manifest["run_manifest_sha256"]:
        raise ValueError("Run manifest checksum mismatch")
    run_manifest = json.loads(run_bytes)
    verify_source_snapshot(root, run_manifest)
    config, selection = read_json(root / "config.json"), read_json(root / "selection.json")
    result_bytes = read_json_bytes(root / "results.json")
    results, summary = json.loads(result_bytes), read_json(root / "summary.json")
    config_hash = json_digest(config)
    if (run_manifest["config"] != config or any(item["config_sha256"] != config_hash
                                               for item in (run_manifest, selection, results))):
        raise ValueError("Configuration identity mismatch")
    if results["selection_sha256"] != hashlib.sha256(read_json_bytes(root / "selection.json")).hexdigest():
        raise ValueError("Frozen selection checksum mismatch")
    if summary["results_sha256"] != hashlib.sha256(result_bytes).hexdigest():
        raise ValueError("Summary results checksum mismatch")
    audit = audit_compact(root)
    if audit != read_json(root / "compact_audit.json"):
        raise ValueError("Stored compact audit differs")
    # Load only this adjacent analysis helper, including under isolated Python -I.
    spec = importlib.util.spec_from_file_location(
        "_benchmark_evidence_audit", Path(__file__).with_name("benchmark_evidence_audit.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checks = module.audit_analysis(config, selection, results, summary,
                                   (root / "RESULTS.md").read_text(encoding="utf-8"),
                                   read_json(root / "training_evidence.json"))
    return {**audit, "analysis_checks": checks}


def verify_source_snapshot(root, run_manifest):
    """Validate archived source identities without consulting a later checkout."""
    source = run_manifest["source"]
    files = source["file_sha256"]
    if not files or json_digest(files) != source["source_sha256"]:
        raise ValueError("Source manifest checksum mismatch")
    snapshots = read_json(Path(root) / "source_snapshot.json")
    if set(snapshots) != set(files):
        raise ValueError("Source snapshot file inventory differs from run manifest")
    for name, expected in files.items():
        snapshot = snapshots[name]
        text = snapshot.get("text")
        if (not isinstance(text, str) or snapshot.get("sha256") != expected or
                hashlib.sha256(text.encode("utf-8")).hexdigest() != expected):
            raise ValueError(f"Source snapshot checksum mismatch: {name}")


def sample_curve(history, best_epoch=None, points=51):
    if not isinstance(history, list) or not history:
        raise ValueError("Empty or malformed training curve")
    indices = set(np.linspace(0, len(history) - 1, min(points, len(history)), dtype=int).tolist())
    indices.update(i for i, row in enumerate(history) if row.get("epoch") == best_epoch)
    return {"total_epochs": len(history), "sampling": "Up to 51 evenly spaced rows plus the best epoch",
            "points": [history[i] for i in sorted(indices)]}


def _build_export(source, destination, source_dir):
    raw = {}

    def evidence(relative, expected=None):
        path = within(source, relative)
        if relative not in raw:
            raw[relative] = {"sha256": sha256(path), "bytes": path.stat().st_size}
        if expected is not None and raw[relative]["sha256"] != expected:
            raise ValueError(f"Raw artifact checksum mismatch: {relative}")
        return path

    for name in COPIED:
        path = evidence(name)
        if name.endswith(".json"):
            portable(read_json(path))
        elif name.endswith(".md"):
            portable(path.read_text(encoding="utf-8"))
        shutil.copyfile(path, destination / name)
    config = read_json(source / "config.json")
    manifest = read_json(source / "manifest.json")
    selection = read_json(source / "selection.json")
    results = read_json(source / "results.json")
    config_hash = json_digest(config)
    if (manifest["config"] != config or any(item["config_sha256"] != config_hash
                                           for item in (manifest, selection, results))):
        raise ValueError("Configuration identity mismatch")
    if results["selection_sha256"] != sha256(source / "selection.json"):
        raise ValueError("Frozen selection checksum mismatch")
    if read_json(source / "summary.json")["results_sha256"] != sha256(source / "results.json"):
        raise ValueError("Summary results checksum mismatch")
    arrays, index = {}, {"schema_version": 1, "records": {}, "splits": {}}
    for row in results["records"]:
        key = record_key(row)
        if key in index["records"]:
            raise ValueError("Duplicate result record")
        path = evidence(row["predictions_path"], row["predictions_sha256"])
        evidence(row["checkpoint_path"], row["checkpoint_sha256"])
        split_key = f"{row['dataset']}-split{row['split']:02d}"
        with np.load(path, allow_pickle=False) as values:
            logits, predictions = values["logits"], values["predictions"]
            if (logits.ndim != 2 or not np.isfinite(logits).all() or
                    predictions.dtype.kind not in "iu" or
                    not np.array_equal(logits.argmax(1), predictions)):
                raise ValueError("Raw logits and predictions disagree")
            classes = logits.shape[1]
            shared = {name: values[name] for name in SHARED}
            validate_shared(shared, classes, row["dataset"])
            if split_key in index["splits"]:
                if classes != index["splits"][split_key]["num_classes"] or any(
                        not np.array_equal(arrays[f"{split_key}__{name}"], shared[name]) for name in SHARED):
                    raise ValueError("Dataset rows or masks differ between models")
            else:
                index["splits"][split_key] = {"num_nodes": len(shared["labels"]), "num_classes": classes}
                for name, value in shared.items():
                    arrays[f"{split_key}__{name}"] = value.astype(
                        np.uint32 if name == "node_index" else np.min_scalar_type(classes - 1)
                        if name == "labels" else bool)
            arrays[f"{key}__predictions"] = predictions.astype(np.min_scalar_type(classes - 1))
        index["records"][key] = {"shared_key": split_key, "raw_predictions_path": row["predictions_path"],
                                  "raw_predictions_sha256": row["predictions_sha256"]}
    np.savez_compressed(destination / "predictions.npz", **arrays)
    write_json(destination / "compact_index.json", index)
    write_json(destination / "compact_audit.json", audit_compact(destination))

    training = {}
    for key, expected in selection["training_record_sha256"].items():
        path = evidence(f"jobs/{key}/training.json", expected)
        record = read_json(path)
        if job_key(record) != key or record["config_sha256"] != config_hash:
            raise ValueError("Training record identity mismatch")
        portable(record)
        curves = {}
        best = {"backbone_history.json.gz": record["joint"]["best_epoch"]}
        for variant in record["variants"].values():
            best.update({candidate["history_file"]: candidate["best_epoch"] for candidate in variant["candidates"]})
        for name, expected_hash in record["artifact_sha256"].items():
            path = evidence(f"jobs/{key}/{name}", expected_hash)
            if name.endswith(".json.gz"):
                with gzip.open(path, "rt", encoding="utf-8") as stream:
                    history = json.load(stream)
                portable(history)
                curves[name] = sample_curve(history, best.get(name))
        training[key] = {"record": record, "curves": curves}
    expected_jobs = {job_key(row) for row in results["records"]}
    if set(training) != expected_jobs:
        raise ValueError("Training evidence does not cover the result matrix")
    (destination / "training_evidence.json.gz").write_bytes(gzip.compress(
        json.dumps(training, separators=(",", ":"), allow_nan=False).encode("utf-8"), mtime=0))

    for name in config["datasets"]:
        dataset_dir = source / "datasets" / name
        teacher = read_json(dataset_dir / "teacher_manifest.json")
        teacher_payload = {key: value for key, value in teacher.items() if key != "manifest_sha256"}
        if teacher.get("manifest_sha256") != json_digest(teacher_payload, ensure_ascii=False):
            raise ValueError(f"Teacher manifest checksum mismatch: {name}")
        if teacher.get("dataset") != name:
            raise ValueError(f"Teacher dataset identity mismatch: {name}")
        for item in training.values():
            record = item["record"]
            if record["dataset"] == name:
                identity = record.get("input_identity") or {}
                if (identity.get("teacher") != teacher or
                        identity.get("dataset") != teacher.get("data_provenance")):
                    raise ValueError(f"Training data/teacher identity mismatch: {job_key(record)}")
        for filename, hash_key in (("teacher.pt", "artifact_sha256"), ("graph.pt", "graph_artifact_sha256")):
            expected_hash = teacher.get(hash_key)
            if not isinstance(expected_hash, str) or len(expected_hash) != 64:
                raise ValueError(f"Missing dataset artifact checksum: {name}/{filename}")
            evidence(f"datasets/{name}/{filename}", expected_hash)
        for path in sorted(dataset_dir.iterdir()):
            if path.is_file():
                relative = path.relative_to(source).as_posix()
                evidence(relative)
                if path.suffix == ".json":
                    portable(read_json(path))
                    target = destination / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
    snapshots = {}
    for name, expected_hash in manifest["source"]["file_sha256"].items():
        path = within(source_dir, name)
        if sha256(path) != expected_hash:
            raise ValueError(f"Source differs from the recorded run: {name}")
        snapshots[name] = {"sha256": expected_hash, "text": path.read_bytes().decode("utf-8")}
    portable(snapshots)
    (destination / "source_snapshot.json.gz").write_bytes(gzip.compress(
        json.dumps(snapshots, separators=(",", ":")).encode("utf-8"), mtime=0))
    write_json(destination / "raw_artifacts.json", {
        "scope": "Paths are relative to the original local run. Every listed hash was checked at export.",
        "availability": "Raw checkpoints, graph tensors, teacher tensors, full logits and full curves remain local. They are not included or downloadable from this PR.",
        "files": raw})
    (destination / "PUBLICATION.md").write_bytes((
        "# Published benchmark evidence\n\n"
        "Read [RESULTS.md](RESULTS.md) for the measured results.\n\n"
        "This folder contains compact integer predictions for every model and node. "
        "Labels, all four split masks, and row indices appear once per dataset and split. "
        "The compact audit recomputes test and validation scores with NumPy.\n\n"
        "Run `python -m experiments.cora_wikics.export_benchmark --verify experiments/results/<run-id>` from the repository root. "
        "This checks every exported file and recomputes each score. "
        "It also checks validation choices, selected-model metadata, summaries, and the report.\n\n"
        "Use `export_benchmark.py`, `benchmark_evidence_audit.py`, and `summarize_benchmark.py` "
        "from the same reviewed commit and recorded environment. "
        "Summary and report checks reuse that commit's renderer. "
        "Archived training-source checks use only stored source and the run manifest; "
        "they do not compare the current training checkout.\n\n"
        "Verbose JSON uses lossless gzip in format v2. Decompression restores the original JSON bytes. "
        "The verifier also accepts format v1.\n\n"
        "The original result and training records retain relative paths and hashes for raw evidence. "
        "Raw checkpoints, full logits, teacher tensors, graph tensors, and complete curves remain local. "
        "They are not included or downloadable from this PR. "
        "The compact archive cannot rerun model inference or audit calibration.\n\n"
        "`training_evidence.json.gz` includes all candidate metadata and sampled curves. "
        "Each curve retains up to 51 evenly spaced rows and the selected best epoch. "
        "`source_snapshot.json.gz` stores the exact source files named in the run manifest. "
        "`raw_artifacts.json.gz` lists verified hashes and sizes of the original artifacts. "
        "`export_manifest.json` hashes every published artifact except itself, and carries its own content hash. "
        "For compressed JSON, it records both container and uncompressed hashes and sizes.\n").encode("utf-8"))
    for name in COMPRESSED_JSON:
        path = destination / name
        path.with_name(name + ".gz").write_bytes(gzip.compress(path.read_bytes(), mtime=0))
        path.unlink()
    exported = {path.relative_to(destination).as_posix(): {"sha256": sha256(path), "bytes": path.stat().st_size}
                for path in sorted(destination.rglob("*")) if path.is_file()}
    for name, item in exported.items():
        if name.endswith(".json.gz"):
            data = gunzip((destination / name).read_bytes(), name)
            item.update(uncompressed_sha256=hashlib.sha256(data).hexdigest(), uncompressed_bytes=len(data))
    export_manifest = {"schema_version": 2, "format": "cs224w-compact-evidence-v2",
                       "run_manifest_sha256": sha256(source / "manifest.json"), "files": exported}
    export_manifest["manifest_sha256"] = json_digest(export_manifest)
    write_json(destination / "export_manifest.json", export_manifest)
    return verify_export(destination)


def export_run(source, destination, *, source_dir=None):
    """Build in a private staging folder and refuse to replace prior evidence."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Publication destination already exists")
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Publication and raw run must use separate directories")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".benchmark-export-", dir=destination.parent))
    try:
        code_root = Path(__file__).resolve().parents[2] if source_dir is None else Path(source_dir).resolve()
        audit = _build_export(source, staging, code_root)
        staging.rename(destination)
        return audit
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?")
    parser.add_argument("output_dir", type=Path, nargs="?")
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--source-dir", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    if args.verify:
        if args.run_dir or args.output_dir:
            parser.error("Use --verify without positional paths")
        audit = verify_export(args.verify)
    else:
        if not args.run_dir or not args.output_dir:
            parser.error("Provide a run directory and a new output directory")
        audit = export_run(args.run_dir, args.output_dir, source_dir=args.source_dir)
    print(f"Verified {audit['records_checked']} compact model records")


if __name__ == "__main__":
    main()
