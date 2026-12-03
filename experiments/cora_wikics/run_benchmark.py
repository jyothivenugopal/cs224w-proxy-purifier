"""Train, freeze validation choices, then evaluate a fresh paired benchmark.

Example: python -m experiments.cora_wikics.run_benchmark --config experiments/protocol.json --output runs/fresh
--data-dir data --phase train. Run --phase select, then --phase evaluate separately.
The test split is scored only by the evaluate phase.
"""
import argparse
import copy
import gzip
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric
from torch import nn

from experiments.cora_wikics.benchmark_models import checkpoint_payload, load_checkpoint, make_backbone, parameter_counts
from gnn import freeze
from train_cora import benchmark, classification_metrics, setup, train
from train_distillation import (DistilledClassifier, assert_frozen, compare_reload_logits,
                               fit_alignment, fit_head, make_representation, state_copy)

VARIANTS = ("joint", "probe", "proxy", "purifier", "full")
SOURCE_FILES = ("experiments/cora_wikics/run_benchmark.py",
                "experiments/cora_wikics/benchmark_models.py",
                "experiments/cora_wikics/benchmark_data.py", "gnn.py",
                "train_cora.py", "train_distillation.py", "embed_cora.py",
                "proxy_purifier/__init__.py", "knowledge_compression_loss/__init__.py",
                "proxy_purifier/proxy_purifier.py",
                "knowledge_compression_loss/knowledge_compression_loss.py")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_hash(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def write_json(path, value):
    """Create an artifact once; a failed write never replaces prior evidence."""
    path = Path(path)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_history(path, history):
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(history, handle, separators=(",", ":"), allow_nan=False)


def validate_config(config):
    """Reject ambiguous grids before they can duplicate or silently skip jobs."""
    if config.get("selection") != "group_mean_validation_loss":
        raise ValueError("selection must be group_mean_validation_loss")
    if config.get("device", "cpu") != "cpu":
        raise ValueError("This benchmark protocol currently requires CPU")
    datasets = config.get("datasets", {})
    if not datasets or set(datasets) - {"cora", "wikics"}:
        raise ValueError("Specify cora and/or wikics datasets")
    architectures = config.get("architectures", [])
    if not architectures or len(set(architectures)) != len(architectures) or set(architectures) - {"gcn", "sage"}:
        raise ValueError("Specify unique supported architectures")
    for dataset, grid in datasets.items():
        for key in ("splits", "seeds"):
            values = grid.get(key, [])
            if not values or len(set(values)) != len(values) or any(type(v) is not int or v < 0 for v in values):
                raise ValueError(f"{dataset}.{key} must contain unique nonnegative integers")
        if dataset == "cora" and grid["splits"] != [0]:
            raise ValueError("Cora uses its single fixed public split 0")
        if dataset == "wikics" and max(grid["splits"]) >= 20:
            raise ValueError("WikiCS split index must be below 20")
    lrs = config["head"]["lrs"]
    if not lrs or len(set(lrs)) != len(lrs) or any(not math.isfinite(v) or v <= 0 for v in lrs):
        raise ValueError("Head learning rates must be unique finite positive values")
    for value in (config["cpu_threads"], config["backbone"]["max_epochs"],
                  config["backbone"]["patience"], config["alignment"]["epochs"],
                  config["head"]["epochs"], config["head"]["patience"]):
        if type(value) is not int or value <= 0:
            raise ValueError("Epoch, patience and thread settings must be positive integers")
    return config


def expected_jobs(config):
    return [{"dataset": name, "architecture": architecture, "split": split, "seed": seed}
            for name, grid in config["datasets"].items()
            for architecture in config["architectures"]
            for split in grid["splits"] for seed in grid["seeds"]]


def job_key(job):
    return f"{job['dataset']}-{job['architecture']}-split{job['split']:02d}-seed{job['seed']}"


def source_manifest():
    root = Path(__file__).resolve().parents[2]
    files = {name: sha256_file(root / name) for name in SOURCE_FILES}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"git_commit": commit, "file_sha256": files, "source_sha256": digest_json(files)}


def runtime_manifest(config):
    return {"python": platform.python_version(), "platform": platform.system(),
            "machine": platform.machine(), "torch": str(torch.__version__),
            "torch_geometric": str(torch_geometric.__version__),
            "numpy": str(np.__version__), "device": config.get("device", "cpu"),
            "cpu_threads": config["cpu_threads"]}


def initialize_run(output, config, *, resume=False):
    output = Path(output)
    source = source_manifest()
    runtime = runtime_manifest(config)
    config_hash = digest_json(config)
    if output.exists():
        if not resume:
            raise FileExistsError(f"Refusing to overwrite {output}; use --resume for the identical protocol")
        manifest = read_json(output / "manifest.json")
        if manifest["config_sha256"] != config_hash or manifest["source"]["source_sha256"] != source["source_sha256"]:
            raise ValueError("Resume config/source mismatch")
        if manifest["runtime"] != runtime:
            changed = sorted(key for key in set(manifest["runtime"]) | set(runtime)
                             if manifest["runtime"].get(key) != runtime.get(key))
            raise ValueError(f"Resume runtime mismatch: {', '.join(changed)}")
        return manifest
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "created_at": utc_now(), "config": config,
                "config_sha256": config_hash, "source": source,
                "runtime": runtime,
                "command": "python -m experiments.cora_wikics.run_benchmark --config <protocol.json> --output <run-dir> "
                           "--data-dir <data-dir> --phase train",
                "planned_jobs": expected_jobs(config),
                "test_policy": "No test metrics in train/select; evaluate after frozen selection."}
    write_json(output / "manifest.json", manifest)
    write_json(output / "config.json", config)
    (output / "jobs").mkdir()
    (output / "datasets").mkdir()
    return manifest


def caps(best_epoch, epochs_run, cap):
    return {"best_epoch": best_epoch, "epochs_run": epochs_run,
            "stopped_at_limit": epochs_run == cap, "best_epoch_at_limit": best_epoch == cap}


def train_job(data, teacher, job, config, output, input_identity=None):
    """Fit one fresh backbone and its paired variants without test scoring."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    seed = job["seed"]
    setup({"seed": seed, "cpu_threads": config["cpu_threads"]}, "cpu")
    backbone_config = {key: config["backbone"][key]
                       for key in ("hidden_dim", "embedding_dim", "dropout")}
    num_classes = getattr(data, "num_classes", None)
    if num_classes is None:
        num_classes = int(data.y[data.train_mask].max()) + 1
    backbone_config.update(in_dim=data.x.shape[1], num_classes=int(num_classes))
    backbone = make_backbone(job["architecture"], backbone_config)
    initial_backbone_hash = state_hash(backbone.state_dict())
    training_data = data.clone()
    training_data.val_mask = data.stopping_mask
    backbone_run = train(backbone, training_data, config["backbone"])
    backbone.zero_grad(set_to_none=True)
    frozen_backbone = state_copy(backbone)
    backbone_hash = state_hash(frozen_backbone)
    write_history(output / "backbone_history.json.gz", backbone_run.pop("history"))
    torch.save({"config": backbone_config, "state": frozen_backbone}, output / "backbone.pt")
    with torch.no_grad():
        z = backbone.encode(data.x, data.edge_index).detach()
        backbone_validation_loss = F.cross_entropy(backbone.classifier(z[data.val_mask]),
                                                  data.y[data.val_mask]).item()
    if not torch.isfinite(z).all() or teacher.shape[0] != z.shape[0] or not torch.isfinite(teacher).all():
        raise ValueError("Invalid graph/teacher embeddings")
    representation_config = {"graph_dim": z.shape[1], "text_dim": teacher.shape[1],
                             "hidden_dim": config["alignment"]["hidden_dim"],
                             "dropout": config["alignment"]["dropout"]}
    record = {"schema_version": 1, **job, "config_sha256": digest_json(config),
              "input_identity": input_identity, "created_at": utc_now(),
              "backbone_config": backbone_config, "representation_config": representation_config,
              "backbone_state_sha256": backbone_hash,
              "initial_backbone_state_sha256": initial_backbone_hash,
              "joint": {**backbone_run, "validation_loss": backbone_validation_loss,
                        **caps(backbone_run["best_epoch"], backbone_run["epochs_run"],
                                                config["backbone"]["max_epochs"])},
              "variants": {}}
    for variant in VARIANTS[1:]:
        setup({"seed": seed + 1000, "cpu_threads": config["cpu_threads"]}, "cpu")
        rep = make_representation("gcn" if variant == "probe" else variant, representation_config)
        initial_rep_hash = state_hash(rep.state_dict())
        if variant != "probe":
            alignment = config["alignment"]
            history = fit_alignment(rep, z, teacher, data.train_mask, epochs=alignment["epochs"],
                                    learning_rate=alignment["learning_rate"],
                                    weight_decay=alignment["weight_decay"],
                                    lambda_kl=alignment["lambda_kl"] if variant == "full" else 0.0)
            write_history(output / f"{variant}_alignment.json.gz", history)
        else:
            freeze(rep)
        rep.zero_grad(set_to_none=True)
        fixed_rep = state_copy(rep)
        assert_frozen(backbone, frozen_backbone)
        torch.save(fixed_rep, output / f"{variant}_representation.pt")
        with torch.no_grad():
            features = rep(z).detach()
        candidates = []
        for index, learning_rate in enumerate(config["head"]["lrs"]):
            setup({"seed": seed + 2000, "cpu_threads": config["cpu_threads"]}, "cpu")
            head = nn.Linear(features.shape[1], backbone_config["num_classes"])
            initial_head_hash = state_hash(head.state_dict())
            started = time.perf_counter()
            history, best_epoch, best_loss = fit_head(
                head, features, data.y, data.train_mask, data.stopping_mask,
                epochs=config["head"]["epochs"], patience=config["head"]["patience"],
                learning_rate=learning_rate, weight_decay=config["head"]["weight_decay"])
            with torch.no_grad():
                validation_loss = F.cross_entropy(head(features[data.val_mask]), data.y[data.val_mask]).item()
            if not math.isfinite(validation_loss):
                raise ValueError("Non-finite hyperparameter validation loss")
            filename = f"{variant}_head_{index}.pt"
            history_filename = f"{variant}_head_{index}_history.json.gz"
            torch.save(state_copy(head), output / filename)
            write_history(output / history_filename, history)
            candidates.append({"index": index, "learning_rate": learning_rate,
                               "validation_loss": validation_loss, "stopping_loss": best_loss,
                               "training_seconds": time.perf_counter() - started,
                               **caps(best_epoch, len(history), config["head"]["epochs"]),
                               "head_file": filename, "history_file": history_filename,
                               "head_sha256": sha256_file(output / filename),
                               "initial_head_state_sha256": initial_head_hash})
            assert_frozen(rep, fixed_rep)
            assert_frozen(backbone, frozen_backbone)
        record["variants"][variant] = {"representation_state_sha256": state_hash(fixed_rep),
                                        "initial_representation_state_sha256": initial_rep_hash,
                                        "head_config": {"in_features": features.shape[1],
                                                        "out_features": backbone_config["num_classes"]},
                                        "candidates": candidates}
    record["artifact_sha256"] = {path.name: sha256_file(path) for path in sorted(output.iterdir()) if path.is_file()}
    record["completed_at"] = utc_now()
    write_json(output / "training.json", record)
    return record


def verify_job(path, expected, config_hash):
    record = read_json(path / "training.json")
    if any(record[key] != expected[key] for key in expected) or record["config_sha256"] != config_hash:
        raise ValueError(f"Job identity/config mismatch: {path.name}")
    if set(record["variants"]) != set(VARIANTS[1:]):
        raise ValueError(f"Incomplete variants: {path.name}")
    for filename, expected_hash in record["artifact_sha256"].items():
        if sha256_file(path / filename) != expected_hash:
            raise ValueError(f"Job artifact checksum mismatch: {path.name}/{filename}")
    return record


def collect_jobs(output, manifest):
    output = Path(output)
    expected = {job_key(job): job for job in manifest["planned_jobs"]}
    present = {path.name for path in (output / "jobs").iterdir() if path.is_dir() and not path.name.startswith(".")}
    if present != set(expected):
        raise ValueError(f"Incomplete or unexpected job matrix: missing={sorted(set(expected)-present)}, extra={sorted(present-set(expected))}")
    return [verify_job(output / "jobs" / key, job, manifest["config_sha256"]) for key, job in expected.items()]


def select_configuration(output, manifest):
    """Freeze a common LR per dataset/architecture/variant using validation only."""
    output = Path(output)
    records = collect_jobs(output, manifest)
    groups = defaultdict(list)
    for record in records:
        for variant in VARIANTS[1:]:
            groups[(record["dataset"], record["architecture"], variant)].append(record["variants"][variant]["candidates"])
    selections = {}
    for group, candidates_per_job in sorted(groups.items()):
        candidates = []
        for index, lr in enumerate(manifest["config"]["head"]["lrs"]):
            values = []
            for job_candidates in candidates_per_job:
                if len(job_candidates) != len(manifest["config"]["head"]["lrs"]) or job_candidates[index]["learning_rate"] != lr:
                    raise ValueError("Incomplete or misordered head candidate grid")
                values.append(job_candidates[index]["validation_loss"])
            candidates.append({"index": index, "learning_rate": lr,
                               "mean_validation_loss": float(np.mean(values)), "n_jobs": len(values)})
        selected = min(candidates, key=lambda candidate: (candidate["mean_validation_loss"], candidate["learning_rate"]))
        selections["/".join(group)] = {"selected_index": selected["index"],
                                       "learning_rate": selected["learning_rate"], "candidates": candidates}
    selection = {"schema_version": 1, "created_at": utc_now(), "config_sha256": manifest["config_sha256"],
                 "method": "Equal-weight mean validation cross-entropy over the full split-by-seed grid, per dataset/architecture/variant.",
                 "selections": selections,
                 "training_record_sha256": {job_key(record): sha256_file(output / "jobs" / job_key(record) / "training.json")
                                             for record in records}}
    write_json(output / "selection.json", selection)
    return selection


def assemble_model(path, record, variant, candidate_index=None):
    backbone = make_backbone(record["architecture"], record["backbone_config"])
    saved = torch.load(path / "backbone.pt", weights_only=True, map_location="cpu")
    backbone.load_state_dict(saved["state"])
    if variant == "joint":
        model = backbone
    else:
        rep = make_representation("gcn" if variant == "probe" else variant, record["representation_config"])
        rep.load_state_dict(torch.load(path / f"{variant}_representation.pt", weights_only=True, map_location="cpu"))
        head = nn.Linear(**record["variants"][variant]["head_config"])
        head.load_state_dict(torch.load(path / f"{variant}_head_{candidate_index}.pt", weights_only=True, map_location="cpu"))
        model = DistilledClassifier(backbone, rep, head)
    model.zero_grad(set_to_none=True)
    return freeze(model)


def evaluate_job(data, record, config, selection, training_path, output):
    """Score the sealed selection and verify portable teacher-free reload."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    setup({"seed": record["seed"], "cpu_threads": config["cpu_threads"]}, "cpu")
    for variant in VARIANTS:
        selected = None if variant == "joint" else selection["selections"]["/".join((record["dataset"], record["architecture"], variant))]
        index = None if selected is None else selected["selected_index"]
        model = assemble_model(training_path, record, variant, index)
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
        checkpoint = checkpoint_payload(model, architecture=record["architecture"], variant=variant,
                                        backbone_config=record["backbone_config"],
                                        representation_config=record["representation_config"],
                                        head_config=None if variant == "joint" else record["variants"][variant]["head_config"])
        checkpoint_file = output / f"{variant}_model.pt"
        torch.save(checkpoint, checkpoint_file)
        loaded = load_checkpoint(checkpoint_file)
        with torch.no_grad():
            reloaded = loaded(data.x, data.edge_index)
        masks = {name: data[name] for name in ("train_mask", "val_mask", "test_mask")}
        reload_result = compare_reload_logits(reloaded, logits, masks)
        if any(reload_result["prediction_changes"].values()):
            raise ValueError("Teacher-free reload changed predictions")
        prediction_file = output / f"{variant}_predictions.npz"
        np.savez_compressed(prediction_file, logits=logits.numpy(), predictions=logits.argmax(-1).numpy(),
                            labels=data.y.numpy(), train_mask=data.train_mask.numpy(),
                            val_mask=data.val_mask.numpy(), stopping_mask=data.stopping_mask.numpy(),
                            test_mask=data.test_mask.numpy(), node_index=np.arange(data.num_nodes))
        latency = benchmark(lambda: loaded(data.x, data.edge_index), "cpu", **config["latency"])
        chosen = record["joint"] if variant == "joint" else record["variants"][variant]["candidates"][index]
        rows.append({key: record[key] for key in ("dataset", "architecture", "split", "seed")}
                    | {"variant": variant, "test": classification_metrics(logits, data.y, data.test_mask),
                       "validation": classification_metrics(logits, data.y, data.val_mask),
                       "head_lr": None if selected is None else selected["learning_rate"],
                       "validation_loss": chosen["validation_loss"],
                       "best_epoch": chosen["best_epoch"], "epochs_run": chosen["epochs_run"],
                       "stopped_at_limit": chosen["stopped_at_limit"], "best_epoch_at_limit": chosen["best_epoch_at_limit"],
                       "backbone_state_sha256": record["backbone_state_sha256"],
                       "latency": latency, "latency_scope": "Warm full-graph CPU inference; includes graph encoder, representation and classifier; excludes input loading and teacher.",
                       **parameter_counts(loaded),
                       "reload": reload_result, "checkpoint_file": checkpoint_file.name,
                       "checkpoint_path": f"evaluation/{job_key(record)}/{checkpoint_file.name}",
                       "checkpoint_sha256": sha256_file(checkpoint_file),
                       "predictions_file": prediction_file.name,
                       "predictions_path": f"evaluation/{job_key(record)}/{prediction_file.name}",
                       "predictions_content": "All-node logits, predictions, labels, node_index and train/val/stopping/test masks.",
                       "predictions_sha256": sha256_file(prediction_file)})
    write_json(output / "evaluation.json", {"records": rows, "completed_at": utc_now(),
                                             "selection_sha256": digest_json(selection)})
    return rows


def prepare_inputs(output, config, data_dir, text_root, *, resume):
    from experiments.cora_wikics.benchmark_data import load_dataset, load_prepared_teacher, prepare_teacher
    inputs = {}
    for name in config["datasets"]:
        dataset = load_dataset(name, data_dir, text_root=text_root)
        directory = output / "datasets" / name
        if directory.exists():
            if not resume:
                raise FileExistsError(f"Teacher output exists: {directory}")
            teacher, teacher_manifest = load_prepared_teacher(dataset, directory)
        else:
            teacher, teacher_manifest = prepare_teacher(dataset, directory, device="cpu")
        identity = {"dataset": dataset.metadata, "teacher": teacher_manifest}
        inputs[name] = (dataset, teacher, identity)
    return inputs


def train_matrix(output, manifest, inputs, *, resume=False, job_start=0, job_count=None):
    planned = manifest["planned_jobs"][job_start:None if job_count is None else job_start + job_count]
    for number, job in enumerate(planned, 1):
        key = job_key(job)
        destination = output / "jobs" / key
        dataset, teacher, identity = inputs[job["dataset"]]
        if destination.exists():
            if not resume:
                raise FileExistsError(destination)
            record = verify_job(destination, job, manifest["config_sha256"])
            if record["input_identity"] != identity:
                raise ValueError(f"Resume data/teacher identity mismatch: {key}")
            print(f"Verified completed job {key}", flush=True)
            continue
        # OS-level exclusive directory creation prevents two writers on one job.
        lock = output / "jobs" / f".{key}.lock"
        lock.mkdir(exist_ok=False)
        staging = Path(tempfile.mkdtemp(prefix=f".{key}.partial-", dir=output / "jobs"))
        staging.rmdir()  # train_job creates its own fresh destination.
        try:
            print(f"Training job {number}/{len(planned)}: {key}", flush=True)
            train_job(dataset.split(job["split"]), teacher, job, manifest["config"], staging, identity)
            staging.rename(destination)
        finally:
            lock.rmdir()


def evaluate_matrix(output, manifest, inputs, *, resume=False):
    records = collect_jobs(output, manifest)
    selection = read_json(output / "selection.json")
    if selection["config_sha256"] != manifest["config_sha256"]:
        raise ValueError("Frozen selection config mismatch")
    selection_hash = sha256_file(output / "selection.json")
    if (output / "results.json").exists():
        raise FileExistsError("Final results already exist; refusing to rescore")
    evaluation_root = output / "evaluation"
    evaluation_root.mkdir(exist_ok=resume)
    rows = []
    for record in records:
        key = job_key(record)
        training_path = output / "jobs" / key
        if record["input_identity"] != inputs[record["dataset"]][2]:
            raise ValueError(f"Evaluation data/teacher identity mismatch: {key}")
        if selection["training_record_sha256"].get(key) != sha256_file(training_path / "training.json"):
            raise ValueError("Training evidence changed after selection")
        destination = evaluation_root / key
        if destination.exists():
            if not resume:
                raise FileExistsError(destination)
            existing = read_json(destination / "evaluation.json")
            if existing["selection_sha256"] != digest_json(selection):
                raise ValueError("Frozen selection changed after partial evaluation")
            for row in existing["records"]:
                for kind in ("checkpoint", "predictions"):
                    if sha256_file(destination / row[f"{kind}_file"]) != row[f"{kind}_sha256"]:
                        raise ValueError("Evaluation artifact checksum mismatch")
            job_rows = existing["records"]
        else:
            dataset = inputs[record["dataset"]][0]
            staging = Path(tempfile.mkdtemp(prefix=f".{key}.partial-", dir=evaluation_root))
            staging.rmdir()
            job_rows = evaluate_job(dataset.split(record["split"]), record, manifest["config"], selection,
                                    training_path, staging)
            staging.rename(destination)
        rows.extend(job_rows)
        print(f"Evaluated {key}", flush=True)
    expected = {(job_key(job), variant) for job in manifest["planned_jobs"] for variant in VARIANTS}
    actual = [(job_key(row), row["variant"]) for row in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Incomplete or duplicate evaluation matrix")
    result = {"schema_version": 1, "completed_at": utc_now(), "config_sha256": manifest["config_sha256"],
              "selection_sha256": selection_hash, "n_jobs": len(records), "n_model_results": len(rows),
              "records": rows}
    write_json(output / "results.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--text-root", type=Path)
    parser.add_argument("--phase", choices=("train", "select", "evaluate", "all"), default="train")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--job-start", type=int, default=0)
    parser.add_argument("--job-count", type=int)
    args = parser.parse_args()
    config = validate_config(read_json(args.config))
    if args.job_start < 0 or (args.job_count is not None and args.job_count <= 0):
        parser.error("Invalid job slice")
    if args.phase in ("select", "evaluate"):
        manifest = initialize_run(args.output, config, resume=True)
    else:
        manifest = initialize_run(args.output, config, resume=args.resume)
    inputs = None
    if args.phase in ("train", "all"):
        setup({"seed": 0, "cpu_threads": config["cpu_threads"]}, "cpu")
        inputs = prepare_inputs(args.output, config, args.data_dir, args.text_root, resume=args.resume)
        train_matrix(args.output, manifest, inputs, resume=args.resume,
                     job_start=args.job_start, job_count=args.job_count)
    if args.phase in ("select", "all"):
        select_configuration(args.output, manifest)
    if args.phase in ("evaluate", "all"):
        if inputs is None:
            inputs = prepare_inputs(args.output, config, args.data_dir, args.text_root, resume=True)
        evaluate_matrix(args.output, manifest, inputs, resume=args.resume)


if __name__ == "__main__":
    main()
