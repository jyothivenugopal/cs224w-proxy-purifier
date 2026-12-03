"""Evaluate every frozen head rate and diagnose alignment without fitting models."""
import argparse
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments.cora_wikics.followup_common import (FollowupSource, atomic_json, atomic_json_gz, canonical_hash, json_gz,
                             prepare_output, read_json, require, sha256_file)
from gnn import freeze
from knowledge_compression_loss import KnowledgeCompressionLoss
from experiments.cora_wikics.run_benchmark import job_key, state_hash
from train_cora import setup


def prediction_metrics(predictions, labels, mask, num_classes):
    """Compute metrics from integer predictions, with zero F1 for absent classes."""
    predictions, labels, mask = np.asarray(predictions), np.asarray(labels), np.asarray(mask)
    require(predictions.shape == labels.shape == mask.shape and labels.ndim == 1,
            "Prediction/label/mask shape mismatch")
    require(mask.dtype == np.bool_ and bool(mask.any()), "Invalid score mask")
    require(np.issubdtype(predictions.dtype, np.integer) and np.issubdtype(labels.dtype, np.integer),
            "Predictions and labels must be integers")
    require(num_classes > 0 and ((predictions >= 0) & (predictions < num_classes)).all()
            and ((labels >= 0) & (labels < num_classes)).all(), "Invalid class index")
    truth, pred = labels[mask], predictions[mask]
    counts = np.bincount(truth * num_classes + pred, minlength=num_classes ** 2).reshape(num_classes, num_classes)
    true_positive = counts.diagonal().astype(np.float64)
    denominator = counts.sum(0) + counts.sum(1)
    f1 = np.divide(2 * true_positive, denominator, out=np.zeros(num_classes), where=denominator > 0)
    return {"accuracy": float(np.mean(pred == truth)), "macro_f1": float(f1.mean()), "n_nodes": int(mask.sum())}


def pools(data):
    return {**{name: data[f"{name}_mask"] for name in ("train", "stopping", "val", "test")},
            "nontrain": ~data.train_mask}


def train_mean_baseline(teacher, train_mask):
    require(train_mask.dtype == torch.bool and bool(train_mask.any()), "Invalid training mean mask")
    return teacher[train_mask].mean(dim=0, keepdim=True).expand_as(teacher)


def alignment_statistics(features, teacher, mask):
    """Post-training, evaluation-mode statistics; no labels enter this function."""
    require(features.shape == teacher.shape and features.ndim == 2,
            "Alignment shape mismatch")
    require(mask.shape == (features.shape[0],) and mask.dtype == torch.bool and bool(mask.any()),
            "Invalid alignment pool")
    require(bool(torch.isfinite(features).all()) and bool(torch.isfinite(teacher).all()),
            "Non-finite alignment inputs")
    predicted, target = features[mask], teacher[mask]
    objective = KnowledgeCompressionLoss(lambda_kl=0.001)
    norm = predicted.norm(dim=1)
    return {"n_nodes": int(mask.sum()),
            "mse_sum_features": float(objective.instance_loss(predicted, target)),
            "cosine_mean": float(F.cosine_similarity(predicted, target, dim=1, eps=1e-8).mean()),
            "feature_norm_mean": float(norm.mean()),
            "feature_norm_sd": float(norm.std(correction=0)),
            "feature_variance_mean": float(predicted.var(dim=0, correction=0).mean()),
            "teacher_variance_mean": float(target.var(dim=0, correction=0).mean()),
            "kl_graph_to_teacher": float(objective.kl_loss(predicted, target))}


def verify_output_job(path, identity, job):
    receipt = read_json(Path(path) / "complete.json")
    require(receipt["run_identity_sha256"] == canonical_hash(identity) and receipt["job"] == job,
            "Follow-up completion identity mismatch")
    require(sha256_file(Path(path) / "record.json.gz") == receipt["record_sha256"],
            "Follow-up record checksum mismatch")
    record = json_gz(Path(path) / "record.json.gz")
    require(record["run_identity_sha256"] == canonical_hash(identity)
            and record["job"] == job, "Follow-up job identity mismatch")
    for filename, digest in record["artifact_sha256"].items():
        require(Path(filename).name == filename, "Invalid artifact path")
        require(sha256_file(Path(path) / filename) == digest, "Follow-up artifact checksum mismatch")
    return record


def evaluate_job(source, job, config, output, identity):
    record, data, teacher, training_path = source.load_job(job)
    backbone = source.load_backbone(record, training_path)
    masks = pools(data)
    arrays = {"labels": data.y.numpy(), "node_index": np.arange(data.num_nodes),
              **{f"{name}_mask": mask.numpy() for name, mask in masks.items()}}
    scores, alignment = [], {}
    with torch.no_grad():
        z = backbone.encode(data.x, data.edge_index).detach()
        require(bool(torch.isfinite(z).all()), "Non-finite graph embeddings")
        mean_features = train_mean_baseline(teacher, data.train_mask)
        alignment["train_mean"] = {name: alignment_statistics(mean_features, teacher, mask)
                                    for name, mask in masks.items()}
        for variant in config["evaluation"]["variants"]:
            representation = source.trained_representation(record, variant, training_path)
            features = representation(z).detach()
            if variant in config["evaluation"]["alignment_variants"]:
                initial = source.initial_representation(record, variant)
                initial_features = initial(z).detach()
                alignment[variant] = {
                    "trained": {name: alignment_statistics(features, teacher, mask) for name, mask in masks.items()},
                    "initial": {name: alignment_statistics(initial_features, teacher, mask) for name, mask in masks.items()},
                    "initial_state_sha256": record["variants"][variant]["initial_representation_state_sha256"],
                    "trained_state_sha256": record["variants"][variant]["representation_state_sha256"]}
            selected = source.selection["selections"]["/".join((job["dataset"], job["architecture"], variant))]["selected_index"]
            for index in config["evaluation"]["candidate_indices"]:
                candidate = record["variants"][variant]["candidates"][index]
                setup({"seed": job["seed"] + 2000, "cpu_threads": config["cpu_threads"]}, "cpu")
                head = nn.Linear(**record["variants"][variant]["head_config"])
                require(state_hash(head.state_dict()) == candidate["initial_head_state_sha256"],
                        "Initial head hash mismatch")
                head.load_state_dict(torch.load(training_path / candidate["head_file"], map_location="cpu", weights_only=True))
                freeze(head)
                logits = head(features)
                require(bool(torch.isfinite(logits).all()), "Non-finite candidate logits")
                predictions = logits.argmax(-1).numpy()
                validation_loss = float(F.cross_entropy(head(features[data.val_mask]), data.y[data.val_mask]))
                require(math.isclose(validation_loss, candidate["validation_loss"], rel_tol=1e-6, abs_tol=1e-6),
                        "Saved candidate validation loss did not reproduce")
                if index == selected:
                    original = source.original_predictions(record, variant)
                    for name in ("labels", "node_index", "train_mask", "stopping_mask", "val_mask", "test_mask"):
                        require(np.array_equal(arrays[name], original[name]), "Original prediction row/mask identity mismatch")
                    require(np.array_equal(predictions, original["predictions"]),
                            "Selected candidate predictions did not reproduce exactly")
                prediction_key = f"pred_{variant}_{index}"
                arrays[prediction_key] = predictions.astype(np.int16)
                scores.append({"variant": variant, "candidate_index": index,
                               "learning_rate": candidate["learning_rate"], "prediction_key": prediction_key,
                               "selected_original": index == selected, "validation_loss": validation_loss,
                               "head_sha256": candidate["head_sha256"],
                               **{key: candidate[key] for key in ("best_epoch", "epochs_run", "stopped_at_limit", "best_epoch_at_limit")},
                               "scores": {name: prediction_metrics(predictions, arrays["labels"], mask.numpy(), data.num_classes)
                                          for name, mask in masks.items()}})
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "predictions.npz", **arrays)
    payload = {"schema_version": 1, "job": job, "run_identity_sha256": canonical_hash(identity),
               "training_record_sha256": sha256_file(training_path / "training.json"),
               "backbone_state_sha256": record["backbone_state_sha256"], "num_classes": data.num_classes,
               "records": scores, "alignment": alignment,
               "alignment_scope": "Evaluation mode; each pool uses its own paired target rows. Mean baseline uses training targets only.",
               "artifact_sha256": {"predictions.npz": sha256_file(output / "predictions.npz")}}
    atomic_json_gz(output / "record.json.gz", payload)
    atomic_json(output / "complete.json", {"job": job, "run_identity_sha256": canonical_hash(identity),
                                          "record_sha256": sha256_file(output / "record.json.gz")})
    return payload


def run(source, config, output, *, resume=False, job_start=0, job_count=None):
    require(config["evaluation"]["variants"] == ["probe", "proxy", "purifier", "full"], "Unexpected evaluation variants")
    require(config["evaluation"]["candidate_indices"] == list(range(len(source.config["head"]["lrs"]))),
            "Evaluate every existing candidate rate")
    require(config["evaluation"]["alignment_variants"] == ["proxy", "purifier", "full"], "Unexpected alignment variants")
    require(config["evaluation"]["pools"] == ["train", "stopping", "val", "test", "nontrain"], "Unexpected alignment pools")
    require(type(job_start) is int and 0 <= job_start < len(source.jobs)
            and (job_count is None or type(job_count) is int and job_count > 0), "Invalid job slice")
    output = Path(output)
    identity = prepare_output(output, source, config, "saved_candidate_evaluation", resume=resume,
                              implementation_files=(Path(__file__),))
    jobs_root = output / "jobs"
    jobs_root.mkdir(exist_ok=True)
    jobs = source.jobs[job_start:None if job_count is None else job_start + job_count]
    for job in jobs:
        key = job_key(job)
        destination = jobs_root / key
        if destination.exists():
            require(resume, "Job output exists; use --resume")
            source.load_job(job)  # Recheck raw artifacts even when reusing a completed output.
            verify_output_job(destination, identity, job)
            print(f"Verified {key}", flush=True)
            continue
        lock = jobs_root / f".{key}.lock"
        lock.mkdir(exist_ok=False)
        staging = Path(tempfile.mkdtemp(prefix=f".{key}.partial-", dir=jobs_root))
        staging.rmdir()
        try:
            evaluate_job(source, job, config, staging, identity)
            staging.rename(destination)
        finally:
            lock.rmdir()
        print(f"Evaluated saved candidates and alignment: {key}", flush=True)
    return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--job-start", type=int, default=0)
    parser.add_argument("--job-count", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    source = FollowupSource(args.source, config)
    run(source, config, args.output, resume=args.resume, job_start=args.job_start, job_count=args.job_count)


if __name__ == "__main__":
    main()
