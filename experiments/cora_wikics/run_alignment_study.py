"""Alignment-schedule study: does Stage 1 fit, and what changes when it does?

The November 27 study trained Stage 1 for 200 epochs at learning rate 1e-4.
After training, every representation matched the teacher worse than a
constant teacher-mean vector, so its comparisons say little about
knowledge transfer. This study keeps the backbone, head, selection and
reporting protocol, changes only the alignment schedule, and adds the
missing shuffled no-KL arm. Phases:

``schedule``  Pilot seed only (never a study seed). For each variant and
              alignment learning rate, train Stage 1 and record the
              variant's own objective on validation nodes at fixed
              checkpoints. Select one (rate, epochs) per
              dataset/architecture/variant. No test rows or labels are
              read; classification labels train the backbone only.
``train``     Study seeds. Fit one backbone per job and every arm with the
              frozen schedule. Store validation losses, alignment-fit
              statistics and argmax test predictions for every head
              candidate. No test score is computed.
``select``    One head rate per dataset/architecture/arm by mean validation
              loss (the November 27 rule). Freezes a hash of all records.
``evaluate``  Score the frozen selection on test labels and write
              ``summary.json`` and ``RESULTS.md``.

Shuffled arms permute teacher rows within the training pool with the
November 28 permutations, so shuffled full matches that study's
``shuffled_full`` maps for the same job.
"""

import argparse
import gzip
import hashlib
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from experiments.cora_wikics.benchmark_models import make_backbone
from gnn import freeze
from knowledge_compression_loss import KnowledgeCompressionLoss
from experiments.arxiv.study_runtime import setup
from train_cora import train
from train_distillation import assert_frozen, fit_alignment, fit_head, make_representation, state_copy
from experiments.cora_wikics.train_followup_controls import shuffled_targets

ARMS = ("probe", "proxy", "purifier", "full", "shuffled_purifier", "shuffled_full")
ALIGNED = ("proxy", "purifier", "full")
BASE = {"shuffled_purifier": "purifier", "shuffled_full": "full"}
COMPARISONS = (
    ("full", "probe"), ("full", "purifier"), ("full", "proxy"), ("proxy", "probe"),
    ("purifier", "probe"), ("full", "shuffled_full"), ("purifier", "shuffled_purifier"),
)
INTERACTION = "(full - purifier) - (shuffled_full - shuffled_purifier)"


# ----------------------------------------------------------------------------- utilities

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def job_key(job):
    return f"{job['dataset']}-{job['architecture']}-split{job['split']:02d}-seed{job['seed']}"


def validate_config(config):
    require(config.get("schema_version") == 1, "Unsupported config schema")
    require(tuple(config["arms"]) == ARMS, "Unexpected arm list")
    require(config["selection"] == "group_mean_validation_loss", "Unexpected head selection rule")
    schedule = config["schedule"]
    checkpoints = schedule["epoch_checkpoints"]
    require(checkpoints == sorted(set(checkpoints)) and all(type(e) is int and e > 0 for e in checkpoints),
            "Epoch checkpoints must be increasing positive integers")
    require(all(r > 0 and math.isfinite(r) for r in schedule["learning_rates"]), "Invalid alignment rates")
    for name, grid in config["datasets"].items():
        require(name in ("cora", "wikics", "arxiv"), f"Unknown dataset {name}")
        require(schedule["pilot_seed"] not in grid["seeds"], "Pilot seed must not be a study seed")
    return config


def study_jobs(config, datasets=None):
    return [{"dataset": name, "architecture": arch, "split": split, "seed": seed}
            for name, grid in config["datasets"].items() if datasets is None or name in datasets
            for arch in config["architectures"] for split in grid["splits"] for seed in grid["seeds"]]


def pilot_jobs(config, datasets=None):
    schedule = config["schedule"]
    return [{"dataset": name, "architecture": arch, "split": split, "seed": schedule["pilot_seed"]}
            for name, splits in schedule["pilot_splits"].items()
            if name in config["datasets"] and (datasets is None or name in datasets)
            for arch in config["architectures"] for split in splits]


# ----------------------------------------------------------------------------- shared steps

def device_of(config):
    """CPU unless the config asks otherwise; the Cora/WikiCS config has no device key."""
    return config.get("device", "cpu")


def fit_backbone(data, job, config):
    """Same procedure, seeds and stopping mask as the November 27 runner."""
    setup({"seed": job["seed"], "cpu_threads": config["cpu_threads"]}, device_of(config))
    backbone_config = {key: config["backbone"][key] for key in ("hidden_dim", "embedding_dim", "dropout")}
    backbone_config.update(in_dim=data.x.shape[1], num_classes=int(data.num_classes))
    backbone = make_backbone(job["architecture"], backbone_config).to(data.x.device)
    training_data = data.clone()
    training_data.val_mask = data.stopping_mask
    run = train(backbone, training_data, config["backbone"])
    run.pop("history", None)
    backbone.zero_grad(set_to_none=True)
    freeze(backbone)
    with torch.no_grad():
        z = backbone.encode(data.x, data.edge_index).detach()
    require(bool(torch.isfinite(z).all()), "Non-finite graph embeddings")
    return backbone, backbone_config, z, run


def representation_config(z, teacher, config):
    return {"graph_dim": z.shape[1], "text_dim": teacher.shape[1],
            "hidden_dim": config["alignment"]["hidden_dim"], "dropout": config["alignment"]["dropout"]}


def initial_representation(variant, rep_config, job, config):
    """All aligned variants of a job start from the November 27 seed offset."""
    setup({"seed": job["seed"] + 1000, "cpu_threads": config["cpu_threads"]}, device_of(config))
    # Initialize on the CPU so every device starts from the same parameters.
    return make_representation("gcn" if variant == "probe" else variant, rep_config).to(device_of(config))


@torch.no_grad()
def fit_statistics(rep, z, teacher, mask, lambda_kl):
    """Evaluation-mode Stage 1 quantities on one node pool."""
    was_training = rep.training
    rep.eval()
    p, t = rep(z[mask]), teacher[mask]
    total, mse, kl = KnowledgeCompressionLoss(lambda_kl=lambda_kl)(p, t, return_parts=True)
    stats = {"objective": float(total), "mse": float(mse), "kl": float(kl),
             "cosine": float(F.cosine_similarity(p, t, dim=-1).mean()),
             "output_norm": float(p.norm(dim=-1).mean())}
    rep.train(was_training)
    return stats


@torch.no_grad()
def constant_baseline(teacher, train_mask, mask):
    """Predict the training-node teacher mean for every node."""
    mean = teacher[train_mask].mean(dim=0, keepdim=True)
    t = teacher[mask]
    p = mean.expand_as(t)
    return {"mse": float((p - t).pow(2).sum(-1).mean()),
            "cosine": float(F.cosine_similarity(p, t, dim=-1).mean())}


# ----------------------------------------------------------------------------- phase: schedule

def schedule_job(data, teacher, job, config):
    _, _, z, run = fit_backbone(data, job, config)
    rep_config = representation_config(z, teacher, config)
    schedule, alignment = config["schedule"], config["alignment"]
    checkpoints = schedule["epoch_checkpoints"]
    pool = data[f"{schedule['pool']}_mask"]
    record = {"job": job, "backbone": {k: run[k] for k in ("best_epoch", "epochs_run") if k in run},
              "baseline": constant_baseline(teacher, data.train_mask, pool), "curves": {}}
    inputs, targets = z[data.train_mask], teacher[data.train_mask]
    for variant in ALIGNED:
        lambda_kl = alignment["lambda_kl"] if variant == "full" else 0.0
        objective = KnowledgeCompressionLoss(lambda_kl=lambda_kl)
        for rate in schedule["learning_rates"]:
            rep = initial_representation(variant, rep_config, job, config)
            optimizer = torch.optim.Adam(rep.parameters(), lr=rate, weight_decay=alignment["weight_decay"])
            curve, diverged = {}, False
            rep.train()
            for epoch in range(1, checkpoints[-1] + 1):
                optimizer.zero_grad(set_to_none=True)
                loss = objective(rep(inputs), targets)
                if not bool(torch.isfinite(loss)):
                    diverged = True
                    break
                loss.backward()
                optimizer.step()
                if epoch in checkpoints:
                    curve[str(epoch)] = {"val": fit_statistics(rep, z, teacher, pool, lambda_kl),
                                         "train": fit_statistics(rep, z, teacher, data.train_mask, lambda_kl)}
            record["curves"][f"{variant}@{rate}"] = {"variant": variant, "learning_rate": rate,
                                                      "diverged": diverged, "checkpoints": curve}
    return record


def select_schedule(records, config):
    """One (rate, epochs) per dataset/architecture/variant from pilot validation objectives."""
    schedule = config["schedule"]
    groups = defaultdict(list)
    for record in records:
        groups[(record["job"]["dataset"], record["job"]["architecture"])].append(record)
    selections = {}
    for (dataset, arch), group in sorted(groups.items()):
        for variant in ALIGNED:
            options = []
            for rate in schedule["learning_rates"]:
                for epoch in schedule["epoch_checkpoints"]:
                    values = []
                    for record in group:
                        curve = record["curves"][f"{variant}@{rate}"]
                        point = curve["checkpoints"].get(str(epoch))
                        values.append(point["val"]["objective"] if point and not curve["diverged"] else math.inf)
                    options.append((statistics.fmean(values), epoch, rate))
            score, epochs, rate = min(options)
            require(math.isfinite(score), f"No finite schedule for {dataset}/{arch}/{variant}")
            selections[f"{dataset}/{arch}/{variant}"] = {"learning_rate": rate, "epochs": epochs,
                                                         "mean_val_objective": score,
                                                         "pilot_jobs": len(group)}
    return selections


# ----------------------------------------------------------------------------- phase: train

def train_job(data, teacher, job, config, schedule_selection, output):
    output.mkdir(parents=True, exist_ok=False)
    backbone, backbone_config, z, run = fit_backbone(data, job, config)
    frozen_backbone = state_copy(backbone)
    rep_config = representation_config(z, teacher, config)
    shuffled, mapping = shuffled_targets(teacher, data.train_mask, job, config["shuffle"])
    record = {"schema_version": 1, "job": job, "config_sha256": digest(config),
              # Hash only this dataset's schedule, so later pilots for other datasets
              # do not change it.
              "schedule_sha256": digest({k: v for k, v in schedule_selection.items()
                                         if k.startswith(job["dataset"] + "/")}),
              "backbone": {k: run[k] for k in ("best_epoch", "epochs_run") if k in run},
              "shuffle": {k: mapping[k] for k in ("seed", "fixed_points", "mapping_sha256")},
              "baseline": {pool: constant_baseline(teacher, data.train_mask, data[f"{pool}_mask"])
                           for pool in ("train", "val")},
              "arms": {}}
    predictions = {}
    group = f"{job['dataset']}/{job['architecture']}"
    for arm in ARMS:
        variant = BASE.get(arm, arm)
        rep = initial_representation(variant, rep_config, job, config)
        info = {"representation_variant": "probe" if arm == "probe" else variant}
        if arm != "probe":
            chosen = schedule_selection[f"{group}/{variant}"]
            lambda_kl = config["alignment"]["lambda_kl"] if variant == "full" else 0.0
            targets = shuffled if arm.startswith("shuffled_") else teacher
            started = time.perf_counter()
            history = fit_alignment(rep, z, targets, data.train_mask, epochs=chosen["epochs"],
                                    learning_rate=chosen["learning_rate"],
                                    weight_decay=config["alignment"]["weight_decay"], lambda_kl=lambda_kl)
            # Fit is always measured against the true teacher rows.
            info.update(schedule=chosen, lambda_kl=lambda_kl, alignment_seconds=time.perf_counter() - started,
                        final_training_loss=history[-1]["loss"],
                        fit={pool: fit_statistics(rep, z, teacher, data[f"{pool}_mask"], lambda_kl)
                             for pool in ("train", "val")})
        else:
            freeze(rep)
        fixed = state_copy(rep)
        with torch.no_grad():
            features = rep(z).detach()
        candidates = []
        for index, rate in enumerate(config["head"]["lrs"]):
            setup({"seed": job["seed"] + 2000, "cpu_threads": config["cpu_threads"]}, device_of(config))
            head = nn.Linear(features.shape[1], backbone_config["num_classes"]).to(features.device)
            history, best_epoch, best_loss = fit_head(
                head, features, data.y, data.train_mask, data.stopping_mask,
                epochs=config["head"]["epochs"], patience=config["head"]["patience"],
                learning_rate=rate, weight_decay=config["head"]["weight_decay"])
            with torch.no_grad():
                logits = head(features)
                validation_loss = F.cross_entropy(logits[data.val_mask], data.y[data.val_mask]).item()
            require(math.isfinite(validation_loss), "Non-finite validation loss")
            # Argmax only; labels are not compared with test rows in this phase.
            predictions[f"{arm}_{index}"] = logits[data.test_mask].argmax(-1).to(torch.int16).cpu().numpy()
            candidates.append({"index": index, "learning_rate": rate, "validation_loss": validation_loss,
                               "stopping_loss": best_loss, "best_epoch": best_epoch,
                               "epochs_run": len(history),
                               "stopped_at_limit": len(history) == config["head"]["epochs"]})
            assert_frozen(rep, fixed)
            assert_frozen(backbone, frozen_backbone)
        info["candidates"] = candidates
        record["arms"][arm] = info
    np.savez_compressed(output / "test_predictions.npz", **predictions)
    record["predictions_sha256"] = hashlib.sha256((output / "test_predictions.npz").read_bytes()).hexdigest()
    write_json(output / "training.json", record)
    return record


# ----------------------------------------------------------------------------- phase: select / evaluate

def collect(output):
    records = [read_json(path) for path in sorted((output / "jobs").glob("*/training.json"))]
    require(records, "No completed training records")
    return records


def select_heads(records):
    groups = defaultdict(list)
    for record in records:
        for arm in ARMS:
            groups[(record["job"]["dataset"], record["job"]["architecture"], arm)].append(
                [c["validation_loss"] for c in record["arms"][arm]["candidates"]])
    selections = {}
    for (dataset, arch, arm), losses in sorted(groups.items()):
        means = [statistics.fmean(values) for values in zip(*losses)]
        index = min(range(len(means)), key=lambda i: (means[i], i))  # Ties choose the lower rate.
        selections[f"{dataset}/{arch}/{arm}"] = {"selected_index": index, "mean_validation_losses": means,
                                                 "jobs": len(losses)}
    return selections


def metrics(pred, truth, num_classes):
    accuracy = float((pred == truth).mean())
    f1 = []
    for c in range(num_classes):
        tp = int(((pred == c) & (truth == c)).sum())
        denominator = int((pred == c).sum() + (truth == c).sum())
        f1.append(2 * tp / denominator if denominator else 0.0)
    return accuracy, float(np.mean(f1))


def seed_summary(per_job):
    """Average splits within each seed, then mean and sample SD across seed means."""
    by_seed = defaultdict(list)
    for job, value in per_job:
        by_seed[job["seed"]].append(value)
    means = [statistics.fmean(v) for _, v in sorted(by_seed.items())]
    return {"mean": statistics.fmean(means), "sd": statistics.stdev(means) if len(means) > 1 else 0.0,
            "seeds": len(means), "per_seed": means}


def evaluate(records, selections, labels_for):
    groups = defaultdict(list)
    for record in records:
        groups[(record["job"]["dataset"], record["job"]["architecture"])].append(record)
    summary = {}
    for (dataset, arch), group in sorted(groups.items()):
        rows, fits = {}, {}
        for arm in ARMS:
            index = selections[f"{dataset}/{arch}/{arm}"]["selected_index"]
            accuracy, macro = [], []
            for record in group:
                truth, num_classes, directory = labels_for(record["job"])
                pred = np.load(directory / "test_predictions.npz")[f"{arm}_{index}"].astype(int)
                a, m = metrics(pred, truth, num_classes)
                accuracy.append((record["job"], 100 * a))
                macro.append((record["job"], m))
            rows[arm] = {"accuracy": seed_summary(accuracy), "macro_f1": seed_summary(macro),
                         "head_rate": group[0]["arms"][arm]["candidates"][index]["learning_rate"],
                         "heads_at_limit": sum(r["arms"][arm]["candidates"][index]["stopped_at_limit"] for r in group),
                         "jobs": len(group), "_accuracy": accuracy}
            if arm != "probe":
                fits[arm] = {pool: {key: seed_summary([(r["job"], r["arms"][arm]["fit"][pool][key]) for r in group])
                                    for key in ("mse", "cosine", "objective")} for pool in ("train", "val")}
                fits[arm]["schedule"] = group[0]["arms"][arm]["schedule"]
        fits["constant_baseline"] = {pool: {key: seed_summary([(r["job"], r["baseline"][pool][key]) for r in group])
                                            for key in ("mse", "cosine")} for pool in ("train", "val")}
        paired = {}
        for left, right in COMPARISONS:
            differences = [(job, a - b) for (job, a), (_, b) in zip(rows[left]["_accuracy"], rows[right]["_accuracy"])]
            paired[f"{left} - {right}"] = seed_summary(differences)
        interaction = [(job, (f - p) - (sf - sp)) for (job, f), (_, p), (_, sf), (_, sp) in zip(
            rows["full"]["_accuracy"], rows["purifier"]["_accuracy"],
            rows["shuffled_full"]["_accuracy"], rows["shuffled_purifier"]["_accuracy"])]
        paired[INTERACTION] = seed_summary(interaction)
        for row in rows.values():
            row.pop("_accuracy")
        summary[f"{dataset}/{arch}"] = {"arms": rows, "paired_accuracy_points": paired, "alignment_fit": fits}
    return summary


LABELS = {"probe": "Frozen backbone + fresh head", "proxy": "Proxy only", "purifier": "Purifier without KL",
          "full": "Full model", "shuffled_purifier": "Shuffled teacher, no KL",
          "shuffled_full": "Shuffled teacher, full"}


def render(summary, schedule_selection):
    lines = ["# Alignment-schedule study results", "",
             "Accuracy in percent; paired differences in percentage points; macro-F1 on the 0–1 scale.",
             "Mean ± sample SD across seed means; WikiCS averages its splits within each seed first.",
             "Splits share a graph and test nodes; these are descriptive summaries, not significance tests.", ""]
    for group, block in summary.items():
        lines += [f"## {group}", "", "### Does Stage 1 fit now? (validation nodes, true teacher rows)", "",
                  "| Representation | Schedule (rate, epochs) | MSE | Cosine |", "|---|---|---:|---:|"]
        base = block["alignment_fit"]["constant_baseline"]["val"]
        lines.append(f"| Constant teacher mean | — | {base['mse']['mean']:.3f} | {base['cosine']['mean']:.3f} |")
        for arm in ARMS[1:]:
            fit = block["alignment_fit"][arm]
            s = fit["schedule"]
            lines.append(f"| {LABELS[arm]} | {s['learning_rate']:g}, {s['epochs']} | "
                         f"{fit['val']['mse']['mean']:.3f} | {fit['val']['cosine']['mean']:.3f} |")
        lines += ["", "### Classification", "",
                  "| Model | Accuracy | Macro-F1 | Head rate | Heads at epoch limit |", "|---|---:|---:|---:|---:|"]
        for arm, row in block["arms"].items():
            lines.append(f"| {LABELS[arm]} | {row['accuracy']['mean']:.2f} ± {row['accuracy']['sd']:.2f} | "
                         f"{row['macro_f1']['mean']:.4f} ± {row['macro_f1']['sd']:.4f} | {row['head_rate']:g} | "
                         f"{row['heads_at_limit']}/{row['jobs']} |")
        lines += ["", "| Paired comparison | Mean ± SD | Sign per seed |", "|---|---:|---|"]
        labels = {f"{left} - {right}": f"{LABELS[left]} − {LABELS[right]}" for left, right in COMPARISONS}
        labels[INTERACTION] = "KL effect with true rows − KL effect with shuffled rows"
        for name, value in block["paired_accuracy_points"].items():
            signs = "".join("+" if x > 0 else "−" if x < 0 else "0" for x in value["per_seed"])
            lines.append(f"| {labels[name]} | {value['mean']:+.2f} ± {value['sd']:.2f} | {signs} |")
        lines.append("")
    lines += ["## Protocol notes", "",
              "- Stage 1 schedules come from pilot seed 100 on validation nodes only; study seeds never informed them.",
              "- Shuffled arms reuse the schedule of their true-row counterpart and the November 28 permutation maps.",
              "- Backbones, head grid, head budget and the head-selection rule match the November 27 study.",
              "- Fit statistics compare each representation with the true teacher rows, including shuffled arms.",
              "- Cora and WikiCS test sets were exposed in earlier studies; this is a follow-up, not an untouched benchmark.",
              ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- CLI

def load_teacher_screen_vectors(dataset, teacher_dir, teacher):
    """Vectors written by teacher_screen.py --phase encode (<dir>/<dataset>/<teacher>/)."""
    from experiments.arxiv.teacher_screen import sha256_tensor
    directory = Path(teacher_dir) / dataset.name / teacher
    artifact = torch.load(directory / "teacher.pt", map_location="cpu", weights_only=True)
    manifest = json.loads((directory / "manifest.json").read_text())
    require(artifact["row_ids"] == dataset.row_ids, f"{directory}: row order mismatch")
    require(manifest["embeddings_sha256"] == sha256_tensor(artifact["embeddings"]),
            f"{directory}: vectors changed after encoding")
    return artifact["embeddings"], manifest


def load_inputs(config, data_dir, text_root, teacher_dir, datasets):
    """Datasets and teacher vectors. Configs without a "teacher" key use the
    November 27 MiniLM teacher folders; others use teacher_screen.py output."""
    from experiments.arxiv.study_data import load_study_dataset
    inputs = {}
    for name in config["datasets"]:
        if datasets and name not in datasets:
            continue
        dataset = load_study_dataset(name, data_dir, text_root=text_root)
        if "teacher" in config:
            teacher, manifest = load_teacher_screen_vectors(dataset, teacher_dir, config["teacher"])
        else:
            from experiments.cora_wikics.benchmark_data import load_prepared_teacher
            teacher, manifest = load_prepared_teacher(dataset, Path(teacher_dir) / name)
        inputs[name] = (dataset, teacher.to(device_of(config)), manifest)
    return inputs


def slice_jobs(jobs, start, count):
    return jobs[start:start + count if count else None]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=("schedule", "train", "select", "evaluate"), required=True)
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/alignment-2026-11-30.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--text-root", type=Path, default=Path("data"))
    parser.add_argument("--teacher-dir", type=Path,
                        help="Folder with <dataset>/ teacher outputs from benchmark_data.prepare_teacher.")
    parser.add_argument("--datasets", nargs="+", help="Restrict to these datasets.")
    parser.add_argument("--job-start", type=int, default=0)
    parser.add_argument("--job-count", type=int, default=0)
    args = parser.parse_args()
    config = validate_config(read_json(args.config))
    args.output.mkdir(parents=True, exist_ok=True)

    if args.phase in ("schedule", "train"):
        require(args.data_dir and args.teacher_dir, "--data-dir and --teacher-dir are required")
        inputs = load_inputs(config, args.data_dir, args.text_root, args.teacher_dir, args.datasets)

    if args.phase == "schedule":
        directory = args.output / "schedule"
        directory.mkdir(exist_ok=True)
        for job in slice_jobs(pilot_jobs(config, args.datasets), args.job_start, args.job_count):
            path = directory / f"{job_key(job)}.json"
            if path.exists():
                continue
            dataset, teacher, _ = inputs[job["dataset"]]
            started = time.perf_counter()
            write_json(path, schedule_job(dataset.split(job["split"]).to(device_of(config)), teacher, job, config))
            print(f"schedule {job_key(job)} {time.perf_counter() - started:.1f}s", flush=True)
        records = [read_json(p) for p in sorted(directory.glob("*.json"))]
        expected = {job_key(j) for j in pilot_jobs(config, args.datasets)}
        if expected <= {job_key(r["job"]) for r in records}:
            selection = select_schedule(records, config)
            write_json(args.output / "schedule_selection.json",
                       {"config_sha256": digest(config), "records_sha256": digest(records),
                        "selections": selection})
            print(json.dumps(selection, indent=2))
        return

    if args.phase == "train":
        frozen = read_json(args.output / "schedule_selection.json")
        require(frozen["config_sha256"] == digest(config), "Schedule was selected under another config")
        for job in slice_jobs(study_jobs(config, args.datasets), args.job_start, args.job_count):
            directory = args.output / "jobs" / job_key(job)
            if (directory / "training.json").exists():
                continue
            require(not directory.exists(), f"Incomplete job folder {directory}; remove it and resume")
            dataset, teacher, _ = inputs[job["dataset"]]
            started = time.perf_counter()
            train_job(dataset.split(job["split"]).to(device_of(config)), teacher, job, config, frozen["selections"], directory)
            print(f"train {job_key(job)} {time.perf_counter() - started:.1f}s", flush=True)
        return

    records = collect(args.output)
    if args.phase == "select":
        expected = {job_key(j) for j in study_jobs(config, args.datasets)}
        found = {job_key(r["job"]) for r in records}
        require(expected <= found, f"Missing {len(expected - found)} training jobs")
        records = [r for r in records if job_key(r["job"]) in expected]
        write_json(args.output / "head_selection.json",
                   {"records_sha256": digest(records), "datasets": sorted({r["job"]["dataset"] for r in records}),
                    "selections": select_heads(records)})
        return

    frozen = read_json(args.output / "head_selection.json")
    records = [r for r in records if r["job"]["dataset"] in frozen["datasets"]]
    require(digest(records) == frozen["records_sha256"], "Training records changed after selection")
    require(args.data_dir, "--data-dir is required to read test labels")
    from experiments.arxiv.study_data import load_study_dataset
    datasets = {name: load_study_dataset(name, args.data_dir, text_root=args.text_root)
                for name in frozen["datasets"]}
    cache = {}

    def labels_for(job):
        key = (job["dataset"], job["split"])
        if key not in cache:
            data = datasets[job["dataset"]].split(job["split"])
            cache[key] = (data.y[data.test_mask].numpy(), int(data.num_classes))
        return (*cache[key], args.output / "jobs" / job_key(job))

    summary = evaluate(records, frozen["selections"], labels_for)
    schedule = read_json(args.output / "schedule_selection.json")
    write_json(args.output / "summary.json", {"head_selection_sha256": digest(frozen),
                                              "schedule_selection": schedule["selections"], "groups": summary})
    (args.output / "RESULTS.md").write_text(render(summary, schedule["selections"]))
    print((args.output / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
