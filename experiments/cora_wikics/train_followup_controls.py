"""Fit frozen-protocol controls and paired head-budget checks before evaluation."""
import argparse
from collections import defaultdict
import copy
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from experiments.cora_wikics import evaluate_followup
from experiments.cora_wikics.evaluate_followup import pools, prediction_metrics, verify_output_job
from experiments.cora_wikics.followup_common import (FollowupSource, atomic_json, atomic_json_gz, canonical_hash,
                             json_gz, prepare_output, read_json, require, sha256_file)
from gnn import freeze
from experiments.cora_wikics.run_benchmark import caps, job_key, state_hash, utc_now
from train_cora import setup
from train_distillation import assert_frozen, fit_alignment, fit_head, state_copy


CONTROLS = ("shuffled_proxy", "shuffled_full", "proxy_kl", "teacher")
BUDGET_VARIANTS = ("purifier", "full")
REPRESENTATIONS = {"shuffled_proxy": "proxy", "shuffled_full": "full", "proxy_kl": "proxy"}


def validate_protocol(source):
    config, original = source.followup_config, source.config
    controls, budget = config["controls"], config["budget_sensitivity"]
    indices = list(range(len(original["head"]["lrs"])))
    require(controls["variants"] == list(CONTROLS), "Unexpected control matrix")
    require(budget["variants"] == list(BUDGET_VARIANTS), "Unexpected budget variants")
    require(controls["candidate_indices"] == budget["candidate_indices"] == indices,
            "Every original head rate must be retained")
    require(controls["reuse_original_config"] is True
            and controls["alignment_epochs"] == original["alignment"]["epochs"]
            and controls["head_epochs"] == original["head"]["epochs"], "Changed control budget")
    require(type(budget["head_epochs"]) is int and budget["head_epochs"] > original["head"]["epochs"],
            "Budget sensitivity must increase the fixed head cap")
    require(budget["require_exact_original_history_prefix"] is True
            and budget["pair_criterion"] == "either_original_head_reached_cap", "Changed replay policy")
    for value in (controls["shuffle_seed_offset"], controls["shuffle_split_multiplier"],
                  *controls["shuffle_dataset_offsets"].values()):
        require(type(value) is int and value >= 0, "Invalid shuffle seed setting")


def shuffled_targets(teacher, mask, job, settings):
    """Permute only training rows without consuming the model RNG stream."""
    nodes = mask.nonzero(as_tuple=True)[0]
    seed = (job["seed"] + settings["shuffle_seed_offset"]
            + settings["shuffle_split_multiplier"] * job["split"]
            + settings["shuffle_dataset_offsets"][job["dataset"]])
    permutation = torch.randperm(len(nodes), generator=torch.Generator().manual_seed(seed))
    mapped = nodes[permutation]
    result = teacher.clone()
    result[nodes] = teacher[mapped]
    require(torch.equal(result[~mask], teacher[~mask]), "Shuffle changed held-out teacher rows")
    require(torch.equal(mapped.sort().values, nodes), "Shuffle changed the training pool")
    mapping = {"seed": seed, "train_node_indices": nodes.tolist(),
               "source_node_indices": mapped.tolist(), "fixed_points": int((mapped == nodes).sum()),
               "architecture_independent": True, "scope": "within training pool only"}
    mapping["mapping_sha256"] = canonical_hash(mapping)
    return result, mapping


def initial_head(record, features, source):
    setup({"seed": record["seed"] + 2000, "cpu_threads": source.config["cpu_threads"]}, "cpu")
    head = nn.Linear(features.shape[1], record["backbone_config"]["num_classes"])
    expected = record["variants"]["proxy"]["candidates"][0]["initial_head_state_sha256"]
    require(state_hash(head.state_dict()) == expected, "Original head initialization mismatch")
    return head


def fit_budget_head(head, features, data, config, original_history, expected_best_state):
    """Restart Adam and require each original iterate before allowing an extension."""
    features = features.detach()
    train_features, train_labels = features[data.train_mask], data.y[data.train_mask]
    val_features, val_labels = features[data.stopping_mask], data.y[data.stopping_mask]
    optimizer = torch.optim.Adam(head.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    history, best_state, best_loss, best_epoch = [], None, math.inf, 0
    require(bool(original_history), "Original head history is empty")
    prefix_best_verified = False
    for epoch in range(1, config["epochs"] + 1):
        head.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(train_features), train_labels)
        require(bool(torch.isfinite(loss)), "Non-finite classifier loss")
        loss.backward()
        optimizer.step()
        head.eval()
        with torch.no_grad():
            val_loss = F.cross_entropy(head(val_features), val_labels).item()
        require(math.isfinite(val_loss), "Non-finite stopping loss")
        point = {"epoch": epoch, "train_loss": loss.item(), "val_loss": val_loss}
        if epoch <= len(original_history):
            require(point == original_history[epoch - 1], f"Original history replay mismatch at epoch {epoch}")
        history.append(point)
        if val_loss < best_loss:
            best_state, best_loss, best_epoch = state_copy(head), val_loss, epoch
        if epoch == len(original_history):
            require(state_hash(best_state) == state_hash(expected_best_state), "Original best tensor state replay mismatch")
            prefix_best_verified = True
        if epoch - best_epoch >= config["patience"]:
            break
    require(prefix_best_verified, "Replay stopped before the complete original history")
    head.load_state_dict(best_state)
    head.zero_grad(set_to_none=True)
    freeze(head)
    return history, best_epoch, best_loss


def _fit_candidate(head, features, data, source, output, prefix, index, *, original=None, job_path=None):
    settings = source.config["head"]
    epochs = (source.followup_config["budget_sensitivity"]["head_epochs"]
              if original is not None else settings["epochs"])
    options = {"epochs": epochs, "patience": settings["patience"],
               "learning_rate": settings["lrs"][index], "weight_decay": settings["weight_decay"]}
    initial_hash = state_hash(head.state_dict())
    started = time.perf_counter()
    if original is None:
        history, best_epoch, best_loss = fit_head(head, features, data.y, data.train_mask,
                                                data.stopping_mask, **options)
    else:
        original_history = json_gz(job_path / original["history_file"])
        require(len(original_history) == original["epochs_run"], "Original history length mismatch")
        history, best_epoch, best_loss = fit_budget_head(
            head, features, data, options, original_history,
            torch.load(job_path / original["head_file"], map_location="cpu", weights_only=True))
    elapsed = time.perf_counter() - started
    with torch.no_grad():
        validation_loss = F.cross_entropy(head(features[data.val_mask]), data.y[data.val_mask]).item()
    require(math.isfinite(validation_loss), "Non-finite validation loss")
    filename, history_file = f"{prefix}_head_{index}.pt", f"{prefix}_head_{index}_history.json.gz"
    torch.save(state_copy(head), output / filename)
    atomic_json_gz(output / history_file, history)
    result = {"index": index, "learning_rate": settings["lrs"][index],
              "validation_loss": validation_loss, "stopping_loss": best_loss,
              "training_seconds": elapsed, **caps(best_epoch, len(history), epochs),
              "head_file": filename, "history_file": history_file,
              "head_sha256": sha256_file(output / filename), "head_state_sha256": state_hash(head.state_dict()),
              "initial_head_state_sha256": initial_hash}
    if original is not None:
        result.update(refit=True, original_head_sha256=original["head_sha256"],
                      original_history_sha256=sha256_file(job_path / original["history_file"]),
                      original_epochs_run=original["epochs_run"], original_best_epoch=original["best_epoch"],
                      exact_history_prefix=True, original_best_state_verified=True)
    return result


def train_job(source, job, output, manifest):
    """Fit only with training/stopping masks; write no test predictions or metrics."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    original, data, teacher, original_path = source.load_job(job)
    backbone = source.load_backbone(original, original_path)
    frozen_backbone = state_copy(backbone)
    with torch.no_grad():
        z = backbone.encode(data.x, data.edge_index).detach()
    targets, mapping = shuffled_targets(teacher, data.train_mask, job, source.followup_config["controls"])
    atomic_json_gz(output / "shuffle_mapping.json.gz", mapping)
    record = {"schema_version": 1, **job, "created_at": utc_now(),
              "manifest_sha256": canonical_hash(manifest),
              "followup_config_sha256": canonical_hash(source.followup_config),
              "source_training_sha256": sha256_file(original_path / "training.json"),
              "backbone_state_sha256": original["backbone_state_sha256"],
              "input_identity_sha256": canonical_hash(original["input_identity"]),
              "shuffle": {k: v for k, v in mapping.items() if k not in ("train_node_indices", "source_node_indices")},
              "controls": {}, "budget": {}}
    for variant in CONTROLS:
        info = {"teacher_required_at_inference": variant == "teacher", "candidates": [],
                "architecture_independent_duplicate": variant == "teacher"}
        if variant == "teacher":
            features = teacher.detach()
            info["representation_variant"] = None
        else:
            representation_variant = REPRESENTATIONS[variant]
            rep = source.initial_representation(original, representation_variant).train().requires_grad_(True)
            initial_rep_hash = state_hash(rep.state_dict())
            alignment = source.config["alignment"]
            lambda_kl = alignment["lambda_kl"] if variant in ("shuffled_full", "proxy_kl") else 0.0
            started = time.perf_counter()
            history = fit_alignment(rep, z, targets if variant.startswith("shuffled_") else teacher,
                                    data.train_mask, epochs=alignment["epochs"],
                                    learning_rate=alignment["learning_rate"],
                                    weight_decay=alignment["weight_decay"], lambda_kl=lambda_kl)
            elapsed = time.perf_counter() - started
            atomic_json_gz(output / f"{variant}_alignment.json.gz", history)
            filename = f"{variant}_representation.pt"
            torch.save(state_copy(rep), output / filename)
            info.update(representation_variant=representation_variant, representation_file=filename,
                        initial_representation_state_sha256=initial_rep_hash,
                        representation_state_sha256=state_hash(rep.state_dict()), lambda_kl=lambda_kl,
                        alignment_history_file=f"{variant}_alignment.json.gz", alignment_seconds=elapsed)
            with torch.no_grad():
                features = rep(z).detach()
        info["head_config"] = {"in_features": features.shape[1], "out_features": original["backbone_config"]["num_classes"]}
        for index in source.followup_config["controls"]["candidate_indices"]:
            head = initial_head(original, features, source)
            info["candidates"].append(_fit_candidate(head, features, data, source, output, variant, index))
        record["controls"][variant] = info
        assert_frozen(backbone, frozen_backbone)
    for variant in BUDGET_VARIANTS:
        rep = source.trained_representation(original, variant, original_path)
        with torch.no_grad():
            features = rep(z).detach()
        candidates = []
        for index in source.followup_config["budget_sensitivity"]["candidate_indices"]:
            old = original["variants"][variant]["candidates"][index]
            affected = any(original["variants"][v]["candidates"][index]["stopped_at_limit"] for v in BUDGET_VARIANTS)
            if affected:
                head = initial_head(original, features, source)
                require(state_hash(head.state_dict()) == old["initial_head_state_sha256"], "Budget initialization mismatch")
                candidate = _fit_candidate(head, features, data, source, output, f"budget_{variant}", index,
                                           original=old, job_path=original_path)
            else:
                candidate = {**copy.deepcopy(old), "refit": False, "reuse_scope": "original saved best head"}
            candidates.append(candidate)
        record["budget"][variant] = {"representation_state_sha256": original["variants"][variant]["representation_state_sha256"],
                                     "candidates": candidates}
    assert_frozen(backbone, frozen_backbone)
    record["artifact_sha256"] = {p.name: sha256_file(p) for p in sorted(output.iterdir()) if p.is_file()}
    record["completed_at"] = utc_now()
    atomic_json(output / "training.json", record)
    return record


def verify_record(path, job, manifest, source):
    path = Path(path)
    record = read_json(path / "training.json")
    require(all(record[k] == v for k, v in job.items()) and record["manifest_sha256"] == canonical_hash(manifest),
            "Follow-up job identity mismatch")
    require(record["followup_config_sha256"] == canonical_hash(source.followup_config), "Follow-up config mismatch")
    require(record["source_training_sha256"] == source.selection["training_record_sha256"][job_key(job)],
            "Original training record mismatch")
    require(set(record["controls"]) == set(CONTROLS) and set(record["budget"]) == set(BUDGET_VARIANTS),
            "Incomplete follow-up variants")
    for name, digest in record["artifact_sha256"].items():
        require(Path(name).name == name and sha256_file(path / name) == digest, "Follow-up artifact checksum mismatch")
    indices = list(range(len(source.config["head"]["lrs"])))
    for section in ("controls", "budget"):
        for item in record[section].values():
            candidates = item["candidates"]
            require([c["index"] for c in candidates] == indices
                    and [c["learning_rate"] for c in candidates] == source.config["head"]["lrs"],
                    "Incomplete follow-up candidate grid")
            for candidate in candidates:
                if section == "controls" or candidate["refit"]:
                    require(record["artifact_sha256"].get(candidate["head_file"]) == candidate["head_sha256"],
                            "Follow-up head hash mismatch")
    return record


def train_matrix(source, output, manifest, *, resume=False, job_start=0, job_count=None):
    output = Path(output)
    require(type(job_start) is int and job_start >= 0 and (job_count is None or type(job_count) is int and job_count > 0),
            "Invalid job slice")
    jobs = source.jobs[job_start:None if job_count is None else job_start + job_count]
    directory = output / "jobs"
    directory.mkdir(exist_ok=True)
    for job in jobs:
        key = job_key(job)
        destination = directory / key
        if destination.exists():
            require(resume, "Completed job already exists")
            source.load_job(job)
            verify_record(destination, job, manifest, source)
            continue
        lock = directory / f".{key}.lock"
        lock.mkdir(exist_ok=False)
        staging = Path(tempfile.mkdtemp(prefix=f".{key}.partial-", dir=directory))
        staging.rmdir()
        try:
            require(not destination.exists(), "Job completed while acquiring lock")
            print(f"Training follow-up {key}", flush=True)
            train_job(source, job, staging, manifest)
            staging.rename(destination)
        finally:
            lock.rmdir()


def collect_records(source, output, manifest):
    directory = Path(output) / "jobs"
    expected = {job_key(job) for job in source.jobs}
    actual = {p.name for p in directory.iterdir() if p.is_dir() and not p.name.startswith(".")}
    require(actual == expected, "Incomplete or unexpected follow-up job grid")
    records = [verify_record(directory / job_key(job), job, manifest, source) for job in source.jobs]
    refits = sum(c["refit"] for r in records for v in r["budget"].values() for c in v["candidates"])
    require(refits == 2 * source.followup_config["budget_sensitivity"]["expected_pairs"], "Unexpected paired budget refit count")
    return records


def select_configuration(source, output, manifest):
    output = Path(output)
    records = collect_records(source, output, manifest)
    groups = defaultdict(list)
    for record in records:
        for variant in CONTROLS:
            groups[(record["dataset"], record["architecture"], variant)].append(record["controls"][variant]["candidates"])
    selections = {}
    for group, jobs in sorted(groups.items()):
        candidates = [{"index": i, "learning_rate": lr, "n_jobs": len(jobs),
                       "mean_validation_loss": float(np.mean([c[i]["validation_loss"] for c in jobs]))}
                      for i, lr in enumerate(source.config["head"]["lrs"])]
        require(all(math.isfinite(c["mean_validation_loss"]) for c in candidates), "Invalid selection loss")
        chosen = min(candidates, key=lambda c: (c["mean_validation_loss"], c["learning_rate"]))
        selections["/".join(group)] = {"selected_index": chosen["index"], "learning_rate": chosen["learning_rate"],
                                      "candidates": candidates}
    selection = {"schema_version": 1, "created_at": utc_now(), "manifest_sha256": canonical_hash(manifest),
                 "method": "Equal-weight mean validation cross-entropy per dataset/architecture/control; lower LR breaks exact ties.",
                 "selections": selections, "budget_selection": "All fixed rates; no new budget-rate selection.",
                 "training_record_sha256": {job_key(r): sha256_file(output / "jobs" / job_key(r) / "training.json") for r in records}}
    atomic_json(output / "selection.json", selection)
    return selection


def evaluate_job(source, job, record, output, selection, manifest):
    """Score every frozen candidate; teacher-only predictions require teacher vectors."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    original, data, teacher, original_path = source.load_job(job)
    training_path = output.parent.parent / "jobs" / job_key(job)
    backbone = source.load_backbone(original, original_path)
    with torch.no_grad():
        z = backbone.encode(data.x, data.edge_index).detach()
    rows = []
    masks = pools(data)
    arrays = {"labels": data.y.numpy(), "node_index": np.arange(data.num_nodes),
              **{f"{name}_mask": mask.numpy() for name, mask in masks.items()}}
    for section, variants in (("controls", CONTROLS), ("budget", BUDGET_VARIANTS)):
        for variant in variants:
            info = record[section][variant]
            if section == "budget":
                rep = source.trained_representation(original, variant, original_path)
                with torch.no_grad():
                    features = rep(z).detach()
            elif variant == "teacher":
                features = teacher.detach()
            else:
                rep = source.initial_representation(original, info["representation_variant"])
                rep.load_state_dict(torch.load(training_path / info["representation_file"], map_location="cpu", weights_only=True))
                require(state_hash(rep.state_dict()) == info["representation_state_sha256"], "Evaluation representation mismatch")
                with torch.no_grad():
                    features = rep(z).detach()
            if section == "controls":
                selected_index = selection["selections"]["/".join((job["dataset"], job["architecture"], variant))]["selected_index"]
            else:
                selected_index = source.selection["selections"]["/".join((job["dataset"], job["architecture"], variant))]["selected_index"]
            for candidate in info["candidates"]:
                head_root = original_path if section == "budget" and not candidate["refit"] else training_path
                require(sha256_file(head_root / candidate["head_file"]) == candidate["head_sha256"], "Evaluation head checksum mismatch")
                head = nn.Linear(features.shape[1], original["backbone_config"]["num_classes"])
                head.load_state_dict(torch.load(head_root / candidate["head_file"], map_location="cpu", weights_only=True))
                freeze(head)
                with torch.no_grad():
                    logits = head(features)
                    validation_loss = float(F.cross_entropy(head(features[data.val_mask]), data.y[data.val_mask]))
                require(bool(torch.isfinite(logits).all()), "Non-finite follow-up logits")
                require(math.isclose(validation_loss, candidate["validation_loss"], abs_tol=1e-6, rel_tol=1e-6),
                        "Follow-up validation loss did not reproduce")
                predictions = logits.argmax(-1).numpy()
                prediction_key = f"pred_{section}_{variant}_{candidate['index']}"
                arrays[prediction_key] = predictions.astype(np.int16)
                rows.append({"kind": "control" if section == "controls" else "budget", "variant": variant,
                             "base_variant": variant if section == "budget" else REPRESENTATIONS.get(variant),
                             "candidate_index": candidate["index"], "learning_rate": candidate["learning_rate"],
                             "prediction_key": prediction_key, "selected_by_validation": candidate["index"] == selected_index,
                             "selection_scope": "new control validation selection" if section == "controls" else "original pipeline rate",
                             "refit": candidate.get("refit"), "best_epoch": candidate["best_epoch"], "epochs_run": candidate["epochs_run"],
                             "stopped_at_limit": candidate["stopped_at_limit"], "best_epoch_at_limit": candidate["best_epoch_at_limit"],
                             "teacher_required_at_inference": section == "controls" and variant == "teacher",
                             "architecture_independent_duplicate": section == "controls" and variant == "teacher",
                             "scores": {name: prediction_metrics(predictions, arrays["labels"], mask.numpy(), data.num_classes)
                                        for name, mask in masks.items()},
                             "validation_loss": validation_loss, "head_sha256": candidate["head_sha256"]})
    np.savez_compressed(output / "predictions.npz", **arrays)
    payload = {"schema_version": 1, "job": job, "num_classes": data.num_classes,
               "run_identity_sha256": canonical_hash(manifest), "selection_sha256": canonical_hash(selection),
               "training_record_sha256": sha256_file(training_path / "training.json"),
               "backbone_state_sha256": original["backbone_state_sha256"], "records": rows,
               "artifact_sha256": {"predictions.npz": sha256_file(output / "predictions.npz")}}
    atomic_json_gz(output / "record.json.gz", payload)
    atomic_json(output / "complete.json", {"job": job, "run_identity_sha256": canonical_hash(manifest),
                                          "record_sha256": sha256_file(output / "record.json.gz")})
    return payload


def evaluate_matrix(source, output, manifest, *, selection_sha256, resume=False):
    output = Path(output)
    require(sha256_file(output / "selection.json") == selection_sha256, "Explicit frozen selection hash mismatch")
    selection = read_json(output / "selection.json")
    require(selection["manifest_sha256"] == canonical_hash(manifest), "Selection manifest mismatch")
    require(not (output / "results.json").exists(), "Final follow-up results already exist")
    records = collect_records(source, output, manifest)
    require(set(selection["training_record_sha256"]) == {job_key(j) for j in source.jobs}, "Selection job grid mismatch")
    directory = output / "evaluation"
    directory.mkdir(exist_ok=True)
    rows = []
    for job, record in zip(source.jobs, records):
        key = job_key(job)
        require(sha256_file(output / "jobs" / key / "training.json") == selection["training_record_sha256"][key],
                "Training evidence changed after selection")
        destination = directory / key
        if destination.exists():
            require(resume, "Evaluation job already exists")
            saved = verify_output_job(destination, manifest, job)
            require(saved["selection_sha256"] == canonical_hash(selection), "Resumed evaluation selection mismatch")
            job_rows = saved["records"]
        else:
            staging = Path(tempfile.mkdtemp(prefix=f".{key}.partial-", dir=directory))
            staging.rmdir()
            job_rows = evaluate_job(source, job, record, staging, selection, manifest)["records"]
            staging.rename(destination)
        rows.extend({**job, **row} for row in job_rows)
        print(f"Evaluated follow-up {key}", flush=True)
    expected = {(job_key(j), kind, v, i) for j in source.jobs
                for kind, variants in (("control", CONTROLS), ("budget", BUDGET_VARIANTS))
                for v in variants for i in range(len(source.config["head"]["lrs"]))}
    actual = [(job_key(r), r["kind"], r["variant"], r["candidate_index"]) for r in rows]
    require(len(actual) == len(set(actual)) and set(actual) == expected, "Incomplete evaluation candidate grid")
    result = {"schema_version": 1, "manifest_sha256": canonical_hash(manifest), "selection_sha256": selection_sha256,
              "completed_at": utc_now(), "n_jobs": len(records), "n_model_results": len(rows), "records": rows}
    atomic_json(output / "results.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("train", "select", "evaluate"), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--job-start", type=int, default=0)
    parser.add_argument("--job-count", type=int)
    parser.add_argument("--selection-sha256", help="Required frozen file hash for the evaluate phase")
    args = parser.parse_args()
    source = FollowupSource(args.source, read_json(args.config))
    validate_protocol(source)
    manifest = prepare_output(args.output, source, source.followup_config, "controls_and_budget",
                              resume=args.resume or args.phase != "train",
                              implementation_files=(Path(__file__), Path(evaluate_followup.__file__)))
    if args.phase == "train":
        train_matrix(source, args.output, manifest, resume=args.resume, job_start=args.job_start, job_count=args.job_count)
    elif args.phase == "select":
        select_configuration(source, args.output, manifest)
    else:
        require(bool(args.selection_sha256), "Evaluation requires the explicit frozen selection hash")
        evaluate_matrix(source, args.output, manifest, selection_sha256=args.selection_sha256, resume=args.resume)


if __name__ == "__main__":
    main()
