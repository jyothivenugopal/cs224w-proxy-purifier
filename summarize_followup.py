"""Publish and independently score a complete follow-up without importing Torch."""
import argparse
import base64
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics

import numpy as np

ORIGINAL = ("probe", "proxy", "purifier", "full")
CONTROLS = ("shuffled_proxy", "shuffled_full", "proxy_kl", "teacher")
BUDGET = ("purifier", "full")
POOLS = ("train", "stopping", "val", "test", "nontrain")
SHARED = ("labels", "node_index", *(f"{p}_mask" for p in POOLS))
SAVED_FILES = ("diagnostics.json.gz", "summary.json", "DIAGNOSTICS.md")
SOURCE_FILES = {"followup_common.py", "evaluate_followup.py", "train_followup_controls.py",
                "diagnostics_saved.py", "summarize_followup.py"}
ALIGNMENT_FIELDS = {"n_nodes", "mse_sum_features", "cosine_mean", "feature_norm_mean", "feature_norm_sd",
                    "feature_variance_mean", "teacher_variance_mean", "kl_graph_to_teacher"}
UNCHANGED_HEAD_FIELDS = ("validation_loss", "stopping_loss", "best_epoch", "epochs_run", "stopped_at_limit", "best_epoch_at_limit")
STOPPING_LOSS_TOLERANCE = 1e-6


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return sha(canonical(value))


def packed(data):
    return base64.b64encode(data).decode("ascii")


def unpack(bundle, name):
    return base64.b64decode(bundle[name], validate=True)


def read(bundle, name):
    raw = unpack(bundle, name)
    return json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)


def job_key(job):
    return f"{job['dataset']}-{job['architecture']}-split{job['split']:02d}-seed{job['seed']}"


def pred_key(job, kind, variant, index):
    return f"{job_key(job)}__{kind}__{variant}__{index}"


def array_digest(value):
    """Canonical integer/bool content identity, independent of NPZ storage dtype."""
    value = np.asarray(value)
    require(value.dtype.kind in "biu", "Invalid prediction/mask dtype")
    canonical_value = value.astype(np.bool_ if value.dtype.kind == "b" else "<i8", copy=False)
    return sha(canonical({"shape": list(value.shape), "kind": "bool" if value.dtype.kind == "b" else "integer"})
               + canonical_value.tobytes(order="C"))


def mean_sd(values):
    values = list(values)
    require(bool(values) and all(math.isfinite(v) for v in values), "Invalid summary values")
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values), "positive": sum(v > 0 for v in values), "negative": sum(v < 0 for v in values)}


def aggregate(grid, spec):
    require(set(grid) == {(se, sp) for se in spec["seeds"] for sp in spec["splits"]}, "Incomplete summary grid")
    per_seed = {str(se): statistics.mean(grid[se, sp] for sp in spec["splits"]) for se in spec["seeds"]}
    per_split = {str(sp): statistics.mean(grid[se, sp] for se in spec["seeds"]) for sp in spec["splits"]}
    return {"per_seed": per_seed, "seed_means": mean_sd(per_seed.values()),
            "per_split": per_split, "split_means": mean_sd(per_split.values())}


def score(predictions, labels, mask, classes):
    """Independent classwise counting, with zero F1 for absent classes."""
    require(predictions.shape == labels.shape == mask.shape and labels.ndim == 1, "Score shape mismatch")
    require(mask.dtype == bool and bool(mask.any()), "Empty or invalid score mask")
    require(predictions.dtype.kind in "iu" and labels.dtype.kind in "iu", "Noninteger predictions")
    require(np.all((predictions >= 0) & (predictions < classes))
            and np.all((labels >= 0) & (labels < classes)), "Class index outside range")
    truth, pred = labels[mask], predictions[mask]
    f1 = []
    for cls in range(classes):
        tp = int(np.sum((truth == cls) & (pred == cls)))
        denominator = int(np.sum(truth == cls)) + int(np.sum(pred == cls))
        f1.append(2 * tp / denominator if denominator else 0.0)
    return {"accuracy": float(np.mean(truth == pred)), "macro_f1": statistics.mean(f1), "n_nodes": len(truth)}


def _check_selection(selection, training, variants, original_config):
    expected_groups = {f"{d}/{a}/{v}" for d in original_config["datasets"]
                       for a in original_config["architectures"] for v in variants}
    require(set(selection["selections"]) == expected_groups, "Selection group grid mismatch")
    rates = original_config["head"]["lrs"]
    for group in sorted(expected_groups):
        dataset, architecture, variant = group.split("/")
        rows = [item["controls"][variant]["candidates"] for item in training.values()
                if item["dataset"] == dataset and item["architecture"] == architecture]
        means = [float(np.mean([row[i]["validation_loss"] for row in rows])) for i in range(len(rates))]
        chosen = selection["selections"][group]
        require(len(chosen["candidates"]) == len(rates), "Selection candidate grid mismatch")
        for i, item in enumerate(chosen["candidates"]):
            require(item["index"] == i and item["learning_rate"] == rates[i] and item["n_jobs"] == len(rows)
                    and math.isclose(item["mean_validation_loss"], means[i], rel_tol=0, abs_tol=1e-12),
                    "Selection candidate mean mismatch")
        winner = min(range(len(rates)), key=lambda i: (means[i], rates[i]))
        require(chosen["selected_index"] == winner and chosen["learning_rate"] == rates[winner],
                "Validation-selected control index mismatch")


def _check_shuffle(bundle, key, job, train_mask, training, settings, shared):
    filename = f"controls/jobs/{key}/shuffle_mapping.json.gz"
    require(sha(unpack(bundle, filename)) == training["artifact_sha256"]["shuffle_mapping.json.gz"],
            "Shuffle artifact checksum mismatch")
    mapping = read(bundle, filename)
    require(mapping["mapping_sha256"] == digest({k: v for k, v in mapping.items() if k != "mapping_sha256"}),
            "Shuffle mapping checksum mismatch")
    require({k: v for k, v in mapping.items() if k not in ("train_node_indices", "source_node_indices")} == training["shuffle"],
            "Shuffle training metadata mismatch")
    nodes, mapped = mapping["train_node_indices"], mapping["source_node_indices"]
    require(all(type(n) is int for n in nodes + mapped)
            and nodes == np.flatnonzero(train_mask).tolist() and sorted(mapped) == nodes,
            "Shuffle permutation must preserve exactly the training pool")
    expected_seed = job["seed"] + settings["shuffle_seed_offset"] + settings["shuffle_split_multiplier"] * job["split"] + settings["shuffle_dataset_offsets"][job["dataset"]]
    require(mapping["seed"] == expected_seed and mapping["architecture_independent"] is True
            and mapping["scope"] == "within training pool only"
            and mapping["fixed_points"] == sum(a == b for a, b in zip(nodes, mapped)), "Shuffle scope or fixed-point mismatch")
    identity = (job["dataset"], job["split"], job["seed"])
    require(identity not in shared or shared[identity] == mapping, "Cross-architecture shuffle mapping mismatch")
    shared[identity] = mapping


def _audit(bundle, arrays, sources):
    """Check immutable source links, complete grids, metadata, and every saved score."""
    config = read(bundle, "config.json")
    oc = read(bundle, "original/config.json")
    om = read(bundle, "original/manifest.json")
    osel = read(bundle, "original/selection.json")
    for filename, key in (("config.json", "config_sha256"), ("manifest.json", "manifest_sha256"),
                          ("selection.json", "selection_sha256"), ("export_manifest.json", "publication_manifest_sha256")):
        require(sha(unpack(bundle, "original/" + filename)) == config["source"][key], "Frozen original source hash mismatch")
    original_results = read(bundle, "original/results.json.gz")
    original_rows = {(job_key(row), row["variant"]): row for row in original_results["records"]}
    original_content = read(bundle, "original/compact_content.json")
    require(original_content["source_npz_sha256"] == read(bundle, "original/export_manifest.json")["files"]["predictions.npz"]["sha256"],
            "Original compact content source mismatch")
    require(sha(gzip.decompress(unpack(bundle, "original/results.json.gz"))) == config["source"]["results_sha256"],
            "Frozen original result hash mismatch")
    require(om["config"] == oc and om["config_sha256"] == digest(oc)
            and osel["config_sha256"] == digest(oc) and original_results["config_sha256"] == digest(oc)
            and original_results["selection_sha256"] == config["source"]["selection_sha256"], "Original config/selection link mismatch")
    require(om["source"]["source_sha256"] == config["source"]["source_sha256"]
            == digest(om["source"]["file_sha256"]), "Original training source identity mismatch")
    old_sources = read(bundle, "original/source_snapshot.json.gz")
    require(set(old_sources) == set(om["source"]["file_sha256"]), "Original source snapshot grid mismatch")
    for name, item in old_sources.items():
        require(sha(item["text"].encode()) == item["sha256"] == om["source"]["file_sha256"][name], "Original source snapshot checksum mismatch")
    require(set(sources) == SOURCE_FILES, "Follow-up source snapshot grid mismatch")
    for name, item in sources.items():
        require(sha(item["text"].encode()) == item["sha256"], "Follow-up source snapshot checksum mismatch")
    jobs = [{"dataset": d, "architecture": a, "split": sp, "seed": se}
            for d, spec in oc["datasets"].items() for a in oc["architectures"]
            for sp in spec["splits"] for se in spec["seeds"]]
    require(om["planned_jobs"] == jobs, "Original job grid mismatch")
    keys = {job_key(job) for job in jobs}
    require(set(osel["training_record_sha256"]) == keys, "Original frozen training grid mismatch")
    rates = oc["head"]["lrs"]
    require(config["evaluation"]["variants"] == list(ORIGINAL)
            and config["controls"]["variants"] == list(CONTROLS)
            and config["budget_sensitivity"]["variants"] == list(BUDGET), "Follow-up variant plan mismatch")
    for section in ("evaluation", "controls", "budget_sensitivity"):
        require(config[section]["candidate_indices"] == list(range(len(rates))), "Follow-up rate plan mismatch")
    manifests = {kind: read(bundle, kind + "/manifest.json") for kind in ("evaluation", "controls")}
    for kind, manifest in manifests.items():
        require(manifest["followup_config_sha256"] == digest(config) and manifest["runtime"] == om["runtime"], "Follow-up manifest config/runtime mismatch")
        require(manifest["source"] == {k: config["source"][k] for k in ("manifest_sha256", "config_sha256", "selection_sha256", "results_sha256", "source_sha256")},
                "Follow-up manifest source mismatch")
        require(manifest["kind"] == ("saved_candidate_evaluation" if kind == "evaluation" else "controls_and_budget"), "Follow-up producer kind mismatch")
        expected_implementation = {"followup_common.py", "evaluate_followup.py"}
        if kind == "controls":
            expected_implementation.add("train_followup_controls.py")
        require(set(manifest["implementation_sha256"]) == expected_implementation, "Follow-up implementation file grid mismatch")
        for name, checksum in manifest["implementation_sha256"].items():
            require(name in sources and sources[name]["sha256"] == checksum, "Frozen follow-up implementation mismatch")
    selection = read(bundle, "controls/selection.json")
    require(selection["manifest_sha256"] == digest(manifests["controls"])
            and set(selection["training_record_sha256"]) == keys, "Control selection identity mismatch")
    originals, controls = {}, {}
    for job in jobs:
        key = job_key(job)
        for destination, filename, checksums in (
                (originals, f"original/training/{key}.json", osel["training_record_sha256"]),
                (controls, f"controls/jobs/{key}/training.json", selection["training_record_sha256"])):
            require(sha(unpack(bundle, filename)) == checksums[key], "Frozen training record checksum mismatch")
            destination[key] = read(bundle, filename)
            require(all(destination[key][k] == v for k, v in job.items()), "Training record job mismatch")
        old, new = originals[key], controls[key]
        require(new["manifest_sha256"] == digest(manifests["controls"])
                and new["source_training_sha256"] == osel["training_record_sha256"][key]
                and new["backbone_state_sha256"] == old["backbone_state_sha256"], "Control training source mismatch")
        require(set(new["controls"]) == set(CONTROLS) and set(new["budget"]) == set(BUDGET), "Training variant grid mismatch")
        for section, variants in (("controls", CONTROLS), ("budget", BUDGET)):
            for variant in variants:
                candidates = new[section][variant]["candidates"]
                require([c["index"] for c in candidates] == list(range(len(rates)))
                        and [c["learning_rate"] for c in candidates] == rates, "Training candidate grid mismatch")
    _check_selection(selection, controls, CONTROLS, oc)
    flat, alignment, expected_arrays, refits, shuffle_maps = {}, {}, set(), 0, {}
    teacher_copies = {}
    for job in jobs:
        key = job_key(job)
        shared = f"{job['dataset']}-split{job['split']:02d}"
        labels = arrays[shared + "__labels"]
        require(np.array_equal(arrays[shared + "__node_index"], np.arange(len(labels))), "Node order mismatch")
        masks = {pool: arrays[f"{shared}__{pool}_mask"] for pool in POOLS}
        require(all(m.dtype == bool and m.shape == labels.shape and m.any() for m in masks.values()), "Invalid shared masks")
        require(np.array_equal(masks["nontrain"], ~masks["train"]), "Nontrain mask mismatch")
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"), ("train", "stopping"), ("test", "stopping")):
            require(not np.any(masks[a] & masks[b]), "Overlapping supervised masks")
        require(np.array_equal(masks["stopping"], masks["val"]) if job["dataset"] == "cora"
                else not np.any(masks["stopping"] & masks["val"]), "Stopping/validation role mismatch")
        _check_shuffle(bundle, key, job, masks["train"], controls[key], config["controls"], shuffle_maps)
        expected_arrays.update(f"{shared}__{name}" for name in SHARED)
        for name in ("labels", "node_index", "train_mask", "stopping_mask", "val_mask", "test_mask"):
            require(array_digest(arrays[f"{shared}__{name}"]) == original_content["shared"][f"{shared}__{name}"], "Original shared prediction content mismatch")
        for producer in ("evaluation", "controls"):
            prefix = f"evaluation/jobs/{key}" if producer == "evaluation" else f"controls/evaluation/{key}"
            receipt, payload = read(bundle, prefix + "/complete.json"), read(bundle, prefix + "/record.json.gz")
            manifest_hash = digest(manifests[producer])
            require(receipt["record_sha256"] == sha(unpack(bundle, prefix + "/record.json.gz"))
                    and receipt["job"] == payload["job"] == job
                    and receipt["run_identity_sha256"] == payload["run_identity_sha256"] == manifest_hash,
                    "Evaluation receipt or job identity mismatch")
            require(payload["training_record_sha256"] == (osel if producer == "evaluation" else selection)["training_record_sha256"][key]
                    and payload["backbone_state_sha256"] == originals[key]["backbone_state_sha256"], "Evaluation training link mismatch")
            require(payload["num_classes"] == originals[key]["backbone_config"]["num_classes"], "Original class-count mismatch")
            if producer == "controls":
                require(payload["selection_sha256"] == digest(selection), "Evaluation control selection mismatch")
            rows = payload["records"]
            expected = {("original", v, i) for v in ORIGINAL for i in range(len(rates))} if producer == "evaluation" else {
                (kind, v, i) for kind, vs in (("control", CONTROLS), ("budget", BUDGET)) for v in vs for i in range(len(rates))}
            actual = [(r.get("kind", "original"), r["variant"], r["candidate_index"]) for r in rows]
            require(len(actual) == len(set(actual)) and set(actual) == expected, "Incomplete evaluation candidate grid")
            for row in rows:
                kind, variant, i = row.get("kind", "original"), row["variant"], row["candidate_index"]
                original = originals[key]["variants"].get(variant, {}).get("candidates", [])
                candidate = original[i] if kind == "original" else controls[key]["controls" if kind == "control" else "budget"][variant]["candidates"][i]
                for field in ("best_epoch", "epochs_run", "stopped_at_limit", "best_epoch_at_limit", "head_sha256", "learning_rate"):
                    require(row[field] == candidate[field], "Evaluation candidate metadata mismatch")
                cap = config["budget_sensitivity"]["head_epochs"] if kind == "budget" and candidate["refit"] else oc["head"]["epochs"]
                require(type(row["best_epoch"]) is int and type(row["epochs_run"]) is int
                        and 1 <= row["best_epoch"] <= row["epochs_run"] <= cap
                        and row["stopped_at_limit"] == (row["epochs_run"] == cap)
                        and row["best_epoch_at_limit"] == (row["best_epoch"] == cap), "Invalid candidate epoch/cap metadata")
                require(row["learning_rate"] == rates[i] and math.isclose(row["validation_loss"], candidate["validation_loss"], rel_tol=1e-6, abs_tol=1e-6), "Evaluation validation-loss mismatch")
                selected = (selection if kind == "control" else osel)["selections"][f"{job['dataset']}/{job['architecture']}/{variant}"]["selected_index"]
                require(row["selected_original" if kind == "original" else "selected_by_validation"] == (i == selected), "Selected pipeline projection mismatch")
                if kind != "original":
                    teacher_only = kind == "control" and variant == "teacher"
                    require(row["teacher_required_at_inference"] == row["architecture_independent_duplicate"] == teacher_only,
                            "Teacher-only inference scope mismatch")
                if kind == "control" or kind == "budget" and candidate["refit"]:
                    require(controls[key]["artifact_sha256"][candidate["head_file"]] == candidate["head_sha256"], "Control head artifact link mismatch")
                else:
                    require(originals[key]["artifact_sha256"][candidate["head_file"]] == candidate["head_sha256"], "Original head artifact link mismatch")
                if kind == "budget":
                    require(type(row["refit"]) is bool and type(candidate["refit"]) is bool,
                            "Budget refit fields must be booleans")
                    affected = any(originals[key]["variants"][v]["candidates"][i]["stopped_at_limit"] for v in BUDGET)
                    require(row["refit"] == candidate["refit"] == affected, "Budget eligibility mismatch")
                    if affected:
                        require(candidate["exact_history_prefix"] is True and candidate["original_best_state_verified"] is True
                                and candidate["original_head_sha256"] == original[i]["head_sha256"]
                                and candidate["original_history_sha256"] == originals[key]["artifact_sha256"][original[i]["history_file"]]
                                and candidate["original_epochs_run"] == original[i]["epochs_run"]
                                and candidate["original_best_epoch"] == original[i]["best_epoch"], "Budget prefix identity mismatch")
                        require(candidate["epochs_run"] >= original[i]["epochs_run"]
                                and candidate["best_epoch"] >= original[i]["best_epoch"]
                                and candidate["stopping_loss"] <= original[i]["stopping_loss"] + STOPPING_LOSS_TOLERANCE,
                                "Budget replay epoch or stopping-loss mismatch")
                        if not original[i]["stopped_at_limit"]:
                            require(all(candidate[field] == original[i][field] for field in UNCHANGED_HEAD_FIELDS),
                                    "Uncapped budget partner metadata mismatch")
                        refits += 1
                    else:
                        require(all(candidate[field] == original[i][field] for field in (*UNCHANGED_HEAD_FIELDS, "head_file", "head_sha256")),
                                "Unchanged budget candidate mismatch")
                key_pred = pred_key(job, kind, variant, i)
                expected_arrays.add(key_pred)
                if kind == "budget" and not candidate["refit"]:
                    require(np.array_equal(arrays[key_pred], arrays[pred_key(job, "original", variant, i)]),
                            "Reused budget prediction mismatch")
                if kind == "budget" and candidate["refit"] and not original[i]["stopped_at_limit"]:
                    require(np.array_equal(arrays[key_pred], arrays[pred_key(job, "original", variant, i)]),
                            "Uncapped budget partner prediction mismatch")
                if kind == "control" and variant == "teacher":
                    identity = (job["dataset"], job["split"], job["seed"], i)
                    metadata = (candidate["head_sha256"], candidate["validation_loss"], selected)
                    require(identity not in teacher_copies or metadata == teacher_copies[identity][0],
                            "Cross-architecture teacher metadata mismatch")
                    require(identity not in teacher_copies or np.array_equal(arrays[key_pred], teacher_copies[identity][1]),
                            "Cross-architecture teacher prediction mismatch")
                    teacher_copies[identity] = (metadata, arrays[key_pred])
                if kind == "original" and i == selected:
                    require(array_digest(arrays[key_pred]) == original_content["selected_predictions"][f"{key}-{variant}"], "Original selected prediction content mismatch")
                require(set(row["scores"]) == set(POOLS), "Candidate score pool mismatch")
                for pool in POOLS:
                    independent = score(arrays[key_pred], labels, masks[pool], payload["num_classes"])
                    require(set(row["scores"][pool]) == set(independent), "Candidate score fields mismatch")
                    for metric, value in independent.items():
                        require(math.isfinite(row["scores"][pool][metric]) and abs(row["scores"][pool][metric] - value) <= (0 if metric == "n_nodes" else 1e-12), "Independent prediction score mismatch")
                    if kind == "original" and i == selected and pool in ("val", "test"):
                        old_score = original_rows[key, variant]["validation" if pool == "val" else pool]
                        require(all(abs(old_score[m] - independent[m]) <= {"accuracy": 1e-7, "macro_f1": 1e-6, "n_nodes": 0}[m]
                                    for m in independent), "Original selected score did not reproduce")
                flat[key, kind, variant, i] = {**job, **row, "kind": kind}
            if producer == "evaluation":
                align = payload["alignment"]
                require(set(align) == {"train_mean", "proxy", "purifier", "full"}, "Alignment variant grid mismatch")
                for variant in align:
                    if variant != "train_mean":
                        for prefix in ("initial", "trained"):
                            original_field = "initial_representation_state_sha256" if prefix == "initial" else "representation_state_sha256"
                            require(align[variant][prefix + "_state_sha256"] == originals[key]["variants"][variant][original_field], "Alignment representation identity mismatch")
                    states = {"baseline": align[variant]} if variant == "train_mean" else {k: align[variant][k] for k in ("trained", "initial")}
                    for state, pools in states.items():
                        require(set(pools) == set(POOLS), "Alignment pool grid mismatch")
                        for pool, stats in pools.items():
                            require(set(stats) == ALIGNMENT_FIELDS, "Alignment statistic field grid mismatch")
                            require(stats["n_nodes"] == int(masks[pool].sum()) and all(math.isfinite(x) for x in stats.values()), "Invalid recorded alignment statistics")
                alignment[key] = {"job": job, "values": align}
    require(set(arrays.files if hasattr(arrays, "files") else arrays) == expected_arrays, "Compact prediction array grid mismatch")
    require(refits == 2 * config["budget_sensitivity"]["expected_pairs"], "Exact-prefix refit count mismatch")
    result = read(bundle, "controls/results.json")
    expected_control_rows = [{**job, **r} for job in jobs for r in read(bundle, f"controls/evaluation/{job_key(job)}/record.json.gz")["records"]]
    require(result["records"] == expected_control_rows and result["n_jobs"] == len(jobs)
            and result["n_model_results"] == len(expected_control_rows)
            and result["selection_sha256"] == sha(unpack(bundle, "controls/selection.json"))
            and result["manifest_sha256"] == digest(manifests["controls"]), "Control result summary identity mismatch")
    return oc, config, flat, alignment, refits


def audit(bundle, arrays, sources):
    try:
        return _audit(bundle, arrays, sources)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(f"Malformed follow-up evidence: {exc}") from exc


def summarize(oc, config, flat, alignment, refits, sources):
    output = {"schema_version": 1, "counts": {kind: sum(k[1] == kind for k in flat) for kind in ("original", "control", "budget")},
              "exact_prefix_refits_reported": refits, "groups": {},
              "source_versions": {"original_commit": config["source"]["git_commit"], "followup_config_sha256": digest(config),
                                  "implementation_sha256": {name: value["sha256"] for name, value in sources.items()}},
              "scope": "Post-hoc follow-up with prior test exposure. Seed SD is descriptive; shared graphs and test nodes are not independent samples.",
              "verification_scope": "NumPy recomputes saved prediction scores and summaries. It does not rerun model inference, training, prefix replay, or alignment tensors."}
    contrasts = {"full_minus_probe": (("original", "full"), ("original", "probe")),
                 "full_minus_no_kl": (("original", "full"), ("original", "purifier")),
                 "full_minus_proxy": (("original", "full"), ("original", "proxy")),
                 "true_minus_shuffled_proxy": (("original", "proxy"), ("control", "shuffled_proxy")),
                 "true_minus_shuffled_full": (("original", "full"), ("control", "shuffled_full")),
                 "proxy_kl_minus_proxy": (("control", "proxy_kl"), ("original", "proxy")),
                 "proxy_kl_minus_full": (("control", "proxy_kl"), ("original", "full")),
                 "shuffled_full_minus_true_no_kl": (("control", "shuffled_full"), ("original", "purifier"))}
    for dataset, spec in oc["datasets"].items():
        for arch in oc["architectures"]:
            jobs = {(se, sp): f"{dataset}-{arch}-split{sp:02d}-seed{se}" for se in spec["seeds"] for sp in spec["splits"]}
            group = {"rates": {}, "selected_pipelines": {}, "alignment": {}, "caps": {}}
            for i, rate in enumerate(oc["head"]["lrs"]):
                block = {}
                for name, (a, b) in contrasts.items():
                    block[name] = {pool: {metric: aggregate({job: scale * (flat[key, *a, i]["scores"][pool][field] - flat[key, *b, i]["scores"][pool][field])
                                                                           for job, key in jobs.items()}, spec)
                                                  for metric, field, scale in (("accuracy_pp", "accuracy", 100), ("macro_f1", "macro_f1", 1))}
                                   for pool in ("val", "test")}
                block["budget_contrast_change"] = {pool: {metric: aggregate({job: scale * (
                    flat[key, "budget", "full", i]["scores"][pool][field] - flat[key, "budget", "purifier", i]["scores"][pool][field]
                    - flat[key, "original", "full", i]["scores"][pool][field] + flat[key, "original", "purifier", i]["scores"][pool][field])
                    for job, key in jobs.items()}, spec) for metric, field, scale in (("accuracy_pp", "accuracy", 100), ("macro_f1", "macro_f1", 1))}
                    for pool in ("val", "test")}
                group["rates"][str(rate)] = block
            for kind, variants in (("original", ORIGINAL), ("control", CONTROLS), ("budget", BUDGET)):
                for variant in variants:
                    selected = {job: next(flat[key, kind, variant, i] for i in range(len(oc["head"]["lrs"]))
                                          if flat[key, kind, variant, i]["selected_original" if kind == "original" else "selected_by_validation"])
                                for job, key in jobs.items()}
                    group["selected_pipelines"][f"{kind}/{variant}"] = {
                        "rates": sorted({r["learning_rate"] for r in selected.values()}),
                        "scores": {pool: {metric: aggregate({job: r["scores"][pool][metric] for job, r in selected.items()}, spec)
                                          for metric in ("accuracy", "macro_f1")} for pool in ("val", "test")}}
                    group["caps"][f"{kind}/{variant}"] = {"selected_reached": sum(r["stopped_at_limit"] for r in selected.values()),
                        "selected_best_at_limit": sum(r["best_epoch_at_limit"] for r in selected.values()),
                        "all_candidates_reached": sum(flat[key, kind, variant, i]["stopped_at_limit"] for key in jobs.values() for i in range(len(oc["head"]["lrs"]))),
                        "by_rate": {str(rate): {"n_jobs": len(jobs),
                            "reached": sum(flat[key, kind, variant, i]["stopped_at_limit"] for key in jobs.values()),
                            "best_at_limit": sum(flat[key, kind, variant, i]["best_epoch_at_limit"] for key in jobs.values()),
                            "refits": sum(flat[key, kind, variant, i].get("refit") is True for key in jobs.values())}
                            for i, rate in enumerate(oc["head"]["lrs"])}}
            for variant in ("train_mean", "proxy", "purifier", "full"):
                group["alignment"][variant] = {}
                for state in (("baseline",) if variant == "train_mean" else ("trained", "initial")):
                    values = {job: alignment[key]["values"][variant] if variant == "train_mean" else alignment[key]["values"][variant][state] for job, key in jobs.items()}
                    group["alignment"][variant][state] = {pool: {metric: aggregate({job: v[pool][metric] for job, v in values.items()}, spec)
                                                               for metric in next(iter(values.values()))[pool] if metric != "n_nodes"} for pool in POOLS}
            output["groups"][f"{dataset}/{arch}"] = group
    return output


def report_markdown(summary):
    # JSON object order is not part of the summary format.
    groups = sorted(summary["groups"])
    kinds = ("original", "control", "budget")
    counts = {kind: summary["counts"][kind] for kind in kinds}
    pipelines = tuple(f"{kind}/{variant}" for kind, variants in
                      (("original", ORIGINAL), ("control", CONTROLS), ("budget", BUDGET)) for variant in variants)
    contrasts = ("full_minus_probe", "full_minus_no_kl", "full_minus_proxy", "true_minus_shuffled_proxy",
                 "true_minus_shuffled_full", "proxy_kl_minus_proxy", "proxy_kl_minus_full",
                 "shuffled_full_minus_true_no_kl", "budget_contrast_change")
    rates = sorted(summary["groups"][groups[0]]["rates"], key=float)
    lines = ["# Follow-up results", "", summary["scope"], summary["verification_scope"], "",
             f"Original source commit: `{summary['source_versions']['original_commit']}`. The compressed summary records every follow-up source hash.",
             "Use the archived verifier/report revision when reproducing this publication.", "",
             f"Candidate counts: {counts}. Saved receipts report {summary['exact_prefix_refits_reported']} refits with exact original-history prefixes.",
             "All original seeds, splits, and head rates remain in each comparison. Teacher-only controls require teacher vectors at inference.",
             "Teacher controls repeated across architectures do not provide independent replications.", "",
             "## Matched-rate test contrasts", "", "Differences use accuracy percentage points and the 0–1 macro-F1 scale. Values are mean ± seed SD.", "",
             "| Group | Rate | Contrast | Accuracy | Macro-F1 |", "|---|---:|---|---:|---:|"]
    for name in groups:
        group = summary["groups"][name]
        for rate in rates:
            for contrast in contrasts:
                pools = group["rates"][rate][contrast]
                acc, f1 = (pools["test"][m]["seed_means"] for m in ("accuracy_pp", "macro_f1"))
                lines.append(f"| {name} | {rate} | {contrast} | {acc['mean']:+.3f} ± {acc['sample_sd']:.3f} | {f1['mean']:+.5f} ± {f1['sample_sd']:.5f} |")
    lines += ["", "Budget contrast change means (full minus no-KL at the extended budget) minus the original contrast at the same rate.",
              "Unaffected pairs reuse original heads. All rows remain in the comparison; rates were not selected from these test results.", "",
              "Shuffled full minus true no-KL is descriptive. Without shuffled no-KL, it cannot identify a fraction of the KL effect.", "",
              "## Separately selected pipelines", "", "Control rates use their frozen validation choices. Budget rows keep the original pipeline rate.", "",
              "| Group | Pipeline | Rate | Test accuracy | Test macro-F1 | Selected cap hits |", "|---|---|---:|---:|---:|---:|"]
    for name in groups:
        group = summary["groups"][name]
        for pipeline in pipelines:
            values = group["selected_pipelines"][pipeline]
            a, f = (values["scores"]["test"][m]["seed_means"] for m in ("accuracy", "macro_f1"))
            lines.append(f"| {name} | {pipeline} | {values['rates'][0]} | {100*a['mean']:.3f} ± {100*a['sample_sd']:.3f} | {f['mean']:.5f} ± {f['sample_sd']:.5f} | {group['caps'][pipeline]['selected_reached']} |")
    lines += ["", "## Cap hits at every rate", "", "Each cell shows cap hits / jobs (best epoch at cap). Budget rows include unchanged heads that were reused.", "",
              "| Group | Pipeline | " + " | ".join(rates) + " |", "|---|---|" + "---:|" * len(rates)]
    for name in groups:
        group = summary["groups"][name]
        for pipeline in pipelines:
            values = group["caps"][pipeline]
            cells = [f"{v['reached']}/{v['n_jobs']} ({v['best_at_limit']} best)"
                     for v in (values["by_rate"][rate] for rate in rates)]
            lines.append(f"| {name} | {pipeline} | " + " | ".join(cells) + " |")
    lines += ["", "## Alignment on training and nontraining nodes", "", "These evaluation-mode statistics come from saved producer records. The compact verifier cannot recompute them without tensors.",
              "Values average splits within each seed, then average seed means. Norm SD is the recorded within-pool SD, averaged in the same way.", "",
              "| Group | Variant/state | Pool | Summed-feature MSE | Mean cosine | Mean norm | Norm SD | Feature variance | Teacher variance |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for name in groups:
        group = summary["groups"][name]
        for variant in ("train_mean", "proxy", "purifier", "full"):
            for state in (("baseline",) if variant == "train_mean" else ("trained", "initial")):
                pools = group["alignment"][variant][state]
                for pool in ("train", "nontrain"):
                    values = [pools[pool][metric]["seed_means"]["mean"] for metric in (
                        "mse_sum_features", "cosine_mean", "feature_norm_mean", "feature_norm_sd", "feature_variance_mean", "teacher_variance_mean")]
                    lines.append(f"| {name} | {variant}/{state} | {pool} | " + " | ".join(f"{v:.5f}" for v in values) + " |")
    lines += ["", "The compressed evidence retains all classification pools. The summary includes validation/test contrasts and all alignment pools.",
              "The saved diagnostics directory covers class-level errors, timing dispersion, and logged training losses.", ""]
    return "\n".join(lines)


def _file_inventory(root):
    return {p.relative_to(root).as_posix(): {"sha256": sha(p.read_bytes()), "bytes": p.stat().st_size}
            for p in sorted(root.rglob("*")) if p.is_file() and p != root / "publication_manifest.json"}


def source_snapshot(root, names):
    sources = {}
    for name in sorted(names):
        raw = (Path(root) / name).read_bytes()
        sources[name] = {"text": raw.decode("utf-8"), "sha256": sha(raw)}
    return sources


def _check_saved_provenance(saved, bundle, sources):
    try:
        detail = json.loads(gzip.decompress(saved["diagnostics.json.gz"]))
        expected = {name: item["sha256"] for name, item in read(bundle, "original/export_manifest.json")["files"].items()}
        expected["export_manifest.json"] = sha(unpack(bundle, "original/export_manifest.json"))
        require(detail["script_sha256"] == sources["diagnostics_saved.py"]["sha256"], "Saved diagnostic implementation mismatch")
        require(detail["source_sha256"] == expected, "Saved diagnostic original source mismatch")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Malformed saved diagnostic provenance: {exc}") from exc


def write_publication(output, config_bytes, bundle, arrays, sources, saved, frozen_selection=None):
    output = Path(output)
    require(not output.exists(), "Publication output already exists")
    require(set(saved) == set(SAVED_FILES), "Saved diagnostic file grid mismatch")
    if frozen_selection is not None:
        require(unpack(bundle, "controls/selection.json") == Path(frozen_selection).read_bytes(), "External frozen selection bytes mismatch")
    bundle = {**bundle, "saved_hashes.json": packed(canonical({name: sha(data) for name, data in saved.items()}))}
    oc, config, flat, alignment, refits = audit(bundle, arrays, sources)
    _check_saved_provenance(saved, bundle, sources)
    require(json.loads(config_bytes) == config, "Frozen config copy mismatch")
    summary = summarize(oc, config, flat, alignment, refits, sources)
    output.mkdir(parents=True)
    (output / "config.json").write_bytes(config_bytes)
    for name, value in (("evidence.json.gz", bundle), ("source_snapshot.json.gz", sources), ("summary.json.gz", summary)):
        (output / name).write_bytes(gzip.compress(canonical(value), mtime=0))
    np.savez_compressed(output / "predictions.npz", **{k: arrays[k] for k in sorted(arrays)})
    (output / "RESULTS.md").write_text(report_markdown(summary), encoding="utf-8")
    (output / "saved").mkdir()
    for name, data in saved.items():
        require(Path(name).name == name, "Invalid saved diagnostic filename")
        (output / "saved" / name).write_bytes(data)
    manifest = {"format": "cs224w-followup-v2", "files": _file_inventory(output), "config_sha256": sha(config_bytes)}
    manifest["manifest_sha256"] = digest(manifest)
    (output / "publication_manifest.json").write_bytes(canonical(manifest) + b"\n")
    return verify(output, frozen_selection)


def verify(output, frozen_selection=None):
    output = Path(output)
    manifest = json.loads((output / "publication_manifest.json").read_bytes())
    require(manifest["format"] == "cs224w-followup-v2" and manifest["manifest_sha256"] == digest({k: v for k, v in manifest.items() if k != "manifest_sha256"}), "Publication manifest checksum mismatch")
    require(manifest["files"] == _file_inventory(output), "Publication file inventory mismatch")
    required = {"config.json", "evidence.json.gz", "source_snapshot.json.gz", "summary.json.gz", "predictions.npz", "RESULTS.md",
                *("saved/" + name for name in SAVED_FILES)}
    require(set(manifest["files"]) == required, "Publication required-file grid mismatch")
    require(sha((output / "config.json").read_bytes()) == manifest["config_sha256"], "Publication config checksum mismatch")
    load = lambda name: json.loads(gzip.decompress((output / name).read_bytes()))
    bundle, sources = load("evidence.json.gz"), load("source_snapshot.json.gz")
    if frozen_selection is not None:
        require(unpack(bundle, "controls/selection.json") == Path(frozen_selection).read_bytes(), "External frozen selection bytes mismatch")
    saved = {name: (output / "saved" / name).read_bytes() for name in SAVED_FILES}
    require(read(bundle, "saved_hashes.json") == {name: sha(data) for name, data in saved.items()}, "Saved diagnostic hash link mismatch")
    require(unpack(bundle, "config.json") == (output / "config.json").read_bytes(), "Frozen config bytes mismatch")
    with np.load(output / "predictions.npz", allow_pickle=False) as arrays:
        oc, config, flat, alignment, refits = audit(bundle, arrays, sources)
    _check_saved_provenance(saved, bundle, sources)
    summary = summarize(oc, config, flat, alignment, refits, sources)
    saved_summary = load("summary.json.gz")
    require(summary == saved_summary, "Derived follow-up summary mismatch")
    require(report_markdown(saved_summary) == (output / "RESULTS.md").read_text(encoding="utf-8"), "Derived follow-up report mismatch")
    return {"status": "passed", "model_records": len(flat), "counts": summary["counts"], "exact_prefix_refits_reported": refits,
            "selection_verification": "external_bytes" if frozen_selection is not None else "internal_only"}


def publish(original_publication, saved, evaluation, controls, config_path, output, frozen_selection):
    paths = [Path(p).resolve() for p in (original_publication, saved, evaluation, controls)]
    original_publication, saved, evaluation, controls = paths
    output = Path(output).resolve()
    require(all(output != p and p not in output.parents and output not in p.parents for p in paths), "Publication must be separate from every input")
    require(not output.exists(), "Publication output already exists")
    require((controls / "selection.json").read_bytes() == Path(frozen_selection).read_bytes(), "External frozen selection bytes mismatch")
    spec = importlib.util.spec_from_file_location("_original_export", Path(__file__).with_name("export_benchmark.py"))
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    exporter.verify_export(original_publication)
    bundle = {"config.json": packed(Path(config_path).read_bytes())}
    for name in ("config.json", "manifest.json", "selection.json", "export_manifest.json", "results.json.gz", "source_snapshot.json.gz"):
        bundle["original/" + name] = packed((original_publication / name).read_bytes())
    training = exporter.read_json(original_publication / "training_evidence.json")
    for key, item in training.items():
        bundle[f"original/training/{key}.json"] = packed((json.dumps(item["record"], indent=2, allow_nan=False) + "\n").encode())
    original_content = {"source_npz_sha256": sha((original_publication / "predictions.npz").read_bytes()),
                        "shared": {}, "selected_predictions": {}}
    with np.load(original_publication / "predictions.npz", allow_pickle=False) as previous:
        for job in read(bundle, "original/manifest.json")["planned_jobs"]:
            key, shared = job_key(job), f"{job['dataset']}-split{job['split']:02d}"
            for name in ("labels", "node_index", "train_mask", "stopping_mask", "val_mask", "test_mask"):
                original_content["shared"][f"{shared}__{name}"] = array_digest(previous[f"{shared}__{name}"])
            for variant in ORIGINAL:
                original_content["selected_predictions"][f"{key}-{variant}"] = array_digest(previous[f"{key}-{variant}__predictions"])
    bundle["original/compact_content.json"] = packed(canonical(original_content))
    for directory, names, prefix in ((evaluation, ("manifest.json",), "evaluation"),
                                      (controls, ("manifest.json", "selection.json", "results.json"), "controls")):
        for name in names:
            bundle[f"{prefix}/{name}"] = packed((directory / name).read_bytes())
    arrays = {}
    jobs = read(bundle, "original/manifest.json")["planned_jobs"]
    for job in jobs:
        key, shared = job_key(job), f"{job['dataset']}-split{job['split']:02d}"
        for name in ("training.json", "shuffle_mapping.json.gz"):
            bundle[f"controls/jobs/{key}/{name}"] = packed((controls / "jobs" / key / name).read_bytes())
        for directory, prefix in ((evaluation / "jobs" / key, f"evaluation/jobs/{key}"),
                                   (controls / "evaluation" / key, f"controls/evaluation/{key}")):
            for name in ("record.json.gz", "complete.json"):
                bundle[f"{prefix}/{name}"] = packed((directory / name).read_bytes())
            record = read(bundle, prefix + "/record.json.gz")
            require(sha((directory / "predictions.npz").read_bytes()) == record["artifact_sha256"]["predictions.npz"], "Raw prediction checksum mismatch")
            with np.load(directory / "predictions.npz", allow_pickle=False) as raw:
                for name in SHARED:
                    array_key = f"{shared}__{name}"
                    if array_key in arrays:
                        require(np.array_equal(arrays[array_key], raw[name]), "Shared label/mask mismatch")
                    else:
                        arrays[array_key] = raw[name].copy()
                for row in record["records"]:
                    array_key = pred_key(job, row.get("kind", "original"), row["variant"], row["candidate_index"])
                    require(array_key not in arrays, "Duplicate compact prediction")
                    predictions = raw[row["prediction_key"]]
                    require(predictions.dtype.kind in "iu" and np.all((predictions >= 0) & (predictions < record["num_classes"]))
                            and record["num_classes"] <= 256, "Invalid raw prediction class range")
                    arrays[array_key] = predictions.astype(np.uint8)
    code_root = Path(__file__).parent
    source_names = {Path(__file__).name, "diagnostics_saved.py"}
    for name in ("evaluation/manifest.json", "controls/manifest.json"):
        source_names.update(read(bundle, name)["implementation_sha256"])
    require(all(Path(name).name == name for name in source_names), "Invalid implementation filename")
    sources = source_snapshot(code_root, source_names)
    saved_files = {name: (saved / name).read_bytes() for name in ("diagnostics.json.gz", "summary.json", "DIAGNOSTICS.md")}
    saved_detail = json.loads(gzip.decompress(saved_files["diagnostics.json.gz"]))
    require(saved_detail["script_sha256"] == sources["diagnostics_saved.py"]["sha256"], "Saved diagnostic implementation mismatch")
    require(saved_detail["source_sha256"] == {p.relative_to(original_publication).as_posix(): sha(p.read_bytes()) for p in original_publication.rglob("*") if p.is_file()}, "Saved diagnostic original source mismatch")
    return write_publication(output, unpack(bundle, "config.json"), bundle, arrays, sources, saved_files, frozen_selection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--frozen-selection", type=Path,
                        help="Committed selection JSON; required to publish, optional external byte anchor for --verify")
    for name in ("original-publication", "saved", "evaluation", "controls", "config", "output"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.verify:
        result = verify(args.verify, args.frozen_selection)
    else:
        require(all(getattr(args, n) is not None for n in ("original_publication", "saved", "evaluation", "controls", "config", "output", "frozen_selection")), "All publication input paths, including --frozen-selection, are required")
        result = publish(args.original_publication, args.saved, args.evaluation, args.controls, args.config, args.output, args.frozen_selection)
    print(json.dumps(result, sort_keys=True))
