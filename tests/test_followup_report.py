"""A complete synthetic follow-up verifies without Torch and resists re-signed edits."""
import copy
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from experiments.cora_wikics import summarize_followup as report

def saved_payload(bundle, sources):
    hashes = {name: item["sha256"] for name, item in report.read(bundle, "original/export_manifest.json")["files"].items()}
    hashes["export_manifest.json"] = report.sha(report.unpack(bundle, "original/export_manifest.json"))
    detail = {"script_sha256": sources["diagnostics_saved.py"]["sha256"], "source_sha256": hashes}
    return {"diagnostics.json.gz": gzip.compress(report.canonical(detail), mtime=0),
            "summary.json": b'{"fixture": true}\n', "DIAGNOSTICS.md": b"Synthetic saved-diagnostic payload.\n"}


def put(bundle, name, value):
    data = report.canonical(value)
    bundle[name] = report.packed(gzip.compress(data, mtime=0) if name.endswith(".gz") else data)


def candidate(index, variant, key, cap=False):
    return {"index": index, "learning_rate": [.001, .01, .1][index],
            "validation_loss": [1.0, .5, .8][index], "stopping_loss": [.8, .4, .7][index], "best_epoch": 10 if cap else 3,
            "epochs_run": 10 if cap else 5, "stopped_at_limit": cap, "best_epoch_at_limit": cap,
            "head_file": f"{variant}_{index}.pt", "history_file": f"{variant}_{index}.json.gz",
            "head_sha256": report.sha(f"{key}/{variant}/{index}".encode())}


def make_evidence(architectures=("gcn",)):
    bundle, arrays = {}, {}
    sources = {name: {"text": f"# {name}\n", "sha256": report.sha(f"# {name}\n".encode())}
               for name in ("followup_common.py", "evaluate_followup.py", "train_followup_controls.py", "summarize_followup.py", "diagnostics_saved.py")}
    oc = {"datasets": {"wikics": {"splits": [0, 1], "seeds": [1, 2]}}, "architectures": list(architectures),
          "head": {"lrs": [.001, .01, .1], "epochs": 10}}
    jobs = [{"dataset": "wikics", "architecture": arch, "split": sp, "seed": se} for arch in architectures for sp in [0, 1] for se in [1, 2]]
    old_source = {"model.py": {"text": "# training source\n", "sha256": report.sha(b"# training source\n")}}
    hashes = {name: value["sha256"] for name, value in old_source.items()}
    om = {"config": oc, "config_sha256": report.digest(oc), "planned_jobs": jobs, "runtime": {},
          "source": {"file_sha256": hashes, "source_sha256": report.digest(hashes)}}
    osel = {"config_sha256": report.digest(oc), "training_record_sha256": {}, "selections": {}}
    for arch in architectures:
        for variant in report.ORIGINAL:
            osel["selections"][f"wikics/{arch}/{variant}"] = {"selected_index": 1, "learning_rate": .01}
    old_records = {}
    for j, job in enumerate(jobs):
        key = report.job_key(job)
        old = {**job, "backbone_state_sha256": report.sha(key.encode()), "backbone_config": {"num_classes": 2}, "variants": {}, "artifact_sha256": {}}
        for variant in report.ORIGINAL:
            cs = [candidate(i, variant, key, j == 0 and variant == "full" and i == 0) for i in range(3)]
            old["variants"][variant] = {"candidates": cs, "initial_representation_state_sha256": report.sha((variant + "initial").encode()),
                                        "representation_state_sha256": report.sha((variant + "trained").encode())}
            for c in cs:
                old["artifact_sha256"][c["history_file"]] = report.sha(c["history_file"].encode())
                old["artifact_sha256"][c["head_file"]] = c["head_sha256"]
        old_records[key] = old
        put(bundle, f"original/training/{key}.json", old)
        osel["training_record_sha256"][key] = report.sha(report.unpack(bundle, f"original/training/{key}.json"))
    for name, value in (("config.json", oc), ("manifest.json", om), ("selection.json", osel),
                         ("export_manifest.json", {"format": "fixture-v2", "files": {"predictions.npz": {"sha256": "0" * 64}}}), ("source_snapshot.json.gz", old_source)):
        put(bundle, "original/" + name, value)
    original_results = {"config_sha256": report.digest(oc), "selection_sha256": report.sha(report.unpack(bundle, "original/selection.json")),
                        "records": [{**job, "variant": variant,
                                     "validation": {"accuracy": 1.0, "macro_f1": 1.0, "n_nodes": 2},
                                     "test": {"accuracy": 1.0, "macro_f1": 1.0, "n_nodes": 2}}
                                    for job in jobs for variant in ("joint", *report.ORIGINAL)]}
    put(bundle, "original/results.json.gz", original_results)
    config = {"source": {"git_commit": "frozen-original", "source_sha256": report.digest(hashes)},
              "evaluation": {"variants": list(report.ORIGINAL), "candidate_indices": [0, 1, 2]},
              "controls": {"variants": list(report.CONTROLS), "candidate_indices": [0, 1, 2],
                           "shuffle_seed_offset": 3000, "shuffle_split_multiplier": 10000, "shuffle_dataset_offsets": {"wikics": 1000000}},
              "budget_sensitivity": {"variants": list(report.BUDGET), "candidate_indices": [0, 1, 2], "head_epochs": 20, "expected_pairs": 1}}
    for name, field in (("config.json", "config_sha256"), ("manifest.json", "manifest_sha256"),
                        ("selection.json", "selection_sha256"), ("export_manifest.json", "publication_manifest_sha256")):
        config["source"][field] = report.sha(report.unpack(bundle, "original/" + name))
    config["source"]["results_sha256"] = report.sha(gzip.decompress(report.unpack(bundle, "original/results.json.gz")))
    put(bundle, "config.json", config)
    manifests = {}
    for kind in ("evaluation", "controls"):
        names = ("followup_common.py", "evaluate_followup.py") + (("train_followup_controls.py",) if kind == "controls" else ())
        manifests[kind] = {"kind": "saved_candidate_evaluation" if kind == "evaluation" else "controls_and_budget",
                           "followup_config_sha256": report.digest(config), "runtime": {},
                           "source": {k: v for k, v in config["source"].items() if k not in ("git_commit", "publication_manifest_sha256")},
                           "implementation_sha256": {name: sources[name]["sha256"] for name in names}}
        put(bundle, kind + "/manifest.json", manifests[kind])
    selection = {"manifest_sha256": report.digest(manifests["controls"]), "training_record_sha256": {}, "selections": {}}
    new_records = {}
    for job in jobs:
        key = report.job_key(job); old = old_records[key]
        new = {**job, "manifest_sha256": report.digest(manifests["controls"]), "followup_config_sha256": report.digest(config),
               "source_training_sha256": osel["training_record_sha256"][key], "backbone_state_sha256": old["backbone_state_sha256"],
               "controls": {}, "budget": {}, "artifact_sha256": {}}
        mapping = {"seed": job["seed"] + 3000 + 10000 * job["split"] + 1000000,
                   "train_node_indices": [0, 6, 7], "source_node_indices": [6, 0, 7], "fixed_points": 1,
                   "architecture_independent": True, "scope": "within training pool only"}
        mapping["mapping_sha256"] = report.digest(mapping)
        mapping_name = f"controls/jobs/{key}/shuffle_mapping.json.gz"
        put(bundle, mapping_name, mapping)
        new["shuffle"] = {k: v for k, v in mapping.items() if k not in ("train_node_indices", "source_node_indices")}
        new["artifact_sha256"]["shuffle_mapping.json.gz"] = report.sha(report.unpack(bundle, mapping_name))
        for variant in report.CONTROLS:
            candidate_key = f"{job['dataset']}-split{job['split']}-seed{job['seed']}" if variant == "teacher" else key
            new["controls"][variant] = {"candidates": [candidate(i, variant, candidate_key) for i in range(3)]}
        for variant in report.BUDGET:
            cs = []
            for i, orig in enumerate(old["variants"][variant]["candidates"]):
                affected = any(old["variants"][v]["candidates"][i]["stopped_at_limit"] for v in report.BUDGET)
                c = {**orig, "refit": affected}
                if affected:
                    c.update(head_sha256=report.sha((orig["head_sha256"] + "extended").encode()),
                             exact_history_prefix=True, original_best_state_verified=True,
                             original_head_sha256=orig["head_sha256"], original_history_sha256=old["artifact_sha256"][orig["history_file"]],
                             original_epochs_run=orig["epochs_run"], original_best_epoch=orig["best_epoch"])
                    if orig["stopped_at_limit"]:
                        c.update(epochs_run=20, best_epoch=20, stopped_at_limit=True, best_epoch_at_limit=True,
                                 stopping_loss=orig["stopping_loss"] - .01)
                cs.append(c)
            new["budget"][variant] = {"candidates": cs}
        new_records[key] = new
        for section in ("controls", "budget"):
            for variant, info in new[section].items():
                for c in info["candidates"]:
                    if section == "controls" or c["refit"]:
                        new["artifact_sha256"][c["head_file"]] = c["head_sha256"]
        put(bundle, f"controls/jobs/{key}/training.json", new)
        selection["training_record_sha256"][key] = report.sha(report.unpack(bundle, f"controls/jobs/{key}/training.json"))
    for arch in architectures:
        for variant in report.CONTROLS:
            selection["selections"][f"wikics/{arch}/{variant}"] = {"selected_index": 1, "learning_rate": .01,
                "candidates": [{"index": i, "learning_rate": rate, "mean_validation_loss": [1.0, .5, .8][i], "n_jobs": 4}
                               for i, rate in enumerate(oc["head"]["lrs"])]}
    put(bundle, "controls/selection.json", selection)
    controls_result_rows = []
    for job in jobs:
        key, shared = report.job_key(job), f"wikics-split{job['split']:02d}"
        labels = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.uint8)
        masks = {pool: np.isin(np.arange(8), nodes) for pool, nodes in {
            "train": [0, 6, 7], "stopping": [1], "val": [2, 3], "test": [4, 5], "nontrain": [1, 2, 3, 4, 5]}.items()}
        arrays.update({shared + "__labels": labels, shared + "__node_index": np.arange(8),
                       **{f"{shared}__{pool}_mask": mask for pool, mask in masks.items()}})
        for producer in ("evaluation", "controls"):
            rows = []
            families = (("original", report.ORIGINAL),) if producer == "evaluation" else (("control", report.CONTROLS), ("budget", report.BUDGET))
            for kind, variants in families:
                for variant in variants:
                    for i in range(3):
                        c = (old_records[key]["variants"] if kind == "original" else new_records[key]["controls" if kind == "control" else "budget"])[variant]["candidates"][i]
                        pred = labels.copy()
                        if variant in ("full", "shuffled_proxy", "shuffled_full") and i == 0:
                            pred[4] = 1
                        arrays[report.pred_key(job, kind, variant, i)] = pred
                        row = {"variant": variant, "candidate_index": i, "prediction_key": f"pred_{kind}_{variant}_{i}",
                               **{field: c[field] for field in ("learning_rate", "validation_loss", "head_sha256", "best_epoch", "epochs_run", "stopped_at_limit", "best_epoch_at_limit")},
                               "scores": {pool: report.score(pred, labels, mask, 2) for pool, mask in masks.items()}}
                        if kind == "original":row["selected_original"] = i == 1
                        else:row.update(kind=kind, selected_by_validation=i == 1, refit=c.get("refit"),
                                        teacher_required_at_inference=kind == "control" and variant == "teacher",
                                        architecture_independent_duplicate=kind == "control" and variant == "teacher")
                        rows.append(row)
            payload = {"job": job, "num_classes": 2, "run_identity_sha256": report.digest(manifests[producer]),
                       "training_record_sha256": (osel if producer == "evaluation" else selection)["training_record_sha256"][key],
                       "backbone_state_sha256": old_records[key]["backbone_state_sha256"], "records": rows}
            if producer == "controls":
                payload["selection_sha256"] = report.digest(selection)
                controls_result_rows.extend({**job, **row} for row in rows)
            else:
                stats = {pool: {"n_nodes": int(mask.sum()), "mse_sum_features": .5, "cosine_mean": .7,
                               "feature_norm_mean": 1.2, "feature_norm_sd": .1,
                               "feature_variance_mean": .2, "teacher_variance_mean": .3,
                               "kl_graph_to_teacher": .4} for pool, mask in masks.items()}
                payload["alignment"] = {"train_mean": stats, **{v: {"trained": stats, "initial": stats,
                    "initial_state_sha256": old_records[key]["variants"][v]["initial_representation_state_sha256"],
                    "trained_state_sha256": old_records[key]["variants"][v]["representation_state_sha256"]} for v in ("proxy", "purifier", "full")}}
            prefix = f"evaluation/jobs/{key}" if producer == "evaluation" else f"controls/evaluation/{key}"
            put(bundle, prefix + "/record.json.gz", payload)
            put(bundle, prefix + "/complete.json", {"job": job, "run_identity_sha256": payload["run_identity_sha256"],
                "record_sha256": report.sha(report.unpack(bundle, prefix + "/record.json.gz"))})
    put(bundle, "controls/results.json", {"records": controls_result_rows, "n_jobs": len(jobs), "n_model_results": len(controls_result_rows),
        "selection_sha256": report.sha(report.unpack(bundle, "controls/selection.json")), "manifest_sha256": report.digest(manifests["controls"])})
    content = {"source_npz_sha256": "0" * 64, "shared": {}, "selected_predictions": {}}
    for job in jobs:
        key, shared = report.job_key(job), f"wikics-split{job['split']:02d}"
        for name in ("labels", "node_index", "train_mask", "stopping_mask", "val_mask", "test_mask"):
            content["shared"][f"{shared}__{name}"] = report.array_digest(arrays[f"{shared}__{name}"])
        for variant in report.ORIGINAL:
            content["selected_predictions"][f"{key}-{variant}"] = report.array_digest(arrays[report.pred_key(job, "original", variant, 1)])
    put(bundle, "original/compact_content.json", content)
    return bundle, arrays, sources


@pytest.fixture
def evidence():
    return make_evidence()


@pytest.fixture
def two_architecture_evidence():
    return make_evidence(("gcn", "sage"))


def resign(path):
    manifest = json.loads((path / "publication_manifest.json").read_bytes())
    manifest["files"] = report._file_inventory(path)
    manifest["manifest_sha256"] = report.digest({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    (path / "publication_manifest.json").write_bytes(report.canonical(manifest))


def refresh_control_links(bundle):
    """Re-sign every control link after a coherent evidence edit."""
    selection = report.read(bundle, "controls/selection.json")
    jobs = report.read(bundle, "original/manifest.json")["planned_jobs"]
    for job in jobs:
        key = report.job_key(job)
        selection["training_record_sha256"][key] = report.sha(report.unpack(bundle, f"controls/jobs/{key}/training.json"))
    put(bundle, "controls/selection.json", selection)
    rows = []
    for job in jobs:
        key = report.job_key(job)
        training = report.read(bundle, f"controls/jobs/{key}/training.json")
        prefix = f"controls/evaluation/{key}"
        payload = report.read(bundle, prefix + "/record.json.gz")
        payload.update(selection_sha256=report.digest(selection), training_record_sha256=selection["training_record_sha256"][key])
        for row in payload["records"]:
            if row["kind"] == "control":
                row["validation_loss"] = training["controls"][row["variant"]]["candidates"][row["candidate_index"]]["validation_loss"]
                choice = selection["selections"][f"{job['dataset']}/{job['architecture']}/{row['variant']}"]["selected_index"]
                row["selected_by_validation"] = row["candidate_index"] == choice
        put(bundle, prefix + "/record.json.gz", payload)
        receipt = report.read(bundle, prefix + "/complete.json")
        receipt["record_sha256"] = report.sha(report.unpack(bundle, prefix + "/record.json.gz"))
        put(bundle, prefix + "/complete.json", receipt)
        rows.extend({**job, **row} for row in payload["records"])
    result = report.read(bundle, "controls/results.json")
    result.update(records=rows, selection_sha256=report.sha(report.unpack(bundle, "controls/selection.json")))
    put(bundle, "controls/results.json", result)


def update_evaluation_payload(bundle, prefix, payload):
    put(bundle, prefix + "/record.json.gz", payload)
    receipt = report.read(bundle, prefix + "/complete.json")
    receipt["record_sha256"] = report.sha(report.unpack(bundle, prefix + "/record.json.gz"))
    put(bundle, prefix + "/complete.json", receipt)


def change_candidate_and_links(bundle, section, variant, index, updates):
    """Model a producer inconsistency before freezing its self-consistent selection."""
    key = "wikics-gcn-split00-seed1"
    name = f"controls/jobs/{key}/training.json"
    training = report.read(bundle, name)
    item = training[section][variant]["candidates"][index]
    item.update(updates)
    training["artifact_sha256"][item["head_file"]] = item["head_sha256"]
    put(bundle, name, training)
    selection = report.read(bundle, "controls/selection.json")
    if section == "controls":
        choice = selection["selections"][f"wikics/gcn/{variant}"]
        group = [report.read(bundle, f"controls/jobs/{job}/training.json")["controls"][variant]["candidates"]
                 for job in selection["training_record_sha256"] if "-gcn-" in job]
        for i, candidate in enumerate(choice["candidates"]):
            candidate["mean_validation_loss"] = float(np.mean([row[i]["validation_loss"] for row in group]))
        chosen = min(choice["candidates"], key=lambda c: (c["mean_validation_loss"], c["learning_rate"]))
        choice.update(selected_index=chosen["index"], learning_rate=chosen["learning_rate"])
        put(bundle, "controls/selection.json", selection)
    prefix = f"controls/evaluation/{key}"
    payload = report.read(bundle, prefix + "/record.json.gz")
    row = next(r for r in payload["records"] if (r["kind"], r["variant"], r["candidate_index"])
               == ("control" if section == "controls" else "budget", variant, index))
    for field in ("validation_loss", "best_epoch", "epochs_run", "stopped_at_limit", "best_epoch_at_limit", "head_sha256", "learning_rate"):
        row[field] = item[field]
    update_evaluation_payload(bundle, prefix, payload)
    refresh_control_links(bundle)


@pytest.mark.parametrize("section,variant,index,updates,error", [
    ("budget", "full", 1, {"validation_loss": .6}, "Unchanged budget candidate mismatch"),
    ("budget", "full", 1, {"epochs_run": 6}, "Unchanged budget candidate mismatch"),
    ("budget", "full", 1, {"best_epoch": 4}, "Unchanged budget candidate mismatch"),
    ("controls", "teacher", 0, {"head_sha256": "9" * 64}, "Cross-architecture teacher metadata mismatch"),
    ("controls", "teacher", 0, {"validation_loss": 1.1}, "Cross-architecture teacher metadata mismatch"),
    ("budget", "full", 0, {"epochs_run": 9, "best_epoch": 9, "stopped_at_limit": False, "best_epoch_at_limit": False},
     "Budget replay epoch or stopping-loss mismatch"),
    ("budget", "full", 0, {"best_epoch": 9, "best_epoch_at_limit": False}, "Budget replay epoch or stopping-loss mismatch"),
    ("budget", "full", 0, {"stopping_loss": .9}, "Budget replay epoch or stopping-loss mismatch"),
    ("budget", "purifier", 0, {"validation_loss": 1.1}, "Uncapped budget partner metadata mismatch"),
    ("budget", "purifier", 0, {"epochs_run": 6}, "Uncapped budget partner metadata mismatch"),
])
def test_budget_and_teacher_metadata_relationships(two_architecture_evidence, tmp_path, monkeypatch,
                                                  section, variant, index, updates, error):
    bundle, arrays, sources = two_architecture_evidence
    change_candidate_and_links(bundle, section, variant, index, updates)
    frozen = tmp_path / "frozen.json"
    frozen.write_bytes(report.unpack(bundle, "controls/selection.json"))
    output = tmp_path / "publication"
    with pytest.raises(ValueError, match=error):
        report.write_publication(output, report.unpack(bundle, "config.json"), bundle, arrays, sources, saved_payload(bundle, sources), frozen)
    assert not output.exists()
    original_require = report.require
    monkeypatch.setattr(report, "require", lambda value, message: None if message == error else original_require(value, message))
    assert report.write_publication(output, report.unpack(bundle, "config.json"), bundle, arrays, sources,
                                    saved_payload(bundle, sources), frozen)["selection_verification"] == "external_bytes"


def test_refit_can_have_worse_validation_with_better_stopping_loss(evidence, tmp_path):
    bundle, arrays, sources = evidence
    change_candidate_and_links(bundle, "budget", "full", 0, {"validation_loss": 1.2})
    frozen = tmp_path / "frozen.json"
    frozen.write_bytes(report.unpack(bundle, "controls/selection.json"))
    assert report.write_publication(tmp_path / "publication", report.unpack(bundle, "config.json"), bundle, arrays,
                                    sources, saved_payload(bundle, sources), frozen)["status"] == "passed"


@pytest.mark.parametrize("field", ["row", "candidate", "both"])
@pytest.mark.parametrize("index,refit", [(0, True), (1, False)])
def test_resigned_integer_refit_flags_rejected(evidence, tmp_path, monkeypatch, field, index, refit):
    bundle, arrays, sources = evidence
    key = "wikics-gcn-split00-seed1"
    if field in ("candidate", "both"):
        training_name = f"controls/jobs/{key}/training.json"
        training = report.read(bundle, training_name)
        training["budget"]["full"]["candidates"][index]["refit"] = int(refit)
        put(bundle, training_name, training)
        refresh_control_links(bundle)
    if field in ("row", "both"):
        prefix = f"controls/evaluation/{key}"
        payload = report.read(bundle, prefix + "/record.json.gz")
        row = next(r for r in payload["records"] if (r["kind"], r["variant"], r["candidate_index"]) == ("budget", "full", index))
        row["refit"] = int(refit)
        update_evaluation_payload(bundle, prefix, payload)
        refresh_control_links(bundle)
    frozen = tmp_path / "frozen.json"
    frozen.write_bytes(report.unpack(bundle, "controls/selection.json"))
    output = tmp_path / "publication"
    with pytest.raises(ValueError, match="Budget refit fields must be booleans"):
        report.write_publication(output, report.unpack(bundle, "config.json"), bundle, arrays, sources, saved_payload(bundle, sources), frozen)
    original_require = report.require
    monkeypatch.setattr(report, "require", lambda value, message: None if message == "Budget refit fields must be booleans" else original_require(value, message))
    assert report.write_publication(output, report.unpack(bundle, "config.json"), bundle, arrays, sources,
                                    saved_payload(bundle, sources), frozen)["selection_verification"] == "external_bytes"
    if refit and field in ("row", "both"):
        summary = json.loads(gzip.decompress((output / "summary.json.gz").read_bytes()))
        assert summary["exact_prefix_refits_reported"] == 2
        assert summary["groups"]["wikics/gcn"]["caps"]["budget/full"]["by_rate"]["0.001"]["refits"] == 0


def test_source_snapshot_preserves_crlf_bytes(evidence, tmp_path):
    bundle, arrays, sources = evidence
    for name, item in sources.items():
        (tmp_path / name).write_bytes(item["text"].encode())
    raw = b"# Reporter with CRLF\r\n# Non-ASCII: caf\xc3\xa9\r\n"
    (tmp_path / "summarize_followup.py").write_bytes(raw)
    snapshot = report.source_snapshot(tmp_path, sources)
    assert snapshot["summarize_followup.py"]["text"].encode("utf-8") == raw
    assert snapshot["summarize_followup.py"]["sha256"] == report.sha(raw)
    report.audit(bundle, arrays, snapshot)
    # The prior read_text/read_bytes combination produces inconsistent identities.
    snapshot["summarize_followup.py"]["text"] = (tmp_path / "summarize_followup.py").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="Follow-up source snapshot checksum mismatch"):
        report.audit(bundle, arrays, snapshot)


def rewrite_derived(output, bundle, arrays, sources, summary):
    for name, value in (("evidence.json.gz", bundle), ("source_snapshot.json.gz", sources), ("summary.json.gz", summary)):
        (output / name).write_bytes(gzip.compress(report.canonical(value), mtime=0))
    np.savez_compressed(output / "predictions.npz", **arrays)
    (output / "RESULTS.md").write_text(report.report_markdown(summary), encoding="utf-8")
    resign(output)


@pytest.mark.parametrize("kind,variant,index,node,error", [
    ("control", "teacher", 0, 4, "Cross-architecture teacher prediction mismatch"),
    ("budget", "full", 1, 0, "Reused budget prediction mismatch"),
    ("budget", "purifier", 0, 0, "Uncapped budget partner prediction mismatch")])
def test_resigned_prediction_relationships_with_external_anchor(two_architecture_evidence, tmp_path, monkeypatch,
                                                               kind, variant, index, node, error):
    bundle, arrays, sources = two_architecture_evidence
    oc, config, flat, alignment, refits = report.audit(bundle, arrays, sources)
    frozen = tmp_path / "frozen.json"
    frozen.write_bytes(report.unpack(bundle, "controls/selection.json"))
    output = tmp_path / "publication"
    report.write_publication(output, report.unpack(bundle, "config.json"), bundle, arrays, sources, saved_payload(bundle, sources), frozen)
    bundle = json.loads(gzip.decompress((output / "evidence.json.gz").read_bytes()))
    job = {"dataset": "wikics", "architecture": "gcn", "split": 0, "seed": 1}
    key, shared = report.job_key(job), "wikics-split00"
    name = report.pred_key(job, kind, variant, index)
    arrays[name][node] = 1 - arrays[name][node]
    prefix = f"controls/evaluation/{key}"
    payload = report.read(bundle, prefix + "/record.json.gz")
    row = next(row for row in payload["records"] if (row["kind"], row["variant"], row["candidate_index"]) == (kind, variant, index))
    row["scores"] = {pool: report.score(arrays[name], arrays[shared + "__labels"], arrays[f"{shared}__{pool}_mask"], 2) for pool in report.POOLS}
    flat[key, kind, variant, index] = {**job, **row}
    update_evaluation_payload(bundle, prefix, payload)
    refresh_control_links(bundle)
    summary = report.summarize(oc, config, flat, alignment, refits, sources)
    rewrite_derived(output, bundle, arrays, sources, summary)
    assert report.unpack(bundle, "controls/selection.json") == frozen.read_bytes()
    with pytest.raises(ValueError, match=error):
        report.verify(output, frozen)
    original_require = report.require
    monkeypatch.setattr(report, "require", lambda value, message: None if message == error else original_require(value, message))
    assert report.verify(output, frozen)["selection_verification"] == "external_bytes"


@pytest.mark.parametrize("missing", ["summarize_followup.py", "diagnostics_saved.py"])
def test_resigned_missing_required_source_rejected(evidence, tmp_path, missing):
    bundle, arrays, sources = evidence
    oc, config, flat, alignment, refits = report.audit(bundle, arrays, sources)
    frozen = tmp_path / "frozen.json"
    frozen.write_bytes(report.unpack(bundle, "controls/selection.json"))
    saved = saved_payload(bundle, sources)
    output = tmp_path / "publication"
    report.write_publication(output, report.unpack(bundle, "config.json"), bundle, arrays, sources, saved, frozen)
    bundle = json.loads(gzip.decompress((output / "evidence.json.gz").read_bytes()))
    del sources[missing]
    summary = report.summarize(oc, config, flat, alignment, refits, sources)
    rewrite_derived(output, bundle, arrays, sources, summary)
    with pytest.raises(ValueError, match="Follow-up source snapshot grid mismatch"):
        report.verify(output, frozen)
    with pytest.raises(ValueError, match="Follow-up source snapshot grid mismatch"):
        report.write_publication(tmp_path / "refused", report.unpack(bundle, "config.json"), bundle, arrays, sources, saved, frozen)


@pytest.mark.parametrize("field,error", [("script_sha256", "Saved diagnostic implementation mismatch"),
                                         ("source_sha256", "Saved diagnostic original source mismatch")])
def test_resigned_saved_provenance_checked_in_verify_and_publish(evidence, tmp_path, field, error):
    bundle, arrays, sources = evidence
    frozen = tmp_path / "frozen.json"
    frozen.write_bytes(report.unpack(bundle, "controls/selection.json"))
    saved = saved_payload(bundle, sources)
    output = tmp_path / "publication"
    report.write_publication(output, report.unpack(bundle, "config.json"), bundle, arrays, sources, saved, frozen)
    bundle = json.loads(gzip.decompress((output / "evidence.json.gz").read_bytes()))
    detail = json.loads(gzip.decompress(saved["diagnostics.json.gz"]))
    detail[field] = "0" * 64 if field == "script_sha256" else {}
    saved["diagnostics.json.gz"] = gzip.compress(report.canonical(detail), mtime=0)
    (output / "saved/diagnostics.json.gz").write_bytes(saved["diagnostics.json.gz"])
    put(bundle, "saved_hashes.json", {name: report.sha(data) for name, data in saved.items()})
    (output / "evidence.json.gz").write_bytes(gzip.compress(report.canonical(bundle), mtime=0))
    resign(output)
    with pytest.raises(ValueError, match=error):
        report.verify(output, frozen)
    with pytest.raises(ValueError, match=error):
        report.write_publication(tmp_path / "refused", report.unpack(bundle, "config.json"), bundle, arrays, sources, saved, frozen)
    assert not (tmp_path / "refused").exists()


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_resigned_alignment_field_grid_rejected(evidence, tmp_path, change):
    bundle, arrays, sources = evidence
    oc, config, flat, alignment, refits = report.audit(bundle, arrays, sources)
    frozen = tmp_path / "frozen.json"
    frozen.write_bytes(report.unpack(bundle, "controls/selection.json"))
    output = tmp_path / "publication"
    report.write_publication(output, report.unpack(bundle, "config.json"), bundle, arrays, sources, saved_payload(bundle, sources), frozen)
    bundle = json.loads(gzip.decompress((output / "evidence.json.gz").read_bytes()))
    for key in alignment:
        prefix = f"evaluation/jobs/{key}"
        payload = report.read(bundle, prefix + "/record.json.gz")
        for variant, values in payload["alignment"].items():
            for pools in ([values] if variant == "train_mean" else [values["initial"], values["trained"]]):
                for stats in pools.values():
                    if change == "missing":
                        del stats["kl_graph_to_teacher"]
                    else:
                        stats["unrecorded_metric"] = .2
        alignment[key]["values"] = payload["alignment"]
        update_evaluation_payload(bundle, prefix, payload)
    summary = report.summarize(oc, config, flat, alignment, refits, sources)
    rewrite_derived(output, bundle, arrays, sources, summary)
    with pytest.raises(ValueError, match="Alignment statistic field grid mismatch"):
        report.verify(output, frozen)


def test_report_renders_from_serialized_summary(evidence, tmp_path):
    bundle, arrays, sources = evidence
    output = tmp_path / "publication"
    report.write_publication(output, report.unpack(bundle, "config.json"), bundle, arrays, sources, saved_payload(bundle, sources))
    summary = json.loads(gzip.decompress((output / "summary.json.gz").read_bytes()))
    assert report.report_markdown(summary) == (output / "RESULTS.md").read_text(encoding="utf-8")


def test_report_orders_groups_and_numeric_rate_columns(evidence):
    bundle, arrays, sources = evidence
    summary = report.summarize(*report.audit(bundle, arrays, sources), sources)
    summary["groups"]["cora/gcn"] = copy.deepcopy(summary["groups"]["wikics/gcn"])
    rates = ("5e-05", "0.002", "0.01")
    for group in summary["groups"].values():
        blocks = list(group["rates"].values())
        group["rates"] = {rates[i]: blocks[i] for i in (1, 2, 0)}
        for values in group["caps"].values():
            values["by_rate"] = {rates[i]: {"reached": i + 1, "n_jobs": 4, "best_at_limit": 0}
                                 for i in (2, 0, 1)}
    rendered = report.report_markdown(summary)
    assert report.report_markdown(json.loads(report.canonical(summary))) == rendered
    rows = [line for line in rendered.splitlines() if line.startswith("| cora/") or line.startswith("| wikics/")]
    assert rows[0].startswith("| cora/gcn | 5e-05 | full_minus_probe |")
    assert "| Group | Pipeline | 5e-05 | 0.002 | 0.01 |" in rendered
    assert "| cora/gcn | original/probe | 1/4 (0 best) | 2/4 (0 best) | 3/4 (0 best) |" in rendered


@pytest.mark.parametrize("change", ["whitespace", "coherent_choice"])
def test_external_frozen_selection_rejects_self_consistent_replacement(evidence, tmp_path, change):
    bundle, arrays, sources = evidence
    frozen = tmp_path / "frozen-selection.json"
    frozen.write_bytes(report.unpack(bundle, "controls/selection.json"))
    output = tmp_path / "publication"
    status = report.write_publication(output, report.unpack(bundle, "config.json"), bundle, arrays, sources, saved_payload(bundle, sources), frozen)
    assert status["selection_verification"] == "external_bytes"
    selection = report.read(bundle, "controls/selection.json")
    if change == "coherent_choice":
        for key in selection["training_record_sha256"]:
            name = f"controls/jobs/{key}/training.json"
            training = report.read(bundle, name)
            training["controls"]["teacher"]["candidates"][0]["validation_loss"] = .1
            put(bundle, name, training)
        choice = selection["selections"]["wikics/gcn/teacher"]
        choice.update(selected_index=0, learning_rate=.001)
        choice["candidates"][0]["mean_validation_loss"] = .1
        put(bundle, "controls/selection.json", selection)
        refresh_control_links(bundle)
    else:
        bundle["controls/selection.json"] = report.packed(json.dumps(selection, indent=2).encode() + b"\n")
        result = report.read(bundle, "controls/results.json")
        result["selection_sha256"] = report.sha(report.unpack(bundle, "controls/selection.json"))
        put(bundle, "controls/results.json", result)
    derived = report.summarize(*report.audit(bundle, arrays, sources), sources)
    for name, value in (("evidence.json.gz", bundle), ("summary.json.gz", derived)):
        if name == "evidence.json.gz":
            value = {**value, "saved_hashes.json": report.packed(report.canonical({n: report.sha(b) for n, b in saved_payload(bundle, sources).items()}))}
        (output / name).write_bytes(gzip.compress(report.canonical(value), mtime=0))
    (output / "RESULTS.md").write_text(report.report_markdown(derived), encoding="utf-8")
    resign(output)
    assert report.verify(output)["selection_verification"] == "internal_only"
    with pytest.raises(ValueError, match="External frozen selection bytes mismatch"):
        report.verify(output, frozen)
    with pytest.raises(ValueError, match="External frozen selection bytes mismatch"):
        report.write_publication(tmp_path / "refused", report.unpack(bundle, "config.json"), bundle, arrays, sources, saved_payload(bundle, sources), frozen)
    assert not (tmp_path / "refused").exists()


@pytest.mark.parametrize("change,error", [("artifact", "Shuffle artifact checksum"), ("digest", "Shuffle mapping checksum"),
                                           ("pool", "exactly the training pool"), ("fixed_points", "fixed-point"),
                                           ("missing", "Malformed follow-up evidence")])
def test_resigned_shuffle_evidence_rejected(evidence, tmp_path, change, error):
    bundle, arrays, sources = evidence
    output = tmp_path / "publication"
    report.write_publication(output, report.unpack(bundle, "config.json"), bundle, arrays, sources, saved_payload(bundle, sources))
    bundle = json.loads(gzip.decompress((output / "evidence.json.gz").read_bytes()))
    key = "wikics-gcn-split00-seed1"
    name = f"controls/jobs/{key}/shuffle_mapping.json.gz"
    mapping = report.read(bundle, name)
    mapping["source_node_indices"] = [6, 0, 1] if change == "pool" else [6, 0, 7]
    mapping["fixed_points"] = 0 if change in ("fixed_points", "digest", "artifact") else 1
    if change != "digest":
        mapping["mapping_sha256"] = report.digest({k: v for k, v in mapping.items() if k != "mapping_sha256"})
    put(bundle, name, mapping)
    if change != "artifact":
        training_name = f"controls/jobs/{key}/training.json"
        training = report.read(bundle, training_name)
        training["artifact_sha256"]["shuffle_mapping.json.gz"] = report.sha(report.unpack(bundle, name))
        training["shuffle"] = {k: v for k, v in mapping.items() if k not in ("train_node_indices", "source_node_indices")}
        put(bundle, training_name, training)
        refresh_control_links(bundle)
    if change == "missing":
        del bundle[name]
    (output / "evidence.json.gz").write_bytes(gzip.compress(report.canonical(bundle), mtime=0))
    resign(output)
    with pytest.raises(ValueError, match=error):
        report.verify(output)


def test_shuffle_maps_match_across_architectures_and_allow_fixed_points(evidence):
    bundle, arrays, _ = evidence
    key = "wikics-gcn-split00-seed1"
    training = report.read(bundle, f"controls/jobs/{key}/training.json")
    settings = report.read(bundle, "config.json")["controls"]
    job = {k: training[k] for k in ("dataset", "architecture", "split", "seed")}
    mask = arrays["wikics-split00__train_mask"]
    shared = {}
    report._check_shuffle(bundle, key, job, mask, training, settings, shared)
    sage = {**job, "architecture": "sage"}
    sage_key = report.job_key(sage)
    name = f"controls/jobs/{sage_key}/shuffle_mapping.json.gz"
    bundle[name] = bundle[f"controls/jobs/{key}/shuffle_mapping.json.gz"]
    report._check_shuffle(bundle, sage_key, sage, mask, training, settings, shared)
    mapping = report.read(bundle, name)
    mapping["source_node_indices"] = [0, 7, 6]  # Valid pool and fixed-point count, different map.
    mapping["mapping_sha256"] = report.digest({k: v for k, v in mapping.items() if k != "mapping_sha256"})
    put(bundle, name, mapping)
    changed = copy.deepcopy(training)
    changed["shuffle"] = {k: v for k, v in mapping.items() if k not in ("train_node_indices", "source_node_indices")}
    changed["artifact_sha256"]["shuffle_mapping.json.gz"] = report.sha(report.unpack(bundle, name))
    with pytest.raises(ValueError, match="Cross-architecture shuffle mapping"):
        report._check_shuffle(bundle, sage_key, sage, mask, changed, settings, shared)


def test_added_contrast_caps_and_alignment_tables(evidence):
    bundle, arrays, sources = evidence
    summary = report.summarize(*report.audit(bundle, arrays, sources), sources)
    group = summary["groups"]["wikics/gcn"]
    contrast = group["rates"]["0.001"]["shuffled_full_minus_true_no_kl"]["test"]
    assert contrast["accuracy_pp"]["per_seed"] == {"1": -50, "2": -50}
    assert contrast["macro_f1"]["seed_means"]["mean"] == pytest.approx(-2 / 3)
    assert group["caps"]["budget/full"]["by_rate"]["0.001"] == {"n_jobs": 4, "reached": 1, "best_at_limit": 1, "refits": 1}
    assert group["caps"]["control/teacher"]["by_rate"]["0.01"]["reached"] == 0
    text = report.report_markdown(summary)
    assert "Without shuffled no-KL" in text
    assert "| wikics/gcn | train_mean/baseline | train | 0.50000 | 0.70000 | 1.20000 | 0.10000 | 0.20000 | 0.30000 |" in text
    assert "| wikics/gcn | full/trained | nontrain |" in text


def test_publication_cli_requires_external_selection(tmp_path):
    result = subprocess.run([sys.executable, "-I", str(Path(report.__file__).resolve()),
                             *[value for flag in ("original-publication", "saved", "evaluation", "controls", "config", "output")
                               for value in ("--" + flag, str(tmp_path / flag))]], capture_output=True, text=True)
    assert result.returncode != 0 and "including --frozen-selection" in result.stderr


def test_complete_publication_is_deterministic_and_isolated_without_torch(evidence, tmp_path):
    bundle, arrays, sources = evidence
    for name in ("one", "two"):
        status = report.write_publication(tmp_path / name, report.unpack(bundle, "config.json"), bundle, arrays, sources, saved_payload(bundle, sources))
        assert status["counts"] == {"original": 48, "control": 48, "budget": 24}
        assert status["exact_prefix_refits_reported"] == 2
    contents = lambda p: {x.relative_to(p): x.read_bytes() for x in p.rglob("*") if x.is_file()}
    assert contents(tmp_path / "one") == contents(tmp_path / "two")
    frozen = tmp_path / "frozen-selection.json"
    frozen.write_bytes(report.unpack(bundle, "controls/selection.json"))
    code = "import runpy,sys;sys.argv=[sys.argv[1],'--verify',sys.argv[2],'--frozen-selection',sys.argv[3]];runpy.run_path(sys.argv[0],run_name='__main__');assert not any(k=='torch' or k.startswith('torch.') for k in sys.modules)"
    result = subprocess.run([sys.executable, "-I", "-c", code, str(Path(report.__file__).resolve()), str(tmp_path / "one"), str(frozen)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["selection_verification"] == "external_bytes"


@pytest.mark.parametrize("kind", ["summary", "report", "predictions", "source", "missing_candidate", "saved", "missing_file"])
def test_resigned_publication_rejects_semantic_tampering(evidence, tmp_path, kind):
    bundle, arrays, sources = evidence
    output = tmp_path / "publication"
    report.write_publication(output, report.unpack(bundle, "config.json"), bundle, arrays, sources, saved_payload(bundle, sources))
    if kind == "summary":
        data = json.loads(gzip.decompress((output / "summary.json.gz").read_bytes()))
        data["counts"]["original"] -= 1
        (output / "summary.json.gz").write_bytes(gzip.compress(report.canonical(data), mtime=0))
    elif kind == "report":
        (output / "RESULTS.md").write_text("Unrelated claims", encoding="utf-8")
    elif kind == "predictions":
        arrays["wikics-gcn-split00-seed1__original__probe__0"][4] = 1
        np.savez_compressed(output / "predictions.npz", **arrays)
    elif kind == "source":
        sources["evaluate_followup.py"]["text"] += "# Changed implementation\n"
        sources["evaluate_followup.py"]["sha256"] = report.sha(sources["evaluate_followup.py"]["text"].encode())
        (output / "source_snapshot.json.gz").write_bytes(gzip.compress(report.canonical(sources), mtime=0))
    elif kind == "saved":
        (output / "saved" / "DIAGNOSTICS.md").write_text("Changed saved claims", encoding="utf-8")
    elif kind == "missing_file":
        (output / "saved" / "DIAGNOSTICS.md").unlink()
    else:
        bundle = json.loads(gzip.decompress((output / "evidence.json.gz").read_bytes()))
        prefix = "evaluation/jobs/wikics-gcn-split00-seed1"
        data = report.read(bundle, prefix + "/record.json.gz");data["records"].pop()
        put(bundle, prefix + "/record.json.gz", data)
        receipt = report.read(bundle, prefix + "/complete.json")
        receipt["record_sha256"] = report.sha(report.unpack(bundle, prefix + "/record.json.gz"))
        put(bundle, prefix + "/complete.json", receipt)
        (output / "evidence.json.gz").write_bytes(gzip.compress(report.canonical(bundle), mtime=0))
    resign(output)
    with pytest.raises(ValueError, match={"summary": "summary", "report": "report", "predictions": "score", "source": "implementation",
                                         "missing_candidate": "candidate grid", "saved": "Saved diagnostic hash", "missing_file": "required-file grid"}[kind]):
        report.verify(output)


def test_coherent_wrong_selection_fails_at_validation_choice(evidence):
    bundle, arrays, sources = evidence
    selection = report.read(bundle, "controls/selection.json")
    selection["selections"]["wikics/gcn/shuffled_proxy"].update(selected_index=0, learning_rate=.001)
    put(bundle, "controls/selection.json", selection)
    with pytest.raises(ValueError, match="Validation-selected control index"):
        report.audit(bundle, arrays, sources)


def test_missing_prefix_proof_rejected_after_training_hashes_refresh(evidence):
    bundle, arrays, sources = evidence
    name = "controls/jobs/wikics-gcn-split00-seed1/training.json"
    training = report.read(bundle, name)
    training["budget"]["full"]["candidates"][0]["exact_history_prefix"] = False
    put(bundle, name, training)
    selection = report.read(bundle, "controls/selection.json")
    selection["training_record_sha256"]["wikics-gcn-split00-seed1"] = report.sha(report.unpack(bundle, name))
    put(bundle, "controls/selection.json", selection)
    for seed in [1, 2]:
        for split in [0, 1]:
            prefix = f"controls/evaluation/wikics-gcn-split{split:02d}-seed{seed}"
            record = report.read(bundle, prefix + "/record.json.gz")
            record["selection_sha256"] = report.digest(selection)
            record["training_record_sha256"] = selection["training_record_sha256"][report.job_key(record["job"])]
            put(bundle, prefix + "/record.json.gz", record)
            receipt = report.read(bundle, prefix + "/complete.json")
            receipt["record_sha256"] = report.sha(report.unpack(bundle, prefix + "/record.json.gz"))
            put(bundle, prefix + "/complete.json", receipt)
    with pytest.raises(ValueError, match="Budget prefix identity"):
        report.audit(bundle, arrays, sources)


def test_original_selected_vectors_link_all_nodes_not_only_test_scores(evidence):
    bundle, arrays, sources = evidence
    key = "wikics-gcn-split00-seed1__original__probe__1"
    arrays[key][0] = 1  # Test and validation scores remain unchanged.
    with pytest.raises(ValueError, match="Original selected prediction content"):
        report.audit(bundle, arrays, sources)


def test_resigned_class_count_change_rejected_with_consistent_scores(evidence, tmp_path, monkeypatch):
    bundle, arrays, sources = evidence
    oc, config, flat, alignment, refits = report.audit(bundle, arrays, sources)
    output = tmp_path / "publication"
    report.write_publication(output, report.unpack(bundle, "config.json"), bundle, arrays, sources, saved_payload(bundle, sources))
    bundle = json.loads(gzip.decompress((output / "evidence.json.gz").read_bytes()))
    prefix = "controls/evaluation/wikics-gcn-split00-seed1"
    payload = report.read(bundle, prefix + "/record.json.gz")
    payload["num_classes"] = 3  # Invent one absent class, which reduces macro-F1.
    job, shared = payload["job"], "wikics-split00"
    replacements = {}
    for row in payload["records"]:
        predictions = arrays[report.pred_key(job, row["kind"], row["variant"], row["candidate_index"])]
        row["scores"] = {pool: report.score(predictions, arrays[shared + "__labels"],
                                            arrays[f"{shared}__{pool}_mask"], 3) for pool in report.POOLS}
        identity = (report.job_key(job), row["kind"], row["variant"], row["candidate_index"])
        flat[identity] = replacements[identity] = {**job, **row}
    put(bundle, prefix + "/record.json.gz", payload)
    receipt = report.read(bundle, prefix + "/complete.json")
    receipt["record_sha256"] = report.sha(report.unpack(bundle, prefix + "/record.json.gz"))
    put(bundle, prefix + "/complete.json", receipt)
    result = report.read(bundle, "controls/results.json")
    result["records"] = [replacements.get((report.job_key(row), row["kind"], row["variant"], row["candidate_index"]), row)
                         for row in result["records"]]
    put(bundle, "controls/results.json", result)
    summary = report.summarize(oc, config, flat, alignment, refits, sources)
    for name, value in (("evidence.json.gz", bundle), ("summary.json.gz", summary)):
        (output / name).write_bytes(gzip.compress(report.canonical(value), mtime=0))
    (output / "RESULTS.md").write_text(report.report_markdown(summary), encoding="utf-8")
    resign(output)
    with pytest.raises(ValueError, match="Original class-count mismatch"):
        report.verify(output)
    original_require = report.require

    def omit_only_class_count(value, message):
        if message != "Original class-count mismatch":
            original_require(value, message)

    monkeypatch.setattr(report, "require", omit_only_class_count)
    assert report.verify(output)["status"] == "passed"  # No later check masks this guard.
