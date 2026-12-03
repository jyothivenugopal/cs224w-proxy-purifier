"""Published claims must agree with candidates, selected rows, and summaries."""
import copy
import hashlib
import json
import statistics

import pytest

from experiments.cora_wikics.benchmark_evidence_audit import audit_analysis
from experiments.cora_wikics.summarize_benchmark import report_markdown, summarize

VARIANTS = ("joint", "probe", "proxy", "purifier", "full")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def refresh_training_hashes(fixture):
    """Re-sign record bytes after a fixture mutation, without changing its claims."""
    fixture["selection"]["training_record_sha256"] = {
        key: hashlib.sha256((json.dumps(item["record"], indent=2, allow_nan=False) + "\n").encode()).hexdigest()
        for key, item in fixture["training_evidence"].items()}


def make_analysis_fixture(*, lrs=(.01, .02), tied=False):
    """Two jobs and five variants with complete, internally consistent metadata."""
    config = {"datasets": {"wikics": {"splits": [0], "seeds": [42, 43]}},
              "architectures": ["gcn"], "head": {"lrs": list(lrs), "epochs": 100},
              "backbone": {"max_epochs": 100}}
    config_hash = digest(config)
    training = {}
    for number, seed in enumerate([42, 43]):
        job = {"dataset": "wikics", "architecture": "gcn", "split": 0, "seed": seed}
        key = f"wikics-gcn-split00-seed{seed}"
        fixed = {"best_epoch": 37, "epochs_run": 80,
                 "stopped_at_limit": False, "best_epoch_at_limit": False}
        record = {"schema_version": 1, **job, "config_sha256": config_hash,
                  "backbone_state_sha256": hashlib.sha256(key.encode()).hexdigest(),
                  "joint": {**fixed, "validation_loss": .6 + number * .1}, "variants": {}}
        for variant in VARIANTS[1:]:
            record["variants"][variant] = {"candidates": [
                {"index": index, "learning_rate": rate,
                 "validation_loss": .4 + number * .1 + (0 if tied else index * .1),
                 **fixed, "head_file": f"{variant}_head_{index}.pt",
                 "history_file": "backbone_history.json.gz"}
                for index, rate in enumerate(lrs)]}
        training[key] = {"record": record, "curves": {}}
    selection = {"schema_version": 1, "config_sha256": config_hash,
                 "selections": {}, "training_record_sha256": {}}
    for variant in VARIANTS[1:]:
        candidates = [
            {"index": index, "learning_rate": rate, "n_jobs": len(training),
             "mean_validation_loss": statistics.mean(
                 t["record"]["variants"][variant]["candidates"][index]["validation_loss"] for t in training.values())}
            for index, rate in enumerate(lrs)]
        winner = min(candidates, key=lambda c: (c["mean_validation_loss"], c["learning_rate"]))
        selection["selections"][f"wikics/gcn/{variant}"] = {
            "selected_index": winner["index"], "learning_rate": winner["learning_rate"],
            "candidates": candidates}
    rows = []
    for item in training.values():
        record = item["record"]
        for variant in VARIANTS:
            chosen_selection = selection["selections"].get(f"wikics/gcn/{variant}")
            chosen = record["joint"] if variant == "joint" else record["variants"][variant]["candidates"][chosen_selection["selected_index"]]
            rows.append({**{key: record[key] for key in ("dataset", "architecture", "split", "seed")},
                         "variant": variant, "test": {"accuracy": .5, "macro_f1": 1 / 3, "n_nodes": 2},
                         "validation": {"accuracy": .5, "macro_f1": 1 / 3, "n_nodes": 2},
                         "head_lr": None if variant == "joint" else chosen_selection["learning_rate"],
                         "backbone_state_sha256": record["backbone_state_sha256"],
                         "latency": {"median_ms": 1.0},
                         **{key: chosen[key] for key in ("best_epoch", "epochs_run", "stopped_at_limit",
                                                        "best_epoch_at_limit", "validation_loss")}})
    results = {"schema_version": 1, "config_sha256": config_hash, "n_jobs": 2,
               "n_model_results": len(rows), "records": rows}
    summary = summarize(results, config)
    fixture = {"config": config, "selection": selection, "results": results, "summary": summary,
               "report_text": report_markdown(summary), "training_evidence": training}
    refresh_training_hashes(fixture)
    return fixture


def test_valid_analysis_and_lower_rate_tie_rule():
    fixture = make_analysis_fixture(lrs=(.02, .01), tied=True)
    assert fixture["selection"]["selections"]["wikics/gcn/full"]["selected_index"] == 1
    audit = audit_analysis(**fixture)
    assert audit["training_jobs_checked"] == 2
    assert audit["candidate_fits_checked"] == 16
    assert audit["selection_groups_checked"] == 4
    assert audit["result_records_checked"] == 10
    assert audit["report_checked"] is True


@pytest.mark.parametrize("kind", ["summary_mean", "summary_sd", "summary_missing", "report_number", "report_missing"])
def test_rejects_changed_report_or_summary_claims(kind):
    fixture = make_analysis_fixture()
    if kind in ("summary_mean", "summary_sd"):
        field = kind.removeprefix("summary_")
        fixture["summary"]["groups"]["wikics/gcn"]["variants"]["full"]["accuracy_percent"][field] += .01
    elif kind == "summary_missing":
        del fixture["summary"]["groups"]["wikics/gcn"]["paired_differences_pp"]
    elif kind == "report_number":
        fixture["report_text"] = fixture["report_text"].replace("50.00", "51.00", 1)
    else:
        fixture["report_text"] = "# Placeholder report\n"
    with pytest.raises(ValueError, match="summary|report"):
        audit_analysis(**fixture)


@pytest.mark.parametrize("kind", ["wrong_choice", "wrong_tie", "candidate_mean", "candidate_loss", "missing_group", "missing_training", "record_hash"])
def test_rejects_selection_disagreement_even_after_record_resigning(kind):
    fixture = make_analysis_fixture(lrs=(.02, .01), tied=kind == "wrong_tie")
    choice = fixture["selection"]["selections"]["wikics/gcn/full"]
    if kind in ("wrong_choice", "wrong_tie"):
        wrong = 1 - choice["selected_index"]
        choice["selected_index"] = wrong
        choice["learning_rate"] = fixture["config"]["head"]["lrs"][wrong]
    elif kind == "candidate_mean":
        choice["candidates"][0]["mean_validation_loss"] += .01
    elif kind == "candidate_loss":
        fixture["training_evidence"]["wikics-gcn-split00-seed42"]["record"]["variants"]["full"]["candidates"][0]["validation_loss"] += .1
        refresh_training_hashes(fixture)
    elif kind == "missing_group":
        del fixture["selection"]["selections"]["wikics/gcn/probe"]
    elif kind == "missing_training":
        del fixture["training_evidence"]["wikics-gcn-split00-seed43"]
    else:
        fixture["selection"]["training_record_sha256"]["wikics-gcn-split00-seed42"] = "0" * 64
    expected_error = {
        "wrong_choice": "validation-selected index", "wrong_tie": "validation-selected index",
        "candidate_mean": "selection mean", "candidate_loss": "selection mean",
        "missing_group": "selection group grid", "missing_training": "training evidence grid",
        "record_hash": "frozen training record",
    }[kind]
    with pytest.raises(ValueError, match=expected_error):
        audit_analysis(**fixture)


@pytest.mark.parametrize("tied", [False, True], ids=["higher-validation-loss", "wrong-tie-break"])
def test_rejects_wrong_selection_with_consistent_results_and_claims(tied):
    fixture = make_analysis_fixture(lrs=(.02, .01), tied=tied)
    audit_analysis(**fixture)
    choice = fixture["selection"]["selections"]["wikics/gcn/full"]
    choice["selected_index"] = 1 - choice["selected_index"]
    choice["learning_rate"] = fixture["config"]["head"]["lrs"][choice["selected_index"]]
    for row in fixture["results"]["records"]:
        if row["variant"] != "full":
            continue
        record = fixture["training_evidence"][f"wikics-gcn-split00-seed{row['seed']}"]["record"]
        candidate = record["variants"]["full"]["candidates"][choice["selected_index"]]
        row.update({key: candidate[key] for key in ("validation_loss", "best_epoch", "epochs_run",
                                                  "stopped_at_limit", "best_epoch_at_limit")})
        row["head_lr"] = candidate["learning_rate"]
        row["backbone_state_sha256"] = record["backbone_state_sha256"]
    refresh_training_hashes(fixture)
    selection_bytes = (json.dumps(fixture["selection"], indent=2, allow_nan=False) + "\n").encode()
    fixture["results"]["selection_sha256"] = hashlib.sha256(selection_bytes).hexdigest()
    result_bytes = (json.dumps(fixture["results"], indent=2, allow_nan=False) + "\n").encode()
    fixture["summary"] = summarize(fixture["results"], fixture["config"])
    fixture["summary"]["results_sha256"] = hashlib.sha256(result_bytes).hexdigest()
    fixture["report_text"] = report_markdown(fixture["summary"])
    with pytest.raises(ValueError, match="wikics/gcn/full validation-selected index"):
        audit_analysis(**fixture)


@pytest.mark.parametrize("field,value", [("head_lr", .123), ("best_epoch", 38),
                                         ("validation_loss", .123), ("backbone_state_sha256", "0" * 64),
                                         ("epochs_run", 79), ("stopped_at_limit", True)])
def test_rejects_results_that_do_not_describe_the_selected_candidate(field, value):
    fixture = make_analysis_fixture()
    fixture["results"]["records"][-1][field] = value
    with pytest.raises(ValueError, match="selected|backbone"):
        audit_analysis(**fixture)


def test_rejects_incomplete_and_duplicate_result_grids():
    fixture = make_analysis_fixture()
    fixture["results"]["records"].pop()
    with pytest.raises(ValueError, match="grid"):
        audit_analysis(**fixture)
    fixture = make_analysis_fixture()
    fixture["results"]["records"].append(copy.deepcopy(fixture["results"]["records"][0]))
    with pytest.raises(ValueError, match="Duplicate"):
        audit_analysis(**fixture)


@pytest.mark.parametrize("field", ["n_jobs", "n_model_results"])
def test_rejects_false_result_counts(field):
    fixture = make_analysis_fixture()
    fixture["results"][field] += 1
    with pytest.raises(ValueError, match="count"):
        audit_analysis(**fixture)
