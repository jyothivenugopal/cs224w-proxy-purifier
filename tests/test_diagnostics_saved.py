"""Saved diagnostics preserve pairing, arithmetic conventions, and source bytes."""
import gzip
import json
import math

import numpy as np
import pytest

from experiments.cora_wikics.diagnostics_saved import (class_metrics, compute_diagnostics, curve_description,
                               describe, discordance, hierarchy, report_markdown, run as diagnose)
from experiments.cora_wikics.export_benchmark import export_run
from tests.test_benchmark_evidence_audit import make_analysis_fixture
from tests.test_benchmark_export import run  # Reuse the complete export fixture.


def test_hierarchy_keeps_seed_and_split_spread_distinct():
    grid = {(1, 0): 1, (1, 1): 3, (2, 0): 11, (2, 1): 13}
    summary = hierarchy(grid, [1, 2], [0, 1])
    assert summary["per_seed"] == {"1": 2, "2": 12}
    assert summary["seed_means"]["mean"] == 7
    assert summary["seed_means"]["sample_sd"] == pytest.approx(math.sqrt(50))
    assert summary["split_means"]["sample_sd"] == pytest.approx(math.sqrt(2))
    assert summary["all_jobs"]["n"] == 4
    with pytest.raises(ValueError, match="Incomplete"):
        hierarchy({(1, 0): 1}, [1, 2], [0, 1])


def test_undefined_values_never_drop_a_seed_or_become_zero():
    summary = hierarchy({(1, 0): None, (2, 0): .2}, [1, 2], [0])
    assert summary["per_seed"] == {"1": None, "2": .2}
    assert summary["seed_means"]["n"] == 2
    assert summary["seed_means"]["undefined"] == 1
    assert summary["seed_means"]["mean"] is None
    assert describe([1, 2, 3, 4])["iqr"] == 1.5
    assert describe([])["mean"] is None
    with pytest.raises(ValueError, match="Non-finite"):
        describe([float("nan")])


def test_per_class_metrics_and_paired_changes_have_known_counts():
    truth = np.array([0, 0, 0, 0, 1, 1])
    full, probe = np.array([0, 0, 1, 1, 1, 0]), np.zeros(6, dtype=int)
    metrics = class_metrics(truth, full, 3)
    assert metrics[0]["support"] == 4
    assert metrics[0]["precision"] == pytest.approx(2 / 3)
    assert metrics[0]["recall"] == .5
    assert metrics[0]["f1"] == pytest.approx(4 / 7)
    assert metrics[1]["f1"] == .4
    assert metrics[2]["precision"] is None and metrics[2]["recall"] is None
    assert metrics[2]["f1"] == 0
    assert discordance(truth, full, probe) == {
        "a_correct_b_wrong": 1, "a_wrong_b_correct": 2, "both_correct": 2,
        "both_wrong": 1, "prediction_disagreements": 3, "nodes": 6}
    with pytest.raises(ValueError, match="Invalid class"):
        class_metrics(truth, np.full(6, 3), 3)


def test_late_curve_reports_actual_sample_span_without_extrapolation():
    curve = {"total_epochs": 1000, "sampling": "test samples", "points": [
        {"epoch": ep, "val_loss": loss} for ep, loss in [(1, 1.5), (400, .9), (760, .7), (900, .68), (1000, .67)]]}
    values = curve_description(curve, "val_loss")
    assert values["late_start_epoch"] == 760
    assert values["last_epoch"] == 1000
    assert values["late_sample_count"] == 3
    assert values["late_change"] == pytest.approx(-.03)
    assert values["late_change_per_epoch"] == pytest.approx(-.03 / 240)
    assert not curve_description(None, "val_loss")["available"]
    assert not curve_description(curve, "instance")["available"]
    curve["points"].reverse()
    with pytest.raises(ValueError, match="Invalid sampled"):
        curve_description(curve, "val_loss")


def synthetic_inputs():
    fixture = make_analysis_fixture()
    fixture["config"]["alignment"] = {"lambda_kl": .001}
    truth = np.tile(np.array([0, 0, 0, 0, 1, 1]), 2)
    index = {"splits": {"wikics-split00": {"num_classes": 2}}}
    arrays = {"wikics-split00__labels": truth,
              "wikics-split00__val_mask": np.arange(12) < 6,
              "wikics-split00__test_mask": np.arange(12) >= 6}
    for row in fixture["results"]["records"]:
        full = row["variant"] == "full"
        pred = np.tile(np.array([0, 0, 1, 1, 1, 0]), 2) if full else np.zeros(12, dtype=int)
        arrays[f"wikics-gcn-split00-seed{row['seed']}-{row['variant']}__predictions"] = pred
        for mask in ("validation", "test"):
            row[mask] = {"accuracy": .5 if full else 2 / 3,
                         "macro_f1": (4 / 7 + .4) / 2 if full else .4, "n_nodes": 6}
        row["latency"]["median_ms"] = (2 if full else 1) + (row["seed"] - 42) * 10
    for key, item in fixture["training_evidence"].items():
        item["curves"]["backbone_history.json.gz"] = {
            "total_epochs": 80, "points": [{"epoch": 1, "val_loss": 1},
                                             {"epoch": 60, "val_loss": .5}, {"epoch": 80, "val_loss": .4}]}
        item["curves"]["full_alignment.json.gz"] = {
            "total_epochs": 200, "points": [{"epoch": 1, "loss": 3, "instance": 2, "kl": 1000},
                                              {"epoch": 200, "loss": .6, "instance": .5, "kl": 100}]}
        if key.endswith("42"):
            item["record"]["variants"]["full"]["candidates"][1]["validation_loss"] += .2
    return fixture, index, arrays


def test_diagnostics_keep_all_rates_and_explain_metric_tradeoff():
    fixture, index, arrays = synthetic_inputs()
    result = compute_diagnostics(fixture["config"], fixture["results"], fixture["selection"],
                                 fixture["training_evidence"], index, arrays)
    group = result["groups"]["wikics/gcn"]
    comparison = group["comparisons"]["full_minus_probe"]["test"]
    assert comparison["metrics"]["accuracy_pp"]["seed_means"]["mean"] == pytest.approx(-100 / 6)
    assert comparison["metrics"]["macro_f1"]["seed_means"]["mean"] > 0
    assert comparison["discordance"]["a_correct_b_wrong"]["seed_means"]["mean"] == 1
    assert comparison["discordance"]["a_wrong_b_correct"]["seed_means"]["mean"] == 2
    assert comparison["per_class"]["1"]["metric_differences"]["precision"]["seed_means"]["mean"] is None
    rates = group["matched_rate_full_minus_no_kl"]
    assert list(rates) == ["0.01", "0.02"]
    assert rates["0.01"]["seed_means"]["mean"] == 0
    assert rates["0.02"]["per_seed"] == pytest.approx({"42": .2, "43": 0})
    assert rates["0.02"]["seed_means"]["mean"] == pytest.approx(.1)
    assert group["paired_timing"]["full_minus_probe"]["difference_ms"]["all_jobs"]["sample_sd"] == 0
    assert group["timing"]["full"]["all_jobs"]["sample_sd"] > 7
    assert group["alignment"]["full"]["weighted_kl_last"]["seed_means"]["mean"] == .1
    assert group["alignment"]["proxy"]["last_logged"]["loss"]["seed_means"]["undefined"] == 2
    assert "undefined" in report_markdown(result)


def test_exports_are_deterministic_and_publication_bytes_stay_unchanged(run, tmp_path):
    raw, code, publication = run
    export_run(raw, publication, source_dir=code)
    before = {p.relative_to(publication): p.read_bytes() for p in publication.rglob("*") if p.is_file()}
    a, b = tmp_path / "diagnostics-a", tmp_path / "diagnostics-b"
    diagnose(publication, a)
    diagnose(publication, b)
    assert {p.name: p.read_bytes() for p in a.iterdir()} == {p.name: p.read_bytes() for p in b.iterdir()}
    assert before == {p.relative_to(publication): p.read_bytes() for p in publication.rglob("*") if p.is_file()}
    payload = gzip.decompress((a / "diagnostics.json.gz").read_bytes())
    detail = json.loads(payload)
    assert detail["verified_model_records"] == 10
    assert (a / "diagnostics.json.gz").read_bytes()[4:8] == b"\x00" * 4
    assert set(p.name for p in a.iterdir()) == {"diagnostics.json.gz", "summary.json", "DIAGNOSTICS.md"}
    with pytest.raises(FileExistsError):
        diagnose(publication, a)
    with pytest.raises(ValueError, match="separate"):
        diagnose(publication, publication / "forbidden")


def test_diagnostics_reject_damaged_publication_before_writing(run, tmp_path):
    raw, code, publication = run
    export_run(raw, publication, source_dir=code)
    with (publication / "results.json.gz").open("ab") as stream:
        stream.write(b"damage")
    output = tmp_path / "diagnostics"
    with pytest.raises(ValueError):
        diagnose(publication, output)
    assert not output.exists()
