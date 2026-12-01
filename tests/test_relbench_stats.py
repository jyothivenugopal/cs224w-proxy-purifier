"""Tests for the RelBench bootstrap and multi-run summaries (no RelBench needed)."""

import numpy as np
import pytest

from experiments.relbench.relbench_stats import format_markdown, load_reports, paired_bootstrap_auc, summarize_runs


def make_scores(seed=0, n=400):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    signal = labels + rng.normal(0, 1.0, n)
    return labels, {
        "frozen_control": signal,
        "same": signal.copy(),
        "better": labels * 3.0 + rng.normal(0, 1.0, n),
        "noise": rng.normal(0, 1.0, n),
    }


def test_identical_predictions_have_zero_gap():
    labels, scores = make_scores()
    result = paired_bootstrap_auc(labels, scores, "frozen_control", n_resamples=300)
    same = result["variants"]["same"]
    assert same["difference"] == 0
    assert same["ci_low"] == same["ci_high"] == 0
    assert same["fraction_not_better"] == 1.0


def test_clearly_better_and_worse_variants_have_one_sided_intervals():
    labels, scores = make_scores()
    result = paired_bootstrap_auc(labels, scores, "frozen_control", n_resamples=500)
    assert result["variants"]["better"]["ci_low"] > 0
    assert result["variants"]["noise"]["ci_high"] < 0
    assert result["n_resamples"] == 500


def test_bootstrap_is_reproducible_and_validates_inputs():
    labels, scores = make_scores()
    first = paired_bootstrap_auc(labels, scores, "frozen_control", n_resamples=100, seed=3)
    second = paired_bootstrap_auc(labels, scores, "frozen_control", n_resamples=100, seed=3)
    assert first == second
    with pytest.raises(KeyError):
        paired_bootstrap_auc(labels, scores, "missing")
    with pytest.raises(ValueError):
        paired_bootstrap_auc(labels, {"frozen_control": scores["same"][:-1]}, "frozen_control")
    with pytest.raises(ValueError):
        paired_bootstrap_auc(np.ones(5), {"frozen_control": np.arange(5)}, "frozen_control")


def report(seed, control, shared, typed):
    def scores(test):
        return {"test_roc_auc": test, "val_roc_auc": test - 0.01}
    return {"seed": seed, "backbone_sha256": f"sha{seed % 2}",
            "variants": {"frozen_control": scores(control), "shared_purifier": scores(shared),
                         "type_aware_purifier": scores(typed)}}


def test_summary_uses_paired_gaps():
    runs = [report(0, 0.70, 0.69, 0.695), report(1, 0.72, 0.71, 0.72), report(2, 0.71, 0.70, 0.70)]
    summary = summarize_runs(runs)
    typed = summary["variants"]["type_aware_purifier"]
    assert typed["test_roc_auc"]["n"] == 3
    assert typed["gap_vs_frozen_control"]["mean"] == pytest.approx((-0.005 + 0 - 0.01) / 3)
    assert typed["gap_vs_frozen_control"]["runs_better"] == 0
    assert typed["gap_vs_shared_purifier"]["runs_better"] == 2
    assert "gap_vs_frozen_control" not in summary["variants"]["frozen_control"]
    assert summary["seeds"] == [0, 1, 2] and len(summary["backbones"]) == 2
    table = format_markdown(summary)
    assert "| type_aware_purifier |" in table and "(2/3)" in table


def test_single_run_has_zero_std_and_loader_skips_backbone_reports(tmp_path):
    import json

    (tmp_path / "backbone").mkdir()
    (tmp_path / "backbone" / "metrics.json").write_text(json.dumps({"best_epoch": 3}))
    (tmp_path / "frozen").mkdir()
    (tmp_path / "frozen" / "metrics.json").write_text(json.dumps(report(0, 0.7, 0.69, 0.7)))
    reports = load_reports(tmp_path)
    assert len(reports) == 1
    summary = summarize_runs(reports)
    assert summary["variants"]["frozen_control"]["test_roc_auc"]["std"] == 0.0
    with pytest.raises(ValueError):
        summarize_runs([])
