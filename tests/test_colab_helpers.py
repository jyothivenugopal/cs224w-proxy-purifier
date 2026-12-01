"""Colab notebook helpers: teacher choice uses validation only; resume and packaging work."""

import json
import sys

import pytest

from experiments.colab import colab_helpers as helpers


def screen_summary(tmp_path, rows):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"results": rows}))
    return path


def row(val_losses, test_accuracy):
    return {"mean_validation_losses": val_losses, "accuracy": {"mean": test_accuracy}}


def test_teacher_choice_ignores_test_accuracy(tmp_path):
    # mpnet has the best test accuracy but bge-base the lowest validation loss: bge-base wins.
    path = screen_summary(tmp_path, {"arxiv": {
        "minilm": row([1.30, 1.10, 1.20], 70.0),
        "mpnet": row([1.05, 0.99, 1.00], 80.0),
        "bge-base": row([0.97, 0.98, 1.01], 75.0)}})
    best, scores = helpers.choose_teacher(path, "arxiv")
    assert best == "bge-base" and scores["mpnet"] == 0.99
    with pytest.raises(ValueError, match="No screened teachers"):
        helpers.choose_teacher(path, "wikics")


def test_config_teacher_and_schedule_lock(tmp_path):
    config = json.loads(open("experiments/configs/alignment-arxiv.json").read())
    path = tmp_path / "experiments" / "configs" / "alignment-arxiv.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(config))
    assert helpers.set_config_teacher(path, config["teacher"]) is False
    assert helpers.set_config_teacher(path, "mpnet") is True
    assert json.loads(path.read_text())["teacher"] == "mpnet"

    from run_alignment_study import digest
    out = tmp_path / "study"
    out.mkdir()
    assert not helpers.schedule_matches_config(out, path)
    (out / "schedule_selection.json").write_text(json.dumps({"config_sha256": digest(config)}))
    assert not helpers.schedule_matches_config(out, path)  # selected under the old teacher
    (out / "schedule_selection.json").write_text(json.dumps(
        {"config_sha256": digest(json.loads(path.read_text()))}))
    assert helpers.schedule_matches_config(out, path)


def test_run_stops_on_failure(capsys):
    helpers.python("-c", "print('hello')")
    assert "hello" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="exit code 3"):
        helpers.python("-c", "import sys; sys.exit(3)")


def test_collect_results_skips_vectors_and_optional_predictions(tmp_path):
    screen, study, repo = tmp_path / "screen", tmp_path / "study", tmp_path / "repo"
    (screen / "teachers/arxiv/mpnet").mkdir(parents=True)
    (screen / "teachers/arxiv/mpnet/teacher.pt").write_text("big")
    (screen / "teachers/arxiv/mpnet/manifest.json").write_text("{}")
    (screen / "summary.json").write_text("{}")
    (study / "jobs/a").mkdir(parents=True)
    (study / "jobs/a/training.json").write_text(json.dumps({"arms": {
        "probe": {}, "full": {"alignment_seconds": 12.34, "schedule": {"learning_rate": 0.001, "epochs": 4000}}}}))
    (study / "jobs/a/test_predictions.npz").write_text("npz")
    copied = helpers.collect_results(repo, screen, study, screen_name="screen-x", study_name="study-x",
                                     keep_predictions=False)
    names = {p.relative_to(repo).as_posix() for p in copied}
    assert "experiments/results/screen-x/gpu-summary.json" in names
    assert "experiments/results/screen-x/teachers/arxiv/mpnet/manifest.json" in names
    assert not any(n.endswith("teacher.pt") or n.endswith(".npz") for n in names)
    assert helpers.job_timings(study) == [{"job": "a", "arm": "full", "schedule": "0.001/4000",
                                           "alignment_seconds": 12.3}]
