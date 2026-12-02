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
    other = "minilm" if config["teacher"] != "minilm" else "mpnet"
    assert helpers.set_config_teacher(path, other) is True
    assert json.loads(path.read_text())["teacher"] == other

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


def test_clone_failure_never_reveals_the_token(tmp_path):
    secret = "github_pat_SECRET_VALUE_123"
    with pytest.raises(RuntimeError) as error:
        helpers.clone_or_update("nobody/does-not-exist-xyz", "main", secret, tmp_path / "repo")
    text = str(error.value)
    assert secret not in text and "git clone failed" in text
    with pytest.raises(RuntimeError, match="No GITHUB_TOKEN"):
        helpers.clone_or_update("a/b", "main", "", tmp_path / "repo2")


def test_pull_uses_header_not_stored_credentials(tmp_path):
    import subprocess
    origin = tmp_path / "origin"
    subprocess.run(["git", "init", "-q", "-b", "main", str(origin)], check=True)
    subprocess.run(["git", "-C", str(origin), "-c", "user.name=t", "-c", "user.email=t@t",
                    "commit", "-q", "--allow-empty", "-m", "first"], check=True)
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(origin), str(clone)], check=True)
    head = helpers.clone_or_update("unused/unused", "main", "tok", clone)   # existing clone: pull path
    assert head.endswith("first")
    assert "tok" not in (clone / ".git" / "config").read_text()
