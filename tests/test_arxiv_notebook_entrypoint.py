"""Check the Trinity notebook against the published run and the current entry points."""
import json
from argparse import Namespace
from pathlib import Path
import sys

import pytest

from experiments.arxiv import run_trinity


def test_excerpt_matches_original_run():
    excerpt = json.loads((run_trinity.REPO / "experiments/arxiv/trinity_cells.ipynb").read_text())
    receipt = json.loads((run_trinity.REPO / "experiments/results/arxiv-trinity-2026-12-01"
                          / "notebook-provenance.json").read_text())
    assert excerpt["metadata"]["source_notebook"] == {
        "commit": receipt["upstream_commit"], "path": receipt["notebook"], "sha256": receipt["notebook_sha256"]}
    original = {cell["metadata"]["original_cell"]: "".join(cell["source"]) for cell in excerpt["cells"]}
    assert list(original) == [2, *receipt["completed_cells"]]
    assert run_trinity.sha(original[2].encode()) == "97327aae14706461975bb777aef8c96a350c1bc5f589895387951acdcdbd9713"
    prepared = run_trinity.prepared_cells(original, "mps")
    for i in receipt["completed_cells"]:
        assert receipt["source_cells"][str(i)] == {
            "original_sha256": run_trinity.sha(original[i].encode()),
            "executed_sha256": run_trinity.sha(prepared[i].encode())}


def test_run_all_cells_and_reject_stale_schedule(monkeypatch, tmp_path):
    screen_module = "experiments.arxiv.teacher_screen"
    graph_module = "experiments.cora_wikics.run_alignment_study"
    phases = []

    def fake_subprocess(command, *, check):
        assert check and command[:2] == [sys.executable, "-m"]
        phase = command[command.index("--phase") + 1]
        phases.append((command[2], phase))
        output = Path(command[command.index("--output") + 1])
        output.mkdir(exist_ok=True)
        if phase == "score":
            teachers = {"mpnet": {"mean_validation_losses": [0.2]}, "minilm": {"mean_validation_losses": [0.3]}}
            (output / "summary.json").write_text(json.dumps({"results": {"arxiv": teachers}}))
            (output / "RESULTS.md").write_text("Teacher screen")
        elif phase == "schedule":
            (output / "schedule_selection.json").write_text(json.dumps({"selections": {}, "config_sha256": "stale"}))
        elif phase == "evaluate":
            (output / "RESULTS.md").write_text("Graph results")

    monkeypatch.setattr(run_trinity.subprocess, "run", fake_subprocess)
    args = Namespace(output=tmp_path, data_dir=tmp_path, through=20, device="cpu")
    run_trinity.execute(args)
    assert phases == [(screen_module, "encode")] * 3 + [
        (screen_module, "score"), (graph_module, "schedule"), (graph_module, "train"),
        (graph_module, "select"), (graph_module, "evaluate")]
    assert json.loads((tmp_path / "teacher-selection.json").read_text())["teacher"] == "mpnet"
    invocation = json.loads((tmp_path / "notebook-execution.json").read_text())["executions"][0]
    assert invocation["status"] == "complete"
    assert invocation["completed_cells"] == [10, 12, 14, 16, 18, 20]

    # A private launcher may bypass encoding and handle the original notebook's script names.
    def use_saved_screen(script, *argv):
        assert script == "teacher_screen.py" and argv[:2] == ("--phase", "score")

    with pytest.raises(RuntimeError, match="schedule selected under a different config"):
        run_trinity.execute(args, python=use_saved_screen, encoded=lambda *_: True)
