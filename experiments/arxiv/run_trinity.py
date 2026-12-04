"""Execute the arXiv cells from the notebook used for the Trinity run.

Only the device literals and config location change in the study cells.
Dependencies must already be installed. No package install, upload or push runs.
"""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[2]
CELLS = (10, 12, 14, 16, 18, 20)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def prepared_cells(original, device):
    """Keep the actual experiment source, with three explicit substitutions."""
    cells = {i: original[i] for i in CELLS}
    for i in (10, 12):
        if cells[i].count('"cuda"') != 1:
            raise ValueError(f"Expected one device setting in cell {i}")
        cells[i] = cells[i].replace('"cuda"', repr(device))
    assignment = 'CFG = CODE / "experiments/configs/alignment-arxiv.json"'
    if cells[14].count(assignment) != 1:
        raise ValueError("Expected one config assignment in cell 14")
    cells[14] = cells[14].replace(assignment, 'CFG = RUN_CONFIG')
    return cells


def write(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run_command(script, *args):
    modules = {"teacher_screen.py": "experiments.arxiv.teacher_screen",
               "run_alignment_study.py": "experiments.cora_wikics.run_alignment_study"}
    subprocess.run([sys.executable, "-m", modules[script], *map(str, args)], check=True)


def has_encoding(screen_dir, dataset, teacher):
    return (screen_dir / "teachers" / dataset / teacher / "teacher.pt").is_file()


def choose_teacher(summary_path, dataset):
    results = json.loads(summary_path.read_text())["results"].get(dataset)
    if not results:
        raise ValueError(f"No screened teachers for {dataset}; run the screen first")
    scores = {teacher: min(row["mean_validation_losses"]) for teacher, row in results.items()}
    return min(scores, key=lambda teacher: (scores[teacher], teacher)), scores


def set_config_teacher(config_path, teacher):
    config = json.loads(config_path.read_text())
    if config["teacher"] == teacher:
        return False
    config["teacher"] = teacher
    write(config_path, config)
    return True


def schedule_matches_config(directory, config_path):
    from experiments.cora_wikics.run_alignment_study import digest

    schedule = json.loads((directory / "schedule_selection.json").read_text())
    return schedule["config_sha256"] == digest(json.loads(config_path.read_text()))


def execute(args, *, python=None, encoded=None, repo=REPO):
    """Optional callbacks let a private launcher check and resume commands."""
    sys.path.insert(0, str(repo))
    notebook_path = repo / "experiments/arxiv/trinity_cells.ipynb"
    raw = notebook_path.read_bytes()
    notebook = json.loads(raw)
    original = {cell["metadata"]["original_cell"]: "".join(cell["source"]) for cell in notebook["cells"]}
    cells = prepared_cells(original, args.device)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "alignment-config.json"
    config = json.loads((repo / "experiments/configs/alignment-arxiv.json").read_text())
    config["device"] = args.device
    # The study's budgets, rates, backbones, seeds and six arms stay unchanged.
    if config_path.exists():
        existing = json.loads(config_path.read_text())
        check = {**existing, "teacher": config["teacher"]}
        if check != config:
            raise ValueError("Run settings changed; use a new output directory")
    else:
        write(config_path, config)
    namespace = {"__name__": "__trinity_notebook__"}
    exec(compile(original[2], f"{notebook_path}:cell-2", "exec"), namespace)
    namespace.update(CODE=repo, OUT=root, SCREEN=root / "screen", ARX=root / "alignment-arxiv",
                     DATA_DIR=str(args.data_dir.resolve()), RUN_CONFIG=config_path,
                     SCREEN_DATASETS=["arxiv"], RUN_RELBENCH_SWEEP=False, PUSH_RESULTS=False,
                     Path=Path, json=json, display=lambda value: print(value), Markdown=lambda value: value,
                     python=python or run_command, encoded=encoded or has_encoding,
                     choose_teacher=choose_teacher, set_config_teacher=set_config_teacher,
                     schedule_matches_config=schedule_matches_config)
    receipt_path = root / "notebook-execution.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {"executions": []}
    invocation = {"started_unix": time.time(), "notebook_sha256": notebook["metadata"]["source_notebook"]["sha256"],
                  "excerpt_sha256": sha(raw), "settings_sha256": sha(original[2].encode()), "device": args.device,
                  "dataset": "arxiv", "source_cells": {}, "completed_cells": []}
    for i, source in cells.items():
        invocation["source_cells"][str(i)] = {
            "original_sha256": sha(original[i].encode()),
            "executed_sha256": sha(source.encode())}
    receipt["executions"].append(invocation)
    write(receipt_path, receipt)
    previous = Path.cwd()
    try:
        os.chdir(repo)
        for i in CELLS:
            print(f"Notebook cell {i}", flush=True)
            exec(compile(cells[i], f"{notebook_path}:cell-{i}", "exec"), namespace)
            invocation["completed_cells"].append(i)
            write(receipt_path, receipt)
            if i == 14:
                write(root / "teacher-selection.json", {
                    "teacher": namespace["best"], "validation_losses": namespace["scores"],
                    "screen_summary_sha256": sha((root / "screen/summary.json").read_bytes()),
                    "uses_test_scores": False})
            if i == args.through:
                break
        invocation["finished_unix"] = time.time()
        invocation["status"] = "complete"
        write(receipt_path, receipt)
    finally:
        os.chdir(previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True)
    parser.add_argument("--through", type=int, choices=CELLS, default=20)
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
