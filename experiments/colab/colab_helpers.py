"""Helpers for experiments/colab/gpu_runs.ipynb.

Kept in a module so the notebook stays short and the logic is testable:
running a command with live output, deciding which steps are already done,
picking the arXiv teacher from validation loss only, and collecting the
results into the repository layout.
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run(args, cwd=None):
    """Run a command, stream its output, and stop the notebook on failure."""
    args = [str(a) for a in args]
    print("$", " ".join(args), flush=True)
    started = time.time()
    process = subprocess.Popen(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1)
    for line in process.stdout:
        if "FutureWarning" in line or "warnings.warn(" in line:
            continue
        print(line, end="", flush=True)
    code = process.wait()
    print(f"[{time.time() - started:,.0f}s, exit {code}]", flush=True)
    if code:
        raise RuntimeError(f"Command failed with exit code {code}: {' '.join(args)}")


def python(*args, cwd=None):
    run([sys.executable, *args], cwd=cwd)


def clone_or_update(repo, branch, token, dest):
    """Clone (or fast-forward) a private repository without ever printing the token.

    The token travels in an HTTP header set through environment variables, so
    it never appears in a command line, an error message or .git/config.
    """
    import base64
    import os
    if not token:
        raise RuntimeError("No GITHUB_TOKEN secret found. Add one (key icon), or set REPO_SOURCE = 'zip'.")
    header = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_COUNT": "1",
           "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
           "GIT_CONFIG_VALUE_0": f"Authorization: Basic {header}"}
    dest = Path(dest)
    if (dest / ".git").exists():
        action, args = "pull", ["git", "-C", str(dest), "pull", "-q", "--ff-only"]
    else:
        action, args = "clone", ["git", "clone", "-q", "--branch", branch,
                                 f"https://github.com/{repo}.git", str(dest)]
    result = subprocess.run(args, env=env, capture_output=True, text=True)
    if result.returncode:
        message = (result.stderr or result.stdout).replace(token, "***").replace(header, "***").strip()
        lower = message.lower()
        hints = []
        if "not found" in lower or "403" in lower or "authentication" in lower or "could not read" in lower:
            hints.append("the token cannot read this repository. Fine-grained tokens only reach repos owned by "
                         "you or your organizations; use a classic token with the 'repo' scope")
        if "remote branch" in lower:
            hints.append(f"branch '{branch}' is not on GitHub yet; push it first")
        raise RuntimeError(f"git {action} failed: {message}" + ("\nLikely cause: " + "; ".join(hints) if hints else ""))
    head = subprocess.run(["git", "-C", str(dest), "log", "--oneline", "-1"], capture_output=True, text=True)
    return head.stdout.strip()


def encoded(screen_dir, dataset, teacher):
    return (Path(screen_dir) / "teachers" / dataset / teacher / "teacher.pt").exists()


def choose_teacher(screen_summary, dataset):
    """Pick the teacher whose teacher-only head has the lowest validation loss.

    Uses validation loss only (the rate each head already selected on
    validation). Test accuracy is never consulted, so the choice does not
    leak test information into the alignment study.
    """
    results = json.loads(Path(screen_summary).read_text())["results"]
    if dataset not in results or not results[dataset]:
        raise ValueError(f"No screened teachers for {dataset}; run the screen first")
    scores = {teacher: min(row["mean_validation_losses"]) for teacher, row in results[dataset].items()}
    best = min(scores, key=lambda teacher: (scores[teacher], teacher))
    return best, scores


def set_config_teacher(config_path, teacher):
    """Write the teacher into the arXiv config; returns True if it changed."""
    path = Path(config_path)
    config = json.loads(path.read_text())
    if config.get("teacher") == teacher:
        return False
    config["teacher"] = teacher
    path.write_text(json.dumps(config, indent=2) + "\n")
    return True


def schedule_matches_config(output_dir, config_path):
    """True if a frozen schedule exists and was selected under this exact config."""
    sys.path.insert(0, str(Path(config_path).resolve().parents[2]))
    from run_alignment_study import digest
    frozen = Path(output_dir) / "schedule_selection.json"
    if not frozen.exists():
        return False
    config = json.loads(Path(config_path).read_text())
    return json.loads(frozen.read_text())["config_sha256"] == digest(config)


def job_timings(output_dir):
    """Wall-clock Stage 1 seconds per arm for finished study jobs (cost table input)."""
    rows = []
    for path in sorted((Path(output_dir) / "jobs").glob("*/training.json")):
        record = json.loads(path.read_text())
        for arm, info in record["arms"].items():
            if "alignment_seconds" in info:
                rows.append({"job": path.parent.name, "arm": arm,
                             "schedule": f"{info['schedule']['learning_rate']:g}/{info['schedule']['epochs']}",
                             "alignment_seconds": round(info["alignment_seconds"], 1)})
    return rows


def collect_results(repo, screen_dir, study_dir, *, screen_name, study_name, keep_predictions=True):
    """Copy the small, reviewable outputs into experiments/results/ (no teacher vectors)."""
    repo, screen_dir, study_dir = Path(repo), Path(screen_dir), Path(study_dir)
    copied = []
    screen_out = repo / "experiments" / "results" / screen_name
    for name in ("summary.json", "RESULTS.md"):
        if (screen_dir / name).exists():
            screen_out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(screen_dir / name, screen_out / f"gpu-{name}")
            copied.append(screen_out / f"gpu-{name}")
    for manifest in sorted(screen_dir.glob("teachers/*/*/manifest.json")):
        target = screen_out / manifest.relative_to(screen_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest, target)
        copied.append(target)
    if study_dir.exists():
        study_out = repo / "experiments" / "results" / study_name
        for path in sorted(study_dir.rglob("*")):
            if path.is_dir() or (path.suffix == ".npz" and not keep_predictions):
                continue
            target = study_out / path.relative_to(study_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied.append(target)
    return copied
