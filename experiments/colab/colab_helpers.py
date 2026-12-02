"""Helpers for experiments/colab/gpu_runs.ipynb.

Kept in a module so the notebook stays short and the logic is testable:
running a command with live output, cloning the private repository without
exposing the token, and deciding which encodings are already done.
"""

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
