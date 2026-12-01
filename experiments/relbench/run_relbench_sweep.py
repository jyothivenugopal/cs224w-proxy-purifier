"""Repeat the RelBench purifier ablation across backbones and fitting seeds.

Single-seed gaps of a few thousandths of ROC-AUC are inside run-to-run noise.
This script runs the same matched comparison many times and summarizes it:

1. Train one GraphSAGE backbone per ``--backbone-seeds`` value (skipped when
   its checkpoint already exists).
2. For every backbone and every ``--fit-seeds`` value, run the frozen
   experiment (control and purifier variants share that run's embeddings).
3. Write ``summary.json`` and ``summary.md``: mean ± std per variant and the
   paired gap to the frozen control and to the shared purifier.

Finished runs are reused, so an interrupted sweep can be restarted with the
same command. Example (driver-dnf, all ablations, 3 backbones x 5 seeds):

    python -m experiments.relbench.run_relbench_sweep --task driver-dnf \\
        --root runs/relbench_sweep/driver-dnf --device cuda \\
        --backbone-epochs 10 --head-epochs 200 \\
        --compare-types --compare-relations --kcl-ablations

    python -m experiments.relbench.run_relbench_sweep \\
        --root runs/relbench_sweep/driver-dnf --aggregate-only

Run from the repository root. Use a separate --root per task.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .relbench_stats import format_markdown, load_reports, summarize_runs

MODULE = "experiments.relbench.train_relbench"
REPO_ROOT = Path(__file__).resolve().parents[2]


def run(command):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run([str(part) for part in command], check=True, cwd=REPO_ROOT)


def finished(directory, artifact):
    if (directory / artifact).exists():
        return True
    if directory.exists():
        raise SystemExit(f"{directory} exists but has no {artifact}; it looks like an "
                         "interrupted run. Remove or rename it, then rerun the sweep.")
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=("driver-dnf", "driver-top3"), default="driver-dnf")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--backbone-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--fit-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--backbone-epochs", type=int, default=10)
    parser.add_argument("--head-epochs", type=int, default=200)
    parser.add_argument("--alignment-epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--compare-types", action="store_true")
    parser.add_argument("--compare-relations", action="store_true")
    parser.add_argument("--kcl-ablations", action="store_true")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--aggregate-only", action="store_true",
                        help="Only summarize the runs already under --root.")
    args = parser.parse_args()
    args.root = args.root.resolve()  # Jobs run from the repository root.

    if not args.aggregate_only:
        flags = [flag for flag, on in (("--compare-types", args.compare_types),
                                       ("--compare-relations", args.compare_relations),
                                       ("--kcl-ablations", args.kcl_ablations)) if on]
        common = [sys.executable, "-m", MODULE, "--task", args.task, "--device", args.device,
                  "--batch-size", args.batch_size]
        for backbone_seed in args.backbone_seeds:
            backbone_dir = args.root / f"backbone_seed{backbone_seed}"
            if not finished(backbone_dir, "checkpoint.pt"):
                run(common + ["--seed", backbone_seed, "--epochs", args.backbone_epochs,
                              "--output", backbone_dir])
            for fit_seed in args.fit_seeds:
                run_dir = args.root / f"frozen_backbone{backbone_seed}_fit{fit_seed}"
                if finished(run_dir, "metrics.json"):
                    continue
                run(common + ["--frozen-checkpoint", backbone_dir / "checkpoint.pt",
                              "--seed", fit_seed, "--epochs", args.head_epochs,
                              "--alignment-epochs", args.alignment_epochs,
                              "--bootstrap-resamples", args.bootstrap_resamples,
                              "--output", run_dir, *flags])

    reports = load_reports(args.root)
    if not reports:
        raise SystemExit(f"No frozen-experiment metrics.json found under {args.root}")
    summary = summarize_runs(reports)
    summary["run_paths"] = [report["_path"] for report in reports]
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    table = format_markdown(summary)
    (args.root / "summary.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
