"""Draw the ogbn-arxiv report figures from the published results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

RESULTS = Path(__file__).resolve().parents[1] / "results" / "arxiv-trinity-2026-12-01"
BACKBONES = {"gcn": "GCN", "sage": "GraphSAGE"}
SEEDS = range(101, 106)
INK, MUTED, RULE = "#172d36", "#4d626b", "#dce4e7"
COLORS = {"gcn": "#19698a", "sage": "#a74a28", "text": "#66568a"}


def load_results(directory):
    with (directory / "per_seed.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = {(r["backbone"], int(r["seed"]), r["arm"]): r for r in rows}
    if len(rows) != len(values):
        raise ValueError("Duplicate backbone, seed and method in the results")
    selected = json.loads((directory / "teacher-selection.json").read_text())["teacher"]
    screen = json.loads((directory / "screen/summary.json").read_text())
    return values, selected, screen["results"]["arxiv"][selected]


def base_axes(ax, positions, labels):
    ax.set_yticks(positions, labels=labels)
    ax.tick_params(axis="both", length=0, pad=7, labelsize=10)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE, linewidth=0.8)


def paired_figure(rows):
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    fig.subplots_adjust(left=.19, right=.85, bottom=.21, top=.75)
    fig.text(.045, .92, "The full purifier trails both graph baselines", fontsize=18, weight="bold")
    fig.text(.045, .85, "Each dot compares the full purifier with the model named below on the same ogbn-arxiv seed.", color=MUTED)
    base_axes(ax, [3, 2, .55, -.45], ["GCN", "GraphSAGE"] * 2)
    ax.set_ylim(-.94, 3.94)
    ax.axvline(0, color=INK, linewidth=1.25)
    ax.text(0, 1.05, "← Comparison model wins", transform=ax.transAxes, weight="bold")
    ax.text(0, 1.05, "0 = tie", transform=ax.get_xaxis_transform(), ha="center", color=MUTED)
    ax.text(1, 1.05, "Full purifier wins →", transform=ax.transAxes, ha="right", weight="bold")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
    ax.set_xlabel("Difference in test accuracy (percentage points)", labelpad=9)
    ax.text(1.03, 3.78, "Mean", transform=ax.get_yaxis_transform(), weight="bold")
    for comparator, label, y in [("probe", "Compared with graph only", 3),
                                 ("purifier", "Compared with the purifier without KL", .55)]:
        ax.text(0, y+.54, label, transform=ax.get_yaxis_transform(), weight="bold")
        for index, arch in enumerate(BACKBONES):
            differences = [float(rows[arch, s, "full"]["accuracy_pct"]) -
                           float(rows[arch, s, comparator]["accuracy_pct"]) for s in SEEDS]
            row = y-index
            # Fixed vertical offsets keep nearby seeds visible without moving their values.
            ax.scatter(differences, [row+dy for dy in (.26, .13, 0, -.13, -.26)],
                       s=27, facecolors="white", edgecolors=COLORS[arch], linewidths=1.3, zorder=3)
            ax.text(1.03, row, f"{mean(differences):+.3f}", transform=ax.get_yaxis_transform(),
                    va="center", weight="bold", color=COLORS[arch])
    ax.margins(x=.08)
    fig.text(.045, .037, "Each row shows seeds 101 to 105 from top to bottom. All seeds share one test split.",
             fontsize=9, color=MUTED)
    return fig


def metric_figure(rows, teacher_name, teacher):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.3), sharey=True)
    fig.subplots_adjust(left=.285, right=.96, top=.72, bottom=.23, wspace=.27)
    fig.text(.045, .92, "The leading model depends on the metric", fontsize=18, weight="bold")
    fig.text(.045, .84, "On ogbn-arxiv, accuracy counts papers equally. Macro-F1 gives each of the 40 subjects equal weight.",
             color=MUTED)
    methods = [(arch, arm) for arch in BACKBONES for arm in ("probe", "full")]
    names = [{"mpnet": "MPNet", "minilm": "MiniLM", "bge-base": "BGE-base"}[teacher_name] + " · text only"]
    names += [BACKBONES[arch] + (" · graph only" if arm == "probe" else " · full purifier") for arch, arm in methods]
    positions = [4, 2.8, 2, .8, 0]
    for ax, metric, screen_metric, label, digits in zip(
            axes, ("accuracy_pct", "macro_f1"), ("accuracy", "macro_f1"),
            ("Test accuracy (%)", "Macro-F1"), (2, 3)):
        values = [teacher[screen_metric]["mean"]] + [
            mean(float(rows[arch, s, arm][metric]) for s in SEEDS) for arch, arm in methods]
        base_axes(ax, positions, names)
        ax.set_ylim(-.55, 4.55)
        ax.set_title(label, loc="left", fontsize=12, weight="bold")
        ax.set_xlabel("Higher is better →", fontsize=10, weight="bold", labelpad=7)
        for i, (value, y) in enumerate(zip(values, positions)):
            color = COLORS["text" if i == 0 else methods[i-1][0]]
            marker = "D" if i == 0 else ("o" if methods[i-1][1] == "probe" else "s")
            ax.scatter(value, y, color=color, marker=marker, s=42, zorder=3)
            ax.annotate(f"{value:.{digits}f}", (value, y), xytext=(8, 0), textcoords="offset points",
                        va="center", color=INK, fontsize=10, weight="bold")
        span = max(values)-min(values)
        ax.set_xlim(min(values)-span*.13, max(values)+span*.36)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g" if digits == 2 else "%.2f"))
    fig.text(.045, .05, "Five-seed means on 48,603 test papers. The text-only row uses the saved teacher-screen mean.",
             color=MUTED, fontsize=9)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--format", choices=("png", "pdf"), default="png")
    args = parser.parse_args()
    target = args.output or args.results
    target.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "pdf.fonttype": 42})
    scores, selected, baseline = load_results(args.results)
    for name, figure in [("paired-accuracy", paired_figure(scores)),
                         ("accuracy-and-macro-f1", metric_figure(scores, selected, baseline))]:
        metadata = {"CreationDate": None} if args.format == "pdf" else {}
        figure.savefig(target / f"{name}.{args.format}", dpi=190, metadata=metadata)
        plt.close(figure)
