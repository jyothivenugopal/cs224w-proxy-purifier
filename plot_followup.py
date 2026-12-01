"""Plot every frozen head rate from the verified follow-up summary."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def mean_sd(values):
    values = list(values)
    return statistics.mean(values), statistics.stdev(values)


def plot(summary_path, output):
    summary_path, output = Path(summary_path), Path(output)
    if output.exists():
        raise FileExistsError("Use a new figure output directory")
    summary = json.loads(gzip.decompress(summary_path.read_bytes()))
    groups = ("cora/gcn", "cora/sage", "wikics/gcn", "wikics/sage")
    if set(summary["groups"]) != set(groups):
        raise ValueError("The figure requires all four dataset/backbone groups")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.14, hspace=0.38, wspace=0.24)
    series = (
        ("full_minus_no_kl", "Full − no-KL, 6k cap", "#0072B2", "o"),
        ("extended_full_minus_no_kl", "Full − no-KL, 12k sensitivity", "#D55E00", "s"),
        ("true_minus_shuffled_full", "True − shuffled teacher, full", "#009E73", "^"),
        ("proxy_kl_minus_proxy", "Proxy + KL − proxy", "#CC79A7", "D"),
    )
    titles = {"cora/gcn": "Cora · GCN", "cora/sage": "Cora · GraphSAGE",
              "wikics/gcn": "WikiCS · GCN", "wikics/sage": "WikiCS · GraphSAGE"}
    plotted = {}
    for ax, group_name in zip(axes.flat, groups):
        group = summary["groups"][group_name]
        rates = sorted(group["rates"], key=float)
        plotted[group_name] = {}
        for offset, (name, label, color, marker) in enumerate(series):
            points = []
            for rate in rates:
                block = group["rates"][rate]
                source_name = "full_minus_no_kl" if name == "extended_full_minus_no_kl" else name
                values = block[source_name]["test"]["accuracy_pp"]["per_seed"]
                if name == "extended_full_minus_no_kl":
                    change = block["budget_contrast_change"]["test"]["accuracy_pp"]["per_seed"]
                    if set(change) != set(values):
                        raise ValueError("Budget comparison seed mismatch")
                    values = {seed: value + change[seed] for seed, value in values.items()}
                if set(values) != {str(seed) for seed in range(101, 106)}:
                    raise ValueError("The figure requires all five original seeds")
                mean, sd = mean_sd(values.values())
                points.append({"rate": float(rate), "mean": mean, "seed_sd": sd})
            plotted[group_name][name] = points
            x = [i + (offset - 1.5) * 0.065 for i in range(len(rates))]
            ax.errorbar(x, [p["mean"] for p in points], yerr=[p["seed_sd"] for p in points],
                        label=label, color=color, marker=marker, markersize=5,
                        capsize=3, linewidth=1.2, linestyle="none")
        ax.axhline(0, color="#777777", linewidth=0.8)
        ax.set_xticks(range(len(rates)), rates)
        ax.set_xlabel("Head learning rate")
        ax.set_ylabel("Paired accuracy difference (points)")
        ax.set_title(titles[group_name], loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=2, frameon=False)
    fig.suptitle("Frozen follow-up comparisons", fontsize=17, y=0.99)
    fig.text(0.5, 0.025, "Mean ± sample SD across five seed means; WikiCS first averages its 20 splits.\n"
             "Descriptive post-hoc results. Shared test nodes limit independence. Panel scales differ.",
             fontsize=10, ha="center")
    output.mkdir(parents=True)
    fig.savefig(output / "comparisons.png", dpi=180)
    fig.savefig(output / "comparisons.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = {"summary_sha256": digest(summary_path), "script_sha256": digest(Path(__file__)),
               "matplotlib": matplotlib.__version__, "plotted_values": plotted,
               "files": {name: digest(output / name) for name in ("comparisons.png", "comparisons.pdf")}}
    (output / "figure.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.summary, args.output)
