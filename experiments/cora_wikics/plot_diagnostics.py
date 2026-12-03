"""Plot saved alignment, per-class, and baseline tradeoff diagnostics."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GROUPS = ("cora/gcn", "cora/sage", "wikics/gcn", "wikics/sage")
TITLES = {
    "cora/gcn": "Cora · GCN",
    "cora/sage": "Cora · GraphSAGE",
    "wikics/gcn": "WikiCS · GCN",
    "wikics/sage": "WikiCS · GraphSAGE",
}
VARIANTS = ("joint", "probe", "proxy", "purifier", "full")
VARIANT_LABELS = {
    "joint": "Joint",
    "probe": "Frozen probe",
    "proxy": "Proxy",
    "purifier": "No-KL",
    "full": "Full",
}
VARIANT_COLORS = {
    "joint": "#666666",
    "probe": "#56B4E9",
    "proxy": "#009E73",
    "purifier": "#E69F00",
    "full": "#0072B2",
}
VARIANT_MARKERS = {
    "joint": "o",
    "probe": "s",
    "proxy": "D",
    "purifier": "v",
    "full": "^",
}


def mean_sd(values):
    values = list(values)
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def read_json(path):
    path = Path(path)
    if path.suffix == ".gz":
        return json.loads(gzip.decompress(path.read_bytes()))
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fmt_signed(value, decimals):
    if abs(value) < 0.5 * 10 ** (-decimals):
        return f"{0.0:.{decimals}f}"
    return f"{value:+.{decimals}f}"


def aggregate_alignment_curves(training_evidence):
    """Average splits within each seed first, then compute mean ± seed SD."""
    grouped = {}
    for group in GROUPS:
        dataset, arch = group.split("/")
        prefix = f"{dataset}-{arch}-"
        jobs = sorted(k for k in training_evidence if k.startswith(prefix))
        if not jobs:
            raise ValueError(f"Missing alignment curves for {group}")
        seeds = sorted({training_evidence[j]["record"]["seed"] for j in jobs})
        grouped[group] = {}
        for variant in ("proxy", "purifier", "full"):
            curve_key = f"{variant}_alignment.json.gz"
            epochs = [p["epoch"] for p in training_evidence[jobs[0]]["curves"][curve_key]["points"]]
            series = {}
            for field, scale in (("loss", 1.0), ("instance", 1.0), ("kl", 0.001)):
                means, sds = [], []
                for idx in range(len(epochs)):
                    seed_vals = []
                    for seed in seeds:
                        seed_jobs = [j for j in jobs if training_evidence[j]["record"]["seed"] == seed]
                        seed_vals.append(statistics.mean(
                            scale * training_evidence[j]["curves"][curve_key]["points"][idx][field]
                            for j in seed_jobs
                        ))
                    m, s = mean_sd(seed_vals)
                    means.append(m)
                    sds.append(s)
                series[field] = {"mean": means, "seed_sd": sds}
            grouped[group][variant] = {"epochs": epochs, "series": series}
    return grouped


def plot_alignment_objective(alignment_obj, curves, output_path):
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.9))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.835, bottom=0.125, hspace=0.46, wspace=0.25)

    for col, group in enumerate(GROUPS):
        # Row 1: Evaluation-mode J = MSE + 0.001 * KL on nontraining nodes
        ax = axes[0, col]
        nt = alignment_obj["groups"][group]["nontrain"]
        entries = [
            ("No-KL", nt["noKL_trained"]),
            ("Full", nt["full_trained"]),
            ("Const.\nmean", nt["constant_baseline"]),
        ]
        x = np.arange(len(entries))
        mses = [e[1]["mse"]["mean"] for e in entries]
        w_kls = [0.001 * e[1]["kl"]["mean"] for e in entries]
        totals = [e[1]["joint"]["mean"] for e in entries]
        sds = [e[1]["joint"]["sample_sd"] for e in entries]

        ax.bar(x, mses, width=0.56, color="#0072B2", label="Per-node MSE", zorder=3)
        ax.bar(x, w_kls, width=0.56, bottom=mses, color="#D55E00", label="0.001 × KL", zorder=3)
        ax.errorbar(x, totals, yerr=sds, fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3.5, zorder=4)
        base_mse = nt["constant_baseline"]["mse"]["mean"]
        ax.axhline(base_mse, color="#444444", linestyle="--", linewidth=1.0, zorder=2,
                   label="Const. baseline MSE")

        ymax = max(t + s for t, s in zip(totals, sds))
        ax.set_ylim(0, ymax * 1.34)
        for xi, tot, sd in zip(x, totals, sds):
            ax.text(xi, tot + sd + ymax * 0.03, f"{tot:.2f}", ha="center", va="bottom",
                    fontsize=9.5, fontweight="bold", color="#222222")

        delta = nt["full_minus_noKL_joint"]
        ax.text(0.97, 0.96, f"Full − No-KL\nΔJ = {delta['mean']:+.2f} ({delta['negative']}/5 < 0)",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.4,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f6f8fa", "edgecolor": "#d0d7de"})
        ax.set_xticks(x, [e[0] for e in entries], fontsize=9.5)
        ax.set_title(TITLES[group], loc="left", fontweight="bold", fontsize=11.5, pad=8)
        if col == 0:
            ax.set_ylabel("Eval-mode J = MSE + 0.001·KL\n(nontraining nodes)", fontsize=10)
        ax.grid(axis="y", alpha=0.18, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)

        # Row 2: 200-epoch training-mode alignment trajectories (log scale)
        ax2 = axes[1, col]
        gcurve = curves[group]
        line_specs = [
            ("proxy", "loss", "Proxy (MSE)", "#CC79A7", "-", 1.7),
            ("purifier", "loss", "No-KL (MSE)", "#E69F00", "-", 1.8),
            ("full", "loss", "Full (total)", "#0072B2", "-", 2.1),
            ("full", "instance", "Full (MSE)", "#56B4E9", "--", 1.5),
            ("full", "kl", "Full (0.001·KL)", "#D55E00", ":", 1.8),
        ]
        for variant, field, label, color, ls, lw in line_specs:
            epochs = np.asarray(gcurve[variant]["epochs"])
            m = np.asarray(gcurve[variant]["series"][field]["mean"])
            s = np.asarray(gcurve[variant]["series"][field]["seed_sd"])
            ax2.plot(epochs, m, label=label, color=color, linestyle=ls, linewidth=lw, zorder=3)
            if variant in ("proxy", "purifier", "full") and field == "loss":
                low = np.maximum(m - s, 1e-3)
                ax2.fill_between(epochs, low, m + s, color=color, alpha=0.12, zorder=2)

        train_base_mse = alignment_obj["groups"][group]["train"]["constant_baseline"]["mse"]["mean"]
        ax2.axhline(train_base_mse, color="#444444", linestyle="--", linewidth=1.0, zorder=2,
                    label="Train const.-mean MSE")
        ax2.set_yscale("log")
        ax2.set_xlim(1, 205)
        ax2.set_ylim(0.55, 1300)
        ax2.set_xticks([1, 50, 100, 150, 200])
        ax2.set_xlabel("Alignment epoch", fontsize=9.5)
        if col == 0:
            ax2.set_ylabel("Train-mode loss (log scale)", fontsize=10)
        ax2.grid(True, which="major", alpha=0.18, zorder=0)
        ax2.spines[["top", "right"]].set_visible(False)

        end_full = gcurve["full"]["series"]["loss"]["mean"][-1]
        end_proxy = gcurve["proxy"]["series"]["loss"]["mean"][-1]
        ax2.text(198, end_proxy * 1.18, f"{end_proxy:.1f}", ha="right", va="bottom",
                 fontsize=8.5, color="#8a4b6d", fontweight="bold")
        ax2.text(198, end_full * 1.15, f"{end_full:.2f}", ha="right", va="bottom",
                 fontsize=8.5, color="#005587", fontweight="bold")

    h1, l1 = axes[0, 0].get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.5, 0.922), ncol=3, frameon=False, fontsize=9.5)
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h2, l2, loc="upper center", bbox_to_anchor=(0.5, 0.455), ncol=6, frameon=False, fontsize=9)

    fig.suptitle("Alignment objective tradeoff (eval mode) and 200-epoch training trajectories",
                 fontsize=15.5, fontweight="bold", y=0.975)
    fig.text(
        0.5, 0.02,
        "Top: Evaluation mode (dropout off) on nontraining nodes, mean ± seed SD; constant-baseline KL uses fixed ε = 1e-6 "
        "(robustness untested). Train pool shows the same Full < No-KL pattern (39/40 group/pool/seed cells).\n"
        "Bottom: Logged training-mode losses before each optimizer step (51 sampled epochs; WikiCS averages 20 splits per seed first). "
        "Curves still fall at epoch 200; this fixed schedule does not establish convergence.",
        ha="center", fontsize=8.8, color="#333333",
    )
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_wikics_class_shift(diagnostics, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), sharey="row")
    fig.subplots_adjust(left=0.145, right=0.975, top=0.825, bottom=0.105, hspace=0.40, wspace=0.16)

    wikics_groups = ("wikics/gcn", "wikics/sage")
    for row, group in enumerate(wikics_groups):
        grp = diagnostics["groups"][group]
        comp = grp["comparisons"]["full_minus_probe"]["test"]
        per_class = comp["per_class"]
        supports = {cls: grp["per_class"]["full"]["test"][cls]["support"]["seed_means"]["mean"]
                    for cls in per_class}
        ordered = sorted(per_class, key=lambda c: (supports[c], int(c)))

        y = np.arange(len(ordered))
        ylabels = [f"Class {c}  (n={int(round(supports[c])):,})" for c in ordered]

        # Left column: F1 change
        ax_f1 = axes[row, 0]
        f1_means = [per_class[c]["metric_differences"]["f1"]["seed_means"]["mean"] for c in ordered]
        f1_sds = [per_class[c]["metric_differences"]["f1"]["seed_means"]["sample_sd"] for c in ordered]
        f1_colors = ["#009E73" if m >= 0 else "#D55E00" for m in f1_means]

        ax_f1.barh(y, f1_means, xerr=f1_sds, color=f1_colors, alpha=0.88, height=0.66,
                   error_kw={"ecolor": "#222222", "elinewidth": 1.1, "capsize": 3}, zorder=3)
        ax_f1.axvline(0, color="#444444", linewidth=1.0, zorder=4)
        ax_f1.axhline(2.5, color="#888888", linestyle=":", linewidth=1.0, zorder=2)
        ax_f1.axhline(5.5, color="#888888", linestyle=":", linewidth=1.0, zorder=2)

        f1_lim = max(abs(m) + s for m, s in zip(f1_means, f1_sds))
        ax_f1.set_xlim(-f1_lim * 1.40, f1_lim * 1.40)
        for yi, m, s in zip(y, f1_means, f1_sds):
            lbl = fmt_signed(m, 3)
            if m >= 0:
                ax_f1.text(m + s + f1_lim * 0.04, yi, lbl, va="center", ha="left", fontsize=8.8, color="#1a1a1a")
            else:
                ax_f1.text(m - s - f1_lim * 0.04, yi, lbl, va="center", ha="right", fontsize=8.8, color="#1a1a1a")

        tot_f1 = comp["metrics"]["macro_f1"]["seed_means"]
        ax_f1.set_yticks(y, ylabels, fontsize=9.5)
        ax_f1.invert_yaxis()
        ax_f1.set_title(
            f"{TITLES[group]} · Per-class F1 change\n"
            f"Overall ΔMacro-F1 = {tot_f1['mean']:+.4f} ({tot_f1['positive']}/5 seeds > 0)",
            loc="left", fontweight="bold", fontsize=10.5, pad=8, linespacing=1.35,
        )
        if row == 1:
            ax_f1.set_xlabel("F1 difference (Full − Frozen probe, 0–1 scale)", fontsize=9.5)
        ax_f1.grid(axis="x", alpha=0.18, zorder=0)
        ax_f1.spines[["top", "right"]].set_visible(False)

        # Right column: Mean net correct nodes per split/seed
        ax_n = axes[row, 1]
        net_means, net_sds = [], []
        for c in ordered:
            disc = per_class[c]["discordance"]
            a_ps = disc["a_correct_b_wrong"]["per_seed"]
            b_ps = disc["a_wrong_b_correct"]["per_seed"]
            diffs = [a_ps[s] - b_ps[s] for s in sorted(a_ps)]
            m, sd = mean_sd(diffs)
            net_means.append(m)
            net_sds.append(sd)
        n_colors = ["#009E73" if m >= 0 else "#D55E00" for m in net_means]

        ax_n.barh(y, net_means, xerr=net_sds, color=n_colors, alpha=0.88, height=0.66,
                  error_kw={"ecolor": "#222222", "elinewidth": 1.1, "capsize": 3}, zorder=3)
        ax_n.axvline(0, color="#444444", linewidth=1.0, zorder=4)
        ax_n.axhline(2.5, color="#888888", linestyle=":", linewidth=1.0, zorder=2)
        ax_n.axhline(5.5, color="#888888", linestyle=":", linewidth=1.0, zorder=2)

        n_lim = max(abs(m) + s for m, s in zip(net_means, net_sds))
        ax_n.set_xlim(-n_lim * 1.32, n_lim * 1.32)
        for yi, m, s in zip(y, net_means, net_sds):
            lbl = fmt_signed(m, 1)
            if m >= 0:
                ax_n.text(m + s + n_lim * 0.035, yi, lbl, va="center", ha="left", fontsize=8.8, color="#1a1a1a")
            else:
                ax_n.text(m - s - n_lim * 0.035, yi, lbl, va="center", ha="right", fontsize=8.8, color="#1a1a1a")

        tot_acc = comp["metrics"]["accuracy_pp"]["seed_means"]
        ax_n.set_title(
            f"{TITLES[group]} · Mean net correct nodes per split\n"
            f"Overall ΔAccuracy = {tot_acc['mean']:+.2f} pp ({tot_acc['positive']}/5 seeds > 0)",
            loc="left", fontweight="bold", fontsize=10.5, pad=8, linespacing=1.35,
        )
        if row == 1:
            ax_n.set_xlabel("Mean net test nodes per split (Full right/Probe wrong − Full wrong/Probe right)", fontsize=9.5)
        ax_n.grid(axis="x", alpha=0.18, zorder=0)
        ax_n.spines[["top", "right"]].set_visible(False)

        for ty, label in ((1.0, "Smallest\n(n < 300)"), (4.0, "Mid-size"), (7.5, "Largest\n(n > 700)")):
            ax_n.text(0.985, ty, label, transform=ax_n.get_yaxis_transform(),
                      ha="right", va="center", fontsize=8.4, color="#666666", style="italic")

    fig.suptitle("WikiCS per-class shift: Full minus Frozen Probe (ordered by class support)",
                 fontsize=15.5, fontweight="bold", y=0.965)
    fig.text(
        0.5, 0.915,
        "Rarest classes (0, 6, 8) consistently gain F1 and correct predictions on both backbones, while large classes drive accuracy loss",
        ha="center", fontsize=10.5, color="#333333",
    )
    fig.text(
        0.5, 0.018,
        "Descriptive post-hoc diagnostics from validation-selected saved predictions (5 seeds × 20 splits; splits averaged within seed first). "
        "Bars show mean ± seed SD; green favors Full, orange favors Frozen probe.\n"
        "Classes 3 and 4 gain slightly more true positives than they lose, yet lose F1 because extra false positives lower their precision.",
        ha="center", fontsize=8.8, color="#333333",
    )
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_selected_overview(fresh_summary, followup_summary, diagnostics, output_path):
    fig, axes = plt.subplots(2, 4, figsize=(15.8, 8.9))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.835, bottom=0.12, hspace=0.46, wspace=0.26)

    # Carefully tuned (dx, dy) point offsets + optional leader lines so zero labels collide
    label_specs = {
        "cora/gcn": {
            "joint": (-12, -24, True),
            "probe": (-6, 22, True),
            "proxy": (-24, 30, True),
            "purifier": (24, -24, True),
            "full": (24, 26, True),
        },
        "cora/sage": {
            "joint": (26, -22, True),
            "probe": (-16, -24, True),
            "proxy": (26, 12, True),
            "purifier": (-22, 24, True),
            "full": (14, 30, True),
        },
        "wikics/gcn": {
            "joint": (14, -22, True),
            "probe": (-20, -24, True),
            "proxy": (14, 14, True),
            "purifier": (12, -2, False),
            "full": (-12, 14, False),
        },
        "wikics/sage": {
            "joint": (10, -14, False),
            "probe": (-14, 14, True),
            "proxy": (-14, 10, False),
            "purifier": (10, -4, False),
            "full": (-8, -20, False),
        },
    }

    for col, group in enumerate(GROUPS):
        # Row 1: Accuracy vs Macro-F1
        ax = axes[0, col]
        fgrp = fresh_summary["groups"][group]["variants"]
        xs, ys, xerrs, yerrs = [], [], [], []
        for v in VARIANTS:
            acc = fgrp[v]["accuracy_percent"]
            f1 = fgrp[v]["macro_f1"]
            xs.append(acc["mean"])
            ys.append(f1["mean"])
            xerrs.append(acc["sd"])
            yerrs.append(f1["sd"])
            ax.errorbar(
                acc["mean"], f1["mean"], xerr=acc["sd"], yerr=f1["sd"],
                fmt=VARIANT_MARKERS[v], color=VARIANT_COLORS[v], markersize=7.5,
                elinewidth=1.2, capsize=2.8, alpha=0.92, label=VARIANT_LABELS[v], zorder=4,
            )
            dx, dy, use_arrow = label_specs[group][v]
            ha = "left" if dx >= 0 else "right"
            va = "bottom" if dy >= 0 else "top"
            arrow = {"arrowstyle": "-", "color": VARIANT_COLORS[v], "lw": 0.9, "alpha": 0.75} if use_arrow else None
            ax.annotate(
                VARIANT_LABELS[v], (acc["mean"], f1["mean"]),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=8.6, fontweight="bold", color=VARIANT_COLORS[v],
                ha=ha, va=va, arrowprops=arrow, zorder=5,
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            )

        xmin = min(x - e for x, e in zip(xs, xerrs))
        xmax = max(x + e for x, e in zip(xs, xerrs))
        ymin = min(y - e for y, e in zip(ys, yerrs))
        ymax = max(y + e for y, e in zip(ys, yerrs))
        xpad = max(0.28, (xmax - xmin) * 0.44)
        ypad = max(0.0034, (ymax - ymin) * 0.38)
        ax.set_xlim(xmin - xpad, xmax + xpad)
        ax.set_ylim(ymin - ypad * 1.15, ymax + ypad)

        tscores = followup_summary["groups"][group]["selected_pipelines"]["control/teacher"]["scores"]["test"]
        t_acc = 100.0 * tscores["accuracy"]["seed_means"]["mean"]
        t_f1 = tscores["macro_f1"]["seed_means"]["mean"]
        ax.text(
            0.03, 0.035,
            f"Teacher-only MiniLM (off-scale):\n{t_acc:.2f}% acc · {t_f1:.3f} F1",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.0, color="#444444",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f6f8fa", "edgecolor": "#d0d7de"},
        )

        ax.set_title(TITLES[group], loc="left", fontweight="bold", fontsize=11.5, pad=8)
        ax.set_xlabel("Test accuracy (%) · mean ± seed SD", fontsize=9.2)
        if col == 0:
            ax.set_ylabel("Macro-F1 (0–1) · mean ± seed SD", fontsize=9.8)
        ax.grid(True, alpha=0.18, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)

        # Row 2: Warm full-graph inference latency (median ms, Q1–Q3 IQR)
        ax2 = axes[1, col]
        dgrp = diagnostics["groups"][group]
        y_pos = np.arange(len(VARIANTS))
        meds, q1s, q3s = [], [], []
        for v in VARIANTS:
            t = dgrp["timing"][v]["all_jobs"]
            meds.append(t["median"])
            q1s.append(t["q1"])
            q3s.append(t["q3"])
        xerr_low = [max(0.0, m - q1) for m, q1 in zip(meds, q1s)]
        xerr_high = [max(0.0, q3 - m) for m, q3 in zip(meds, q3s)]
        colors = [VARIANT_COLORS[v] for v in VARIANTS]

        ax2.barh(y_pos, meds, color=colors, alpha=0.88, height=0.60, zorder=3)
        ax2.errorbar(meds, y_pos, xerr=[xerr_low, xerr_high], fmt="none",
                     ecolor="#222222", elinewidth=1.2, capsize=3, zorder=4)
        max_lat = max(q3s)
        ax2.set_xlim(0, max_lat * 1.42)
        for yi, m, q3 in zip(y_pos, meds, q3s):
            ax2.text(q3 + max_lat * 0.03, yi, f"{m:.2f} ms", va="center", ha="left", fontsize=8.8, color="#222222")

        pt = dgrp["paired_timing"]["full_minus_probe"]["difference_ms"]["all_jobs"]
        probe_med = dgrp["timing"]["probe"]["all_jobs"]["median"]
        pct = 100.0 * pt["median"] / probe_med
        ax2.set_title(
            f"Paired Full − Probe: {pt['median']:+.2f} ms ({pct:+.0f}%)",
            loc="left", fontsize=9.6, color="#333333", pad=6,
        )
        ax2.set_yticks(y_pos)
        if col == 0:
            ax2.set_yticklabels([VARIANT_LABELS[v] for v in VARIANTS], fontsize=9.5)
        else:
            ax2.set_yticklabels([])
        ax2.invert_yaxis()
        ax2.set_xlabel("Warm forward pass (median ms, Q1–Q3 IQR)", fontsize=9.2)
        ax2.grid(axis="x", alpha=0.18, zorder=0)
        ax2.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.922), ncol=5, frameon=False, fontsize=9.8)
    fig.suptitle("Validation-selected models: Accuracy vs Macro-F1, teacher context, and inference latency",
                 fontsize=15.5, fontweight="bold", y=0.975)
    fig.text(
        0.5, 0.02,
        "Top: Validation-selected test Accuracy vs Macro-F1 (mean ± sample SD across five seed means; WikiCS averages 20 splits per seed first). "
        "Teacher-only MiniLM requires teacher vectors at inference and sits 4–6 accuracy points below all graph pipelines.\n"
        "Bottom: Warm teacher-free full-graph forward-pass latency across saved runs (median with Q1–Q3 IQR; excludes teacher encoding and I/O). "
        "Dispersion reflects run conditions, not an independent hardware noise floor.",
        ha="center", fontsize=8.8, color="#333333",
    )
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def generate_all(repo_root, output_dir):
    repo_root, output_dir = Path(repo_root), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError("Use a new figure output directory")

    inputs = {
        "fresh_summary": repo_root / "experiments/results/fresh-2026-11-27/summary.json",
        "training_evidence": repo_root / "experiments/results/fresh-2026-11-27/training_evidence.json.gz",
        "followup_summary": repo_root / "experiments/results/followup-2026-11-28/summary.json.gz",
        "saved_diagnostics": repo_root / "experiments/results/followup-2026-11-28/saved/diagnostics.json.gz",
        "alignment_objective": repo_root / "experiments/alignment-objective-2026-11-28.json",
    }
    fresh_summary = read_json(inputs["fresh_summary"])
    training_evidence = read_json(inputs["training_evidence"])
    followup_summary = read_json(inputs["followup_summary"])
    diagnostics = read_json(inputs["saved_diagnostics"])
    alignment_obj = read_json(inputs["alignment_objective"])

    curves = aggregate_alignment_curves(training_evidence)

    output_dir.mkdir(parents=True)
    outputs = (
        ("alignment_objective.png", lambda p: plot_alignment_objective(alignment_obj, curves, p)),
        ("wikics_class_shift.png", lambda p: plot_wikics_class_shift(diagnostics, p)),
        ("selected_overview.png", lambda p: plot_selected_overview(fresh_summary, followup_summary, diagnostics, p)),
    )
    for filename, fn in outputs:
        fn(output_dir / filename)

    receipt = {
        "script_sha256": sha256(Path(__file__)),
        "matplotlib": matplotlib.__version__,
        "inputs": {name: {"path": path.relative_to(repo_root).as_posix(), "sha256": sha256(path)}
                   for name, path in inputs.items()},
        "files": {filename: sha256(output_dir / filename) for filename, _ in outputs},
    }
    (output_dir / "figures.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate_all(args.repo_root, args.output)
