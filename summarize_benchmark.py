"""Build descriptive paired summaries from a complete fresh benchmark matrix."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

VARIANTS = ("joint", "probe", "proxy", "purifier", "full")
DATASET_NAMES = {"cora": "Cora", "wikics": "WikiCS"}
LABELS = {
    "joint": "Joint backbone", "probe": "Frozen backbone + fresh head",
    "proxy": "Proxy only", "purifier": "Purifier without KL", "full": "Full model",
}
# Float32 F1 divides and averages up to ten classes; its conservative error
# bound is below 1e-6. Accuracy needs one rounded division; counts are exact.
METRIC_TOLERANCES = {"accuracy": 1e-7, "macro_f1": 1e-6, "n_nodes": 0}


def mean_sd(values):
    values = list(values)
    return {"mean": statistics.mean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values)}


def expected_keys(config):
    return {(dataset, split, seed, architecture, variant)
            for dataset, spec in config["datasets"].items()
            for split in spec["splits"] for seed in spec["seeds"]
            for architecture in config["architectures"] for variant in VARIANTS}


def verify_predictions(root, results):
    """Recompute each score with NumPy from saved predictions, independently of training."""
    import numpy as np
    checked = []
    root = Path(root).resolve()
    for record in results["records"]:
        path = (root / record["predictions_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Prediction artifact must be inside the run directory")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if record.get("predictions_sha256") != digest:
            raise ValueError(f"Prediction hash mismatch: {path.name}")
        with np.load(path, allow_pickle=False) as values:
            logits, labels, mask = values["logits"], values["labels"], values["test_mask"]
            if (logits.ndim != 2 or not np.isfinite(logits).all() or labels.shape != logits.shape[:1]
                    or mask.shape != labels.shape or mask.dtype != bool or not mask.any()
                    or not np.array_equal(values["node_index"], np.arange(len(labels)))):
                raise ValueError("Invalid prediction rows, labels, logits, or mask")
            predicted = logits.argmax(axis=1)
            if not np.array_equal(predicted, values["predictions"]):
                raise ValueError("Saved predictions differ from logits")
            truth, pred = labels[mask], predicted[mask]
            classes = logits.shape[1]
            if np.any(truth < 0) or np.any(truth >= classes):
                raise ValueError("Invalid held-out class index")
            confusion = np.bincount(truth*classes+pred, minlength=classes**2).reshape(classes, classes)
            denominators = confusion.sum(0)+confusion.sum(1)
            f1 = np.divide(2*confusion.diagonal(), denominators,
                           out=np.zeros(classes, dtype=float), where=denominators != 0).mean()
            recomputed = {"accuracy": float(np.mean(truth == pred)), "macro_f1": float(f1),
                          "n_nodes": int(mask.sum())}
            for metric, value in recomputed.items():
                if (not math.isfinite(record["test"][metric]) or
                        abs(record["test"][metric]-value) > METRIC_TOLERANCES[metric]):
                    raise ValueError(f"Metric mismatch: {path.name} / {metric}")
            checked.append({"predictions_path": record["predictions_path"], "sha256": digest,
                            "metrics": recomputed})
    return {"status": "passed", "records_checked": len(checked), "metric_tolerances": METRIC_TOLERANCES,
            "method": "Independent NumPy confusion matrices from hashed per-node logits and labels",
            "records": checked}


def summarize(results, config):
    """Average splits within each seed; never treat overlapping splits as IID."""
    indexed = {}
    for record in results["records"]:
        key = tuple(record[k] for k in ("dataset", "split", "seed", "architecture", "variant"))
        if key in indexed:
            raise ValueError(f"Duplicate result: {key}")
        indexed[key] = record
    expected = expected_keys(config)
    if set(indexed) != expected:
        raise ValueError(f"Incomplete or unexpected matrix: missing={len(expected-set(indexed))}, "
                         f"extra={len(set(indexed)-expected)}")
    groups = {}
    for dataset, spec in config["datasets"].items():
        for architecture in config["architectures"]:
            group = {"dataset": dataset, "architecture": architecture,
                     "seeds": spec["seeds"], "splits": spec["splits"],
                     "variants": {}, "paired_differences_pp": {}}
            for variant in VARIANTS:
                rows = [indexed[(dataset, split, seed, architecture, variant)]
                        for seed in spec["seeds"] for split in spec["splits"]]
                seed_means = {}
                for seed in spec["seeds"]:
                    seed_rows = [r for r in rows if r["seed"] == seed]
                    seed_means[str(seed)] = {
                        metric: statistics.mean(r["test"][metric] for r in seed_rows)
                        for metric in ("accuracy", "macro_f1")}
                split_means = {
                    str(split): statistics.mean(r["test"]["accuracy"] for r in rows if r["split"] == split)
                    for split in spec["splits"]}
                group["variants"][variant] = {
                    "accuracy_percent": mean_sd(100*v["accuracy"] for v in seed_means.values()),
                    "macro_f1": mean_sd(v["macro_f1"] for v in seed_means.values()),
                    "seed_means": seed_means, "split_mean_accuracy": split_means,
                    "split_mean_accuracy_percent": mean_sd(100*v for v in split_means.values()),
                    "stopped_at_limit": sum(bool(r["stopped_at_limit"]) for r in rows),
                    "best_epoch_at_limit": sum(bool(r["best_epoch_at_limit"]) for r in rows),
                    "runs": len(rows),
                    "latency_ms": mean_sd(r["latency"]["median_ms"] for r in rows),
                    "selected_learning_rates": sorted({r["head_lr"] for r in rows if r.get("head_lr") is not None}),
                }
            for a, b in (("full", "joint"), ("full", "probe"), ("full", "proxy"),
                         ("full", "purifier"), ("proxy", "probe")):
                per_seed = {}
                per_split = {}
                for seed in spec["seeds"]:
                    per_seed[str(seed)] = statistics.mean(
                        100*(indexed[(dataset, split, seed, architecture, a)]["test"]["accuracy"]-
                             indexed[(dataset, split, seed, architecture, b)]["test"]["accuracy"])
                        for split in spec["splits"])
                for split in spec["splits"]:
                    per_split[str(split)] = statistics.mean(
                        100*(indexed[(dataset, split, seed, architecture, a)]["test"]["accuracy"]-
                             indexed[(dataset, split, seed, architecture, b)]["test"]["accuracy"])
                        for seed in spec["seeds"])
                group["paired_differences_pp"][f"{a}_minus_{b}"] = {
                    **mean_sd(per_seed.values()), "per_seed": per_seed, "per_split": per_split,
                    "split_mean_difference": mean_sd(per_split.values()),
                    "positive_seed_means": sum(value > 0 for value in per_seed.values()),
                    "positive_split_means": sum(value > 0 for value in per_split.values())}
            groups[f"{dataset}/{architecture}"] = group
    return {"schema_version": 1, "record_count": len(indexed), "groups": groups,
            "uncertainty": "Descriptive sample SD across seed means. Each WikiCS seed mean averages all configured splits. "
                           "Splits share a graph and test nodes; these are not independent datasets. "
                           "No significance or population-generalization claim is made."}


def report_markdown(summary):
    lines = ["# Fresh Cora and WikiCS results", "", summary["uncertainty"], "",
             "Accuracy uses percent. Paired differences use percentage points. Macro-F1 uses the 0–1 scale.", ""]
    for group in summary["groups"].values():
        lines.extend([f"## {DATASET_NAMES[group['dataset']]} / {group['architecture'].upper()}", "",
                      f"{len(group['seeds'])} seeds × {len(group['splits'])} splits per variant.", "",
                      "| Model | Accuracy, mean ± SD | Macro-F1, mean ± SD | Head rate | Selected epoch at limit | Training reached limit | Mean of run medians, ms |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for name, item in group["variants"].items():
            acc, f1 = item["accuracy_percent"], item["macro_f1"]
            rates = ", ".join(f"{rate:g}" for rate in item["selected_learning_rates"]) or "—"
            lines.append(f"| {LABELS[name]} | {acc['mean']:.2f} ± {acc['sd']:.2f} | "
                         f"{f1['mean']:.4f} ± {f1['sd']:.4f} | {rates} | {item['best_epoch_at_limit']}/{item['runs']} | "
                         f"{item['stopped_at_limit']}/{item['runs']} | {item['latency_ms']['mean']:.3f} |")
        lines.extend(["", "| Paired comparison | Mean ± SD, percentage points |", "|---|---:|"])
        for name, item in group["paired_differences_pp"].items():
            a, b = name.split("_minus_")
            lines.append(f"| {LABELS[a]} minus {LABELS[b]} | {item['mean']:+.2f} ± {item['sd']:.2f} |")
        lines.append("")
    lines.extend(["## Interpretation limits", "",
                  "MiniLM is a small sentence encoder. These runs adapt the method; they do not reproduce the paper's Vicuna teacher.",
                  "Graph features and edges remain transductive. Teacher alignment uses training nodes only.",
                  "Past test results informed the follow-up questions. The new configuration is fixed before this run's test evaluation.",
                  "Reaching an epoch limit remains a budget constraint, even when the best checkpoint precedes that limit.",
                  "The limit columns describe backbone training for the joint model and classifier training for the other variants.",
                  "Alignment uses a fixed 200-epoch schedule. This study does not establish optimal alignment settings or full convergence.",
                  "Inference timings cover a warm full-graph forward pass without the teacher, data loading, or preprocessing.",
                  "A linear proxy followed by a linear head adds no linear expressivity. Gains alone do not establish transfer of teacher knowledge.",
                  "Cora uses the same validation mask for epoch and learning-rate selection; WikiCS uses separate official masks.",
                  "These results do not reproduce the separate RelBench experiment.", ""])
    return "\n".join(lines)


def plot_summary(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = list(summary["groups"].values())
    fig, axes = plt.subplots(len(groups), 2, figsize=(11, 3.1*len(groups)), squeeze=False)
    colors = ["#63758a", "#647e9c", "#378e94", "#b6814a", "#4858a8"]
    for row, group in enumerate(groups):
        ax = axes[row, 0]
        labels = ["Joint", "Frozen probe", "Proxy", "No KL", "Full"]
        means = [group["variants"][v]["accuracy_percent"]["mean"] for v in VARIANTS]
        errors = [group["variants"][v]["accuracy_percent"]["sd"] for v in VARIANTS]
        for index, (label, mean, error, color) in enumerate(zip(labels[::-1], means[::-1], errors[::-1], colors[::-1])):
            ax.errorbar(mean, index, xerr=error, fmt="o", color=color, capsize=3)
        ax.set_yticks(range(len(labels)), labels[::-1])
        ax.set_xlim(max(0, min(m-e for m,e in zip(means, errors))-5), min(100, max(m+e for m,e in zip(means, errors))+3))
        ax.set_title(f"{DATASET_NAMES[group['dataset']]} · {group['architecture'].upper()}", loc="left", fontweight="bold")
        ax.set_xlabel("Test accuracy (%) · mean ± seed SD")
        ax.spines[["top", "right"]].set_visible(False)
        paired = axes[row, 1]
        names = ("full_minus_joint", "full_minus_probe", "full_minus_proxy", "full_minus_purifier")
        values = [group["paired_differences_pp"][k] for k in names]
        paired.errorbar([v["mean"] for v in values], range(4), xerr=[v["sd"] for v in values], fmt="o", color="#4858a8", capsize=4)
        paired.axvline(0, color="#888888", linewidth=1)
        paired.set_yticks(range(4), ["Full − joint", "Full − frozen probe", "Full − proxy", "Full − no KL"])
        paired.invert_yaxis()
        paired.set_xlabel("Paired accuracy difference (points) · mean ± seed SD")
        paired.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Fresh training · matched backbones and seeds", fontsize=15, fontweight="bold", y=1)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    root = args.run_dir
    results = json.loads((root/"results.json").read_text())
    config = json.loads((root/"config.json").read_text())
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"),
                                           allow_nan=False).encode()).hexdigest()
    if results.get("config_sha256") != config_hash:
        raise ValueError("Result and configuration hashes differ")
    audit = verify_predictions(root, results)
    summary = summarize(results, config)
    summary["results_sha256"] = hashlib.sha256((root/"results.json").read_bytes()).hexdigest()
    (root/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    (root/"prediction_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n")
    (root/"RESULTS.md").write_text(report_markdown(summary))
    plot_summary(summary, root/"results.png")
    print(f"Summarized {summary['record_count']} complete records in {root}")


if __name__ == "__main__":
    main()
