"""Uncertainty and multi-run summaries for the RelBench purifier ablations.

Two questions this module answers:

* Within one run: is a variant's test ROC-AUC gap to a reference variant
  larger than what resampling the (small) test set would produce by chance?
  ``paired_bootstrap_auc`` resamples test rows with replacement and scores
  every variant on the *same* resample, so the gaps are paired.
* Across runs: does the gap hold up when the backbone checkpoint and the
  purifier/head fitting seed change? ``summarize_runs`` reads each run's
  ``metrics.json`` and reports means, standard deviations and per-run
  paired gaps.

Only NumPy and scikit-learn are needed, so this can be tested and run on a
machine without PyTorch or RelBench.
"""

import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def paired_bootstrap_auc(labels, predictions, reference, *, n_resamples=2000, seed=0,
                         confidence=0.95):
    """Paired bootstrap of ROC-AUC differences against ``reference``.

    Arguments:
        labels: Binary test labels, shape ``[n]``.
        predictions: Mapping from variant name to scores, each shape ``[n]``.
        reference: Variant name every other variant is compared with.

    Returns a dict keyed by variant with the point AUC and, for non-reference
    variants, the observed difference, a percentile confidence interval, and
    ``fraction_not_better``: the share of resamples where the variant did not
    beat the reference (a rough one-sided p-value).
    """
    labels = np.asarray(labels).astype(int).reshape(-1)
    if reference not in predictions:
        raise KeyError(f"Reference variant {reference!r} has no predictions")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Bootstrap needs both classes in the test labels")
    scores = {name: np.asarray(values, dtype=float).reshape(-1)
              for name, values in predictions.items()}
    for name, values in scores.items():
        if values.shape != labels.shape:
            raise ValueError(f"{name} has {values.size} scores for {labels.size} labels")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    rng = np.random.default_rng(seed)
    observed = {name: float(roc_auc_score(labels, values)) for name, values in scores.items()}
    differences = {name: [] for name in scores if name != reference}
    used = 0
    for _ in range(n_resamples):
        rows = rng.integers(0, len(labels), len(labels))
        sample = labels[rows]
        if sample.min() == sample.max():
            continue  # AUC is undefined when a resample holds one class.
        used += 1
        base = roc_auc_score(sample, scores[reference][rows])
        for name in differences:
            differences[name].append(roc_auc_score(sample, scores[name][rows]) - base)
    if not used:
        raise RuntimeError("Every bootstrap resample held a single class")

    tail = (1 - confidence) / 2 * 100
    result = {"reference": reference, "n_resamples": used, "confidence": confidence,
              "seed": seed, "variants": {reference: {"test_roc_auc": observed[reference]}}}
    for name, values in differences.items():
        values = np.asarray(values)
        result["variants"][name] = {
            "test_roc_auc": observed[name],
            "difference": observed[name] - observed[reference],
            "ci_low": float(np.percentile(values, tail)),
            "ci_high": float(np.percentile(values, 100 - tail)),
            "fraction_not_better": float(np.mean(values <= 0)),
        }
    return result


def _mean_std(values):
    values = [float(value) for value in values]
    if not values:
        return {"mean": math.nan, "std": math.nan, "n": 0}
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return {"mean": float(np.mean(values)), "std": std, "n": len(values)}


def summarize_runs(reports, references=("frozen_control", "shared_purifier")):
    """Aggregate several frozen-experiment ``metrics.json`` reports.

    Every gap is computed inside a run (same backbone, same embeddings, same
    seed) before averaging, so it is a paired comparison.
    """
    if not reports:
        raise ValueError("No runs to summarize")
    names = []
    for report in reports:
        for name in report["variants"]:
            if name not in names:
                names.append(name)

    summary = {"runs": len(reports),
               "backbones": sorted({str(r.get("backbone_sha256", "?"))[:12] for r in reports}),
               "seeds": sorted({r.get("seed") for r in reports if r.get("seed") is not None}),
               "variants": {}}
    for name in names:
        rows = [r["variants"][name] for r in reports if name in r["variants"]]
        entry = {"test_roc_auc": _mean_std(row["test_roc_auc"] for row in rows),
                 "val_roc_auc": _mean_std(row["val_roc_auc"] for row in rows)}
        for reference in references:
            if reference == name:
                continue
            gaps = [r["variants"][name]["test_roc_auc"] - r["variants"][reference]["test_roc_auc"]
                    for r in reports if name in r["variants"] and reference in r["variants"]]
            if gaps:
                entry[f"gap_vs_{reference}"] = {**_mean_std(gaps),
                                                "runs_better": int(sum(g > 0 for g in gaps))}
        summary["variants"][name] = entry
    return summary


def load_reports(root):
    """Read every frozen-experiment ``metrics.json`` under ``root``."""
    reports = []
    for path in sorted(Path(root).rglob("metrics.json")):
        report = json.loads(path.read_text())
        if "variants" in report:  # Skips backbone-training reports.
            report["_path"] = str(path)
            reports.append(report)
    return reports


def format_markdown(summary, references=("frozen_control", "shared_purifier")):
    """Render ``summarize_runs`` output as a Markdown table."""
    def cell(stats, digits=4):
        if not stats or not stats["n"]:
            return "–"
        return f"{stats['mean']:.{digits}f} ± {stats['std']:.{digits}f}"

    header = ["Variant", "Test ROC-AUC", "Val ROC-AUC"]
    header += [f"Gap vs {ref} (runs better)" for ref in references]
    lines = [f"Runs: {summary['runs']} · backbones: {len(summary['backbones'])} · "
             f"fitting seeds: {len(summary['seeds'])} · values are mean ± sample std",
             "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, entry in summary["variants"].items():
        row = [name, cell(entry["test_roc_auc"]), cell(entry["val_roc_auc"])]
        for ref in references:
            gap = entry.get(f"gap_vs_{ref}")
            row.append(f"{gap['mean']:+.4f} ± {gap['std']:.4f} ({gap['runs_better']}/{gap['n']})"
                       if gap else "–")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"
