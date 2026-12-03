"""Descriptive diagnostics of saved predictions and logs; no model execution."""
import argparse
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics

import numpy as np

VARIANTS = ("joint", "probe", "proxy", "purifier", "full")
PAIRS = (("full", "probe"), ("full", "proxy"), ("full", "purifier"),
         ("purifier", "proxy"), ("proxy", "probe"))
MASKS = {"validation": "val_mask", "test": "test_mask"}


def describe(values):
    """Describe every observation; undefined values invalidate aggregate statistics."""
    values = list(values)
    missing = sum(x is None for x in values)
    result = {"n": len(values), "undefined": missing}
    fields = ("mean", "sample_sd", "median", "min", "max", "q1", "q3", "iqr",
              "positive", "zero", "negative")
    if not values or missing:
        return {**result, **dict.fromkeys(fields)}
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Non-finite diagnostic value")
    q1, q3 = np.quantile(values, [.25, .75], method="linear")
    return {**result, "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "median": statistics.median(values), "min": min(values), "max": max(values),
            "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1),
            "positive": sum(x > 0 for x in values), "zero": sum(x == 0 for x in values),
            "negative": sum(x < 0 for x in values)}


def hierarchy(grid, seeds, splits):
    """Keep the entire paired grid; average splits within each seed first."""
    expected = {(seed, split) for seed in seeds for split in splits}
    if set(grid) != expected:
        raise ValueError("Incomplete diagnostic seed/split grid")
    mean = lambda values: describe(values)["mean"]
    per_seed = {str(seed): mean(grid[seed, split] for split in splits) for seed in seeds}
    per_split = {str(split): mean(grid[seed, split] for seed in seeds) for split in splits}
    return {"per_seed": per_seed, "seed_means": describe(per_seed.values()),
            "per_split": per_split, "split_means": describe(per_split.values()),
            "all_jobs": describe(grid.values())}


def class_metrics(labels, predictions, classes):
    """Numeric class IDs; undefined precision/recall remain null, not zero."""
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    if (labels.ndim != 1 or predictions.shape != labels.shape or not len(labels)
            or labels.dtype.kind not in "iu" or predictions.dtype.kind not in "iu"
            or np.any(labels < 0) or np.any(labels >= classes)
            or np.any(predictions < 0) or np.any(predictions >= classes)):
        raise ValueError("Invalid class predictions")
    confusion = np.bincount(labels.astype(np.int64) * classes + predictions,
                            minlength=classes * classes).reshape(classes, classes)
    output = []
    for cls in range(classes):
        tp = int(confusion[cls, cls])
        support, predicted = int(confusion[cls].sum()), int(confusion[:, cls].sum())
        output.append({"class_id": cls, "support": support, "predicted": predicted,
                       "true_positive": tp, "false_positive": predicted - tp,
                       "false_negative": support - tp,
                       "precision": tp / predicted if predicted else None,
                       "recall": tp / support if support else None,
                       "f1": 2 * tp / (support + predicted) if support + predicted else 0.0})
    return output


def discordance(labels, a, b):
    """Directions refer to comparison A minus B, not to training chronology."""
    labels, a, b = np.asarray(labels), np.asarray(a), np.asarray(b)
    if a.shape != labels.shape or b.shape != labels.shape:
        raise ValueError("Unpaired prediction arrays")
    ac, bc = a == labels, b == labels
    return {"a_correct_b_wrong": int(np.sum(ac & ~bc)),
            "a_wrong_b_correct": int(np.sum(~ac & bc)),
            "both_correct": int(np.sum(ac & bc)), "both_wrong": int(np.sum(~ac & ~bc)),
            "prediction_disagreements": int(np.sum(a != b)), "nodes": len(labels)}


def curve_description(curve, field):
    """Describe the final sampled quarter, with its actual observed epoch span."""
    if curve is None:
        return {"available": False, "reason": "curve not published"}
    points = curve.get("points", [])
    if not points or any(field not in point for point in points):
        return {"available": False, "reason": f"no complete {field} samples"}
    epochs = [point["epoch"] for point in points]
    if epochs != sorted(set(epochs)) or any(not math.isfinite(point[field]) for point in points):
        raise ValueError("Invalid sampled curve")
    end = points[-1]
    tail = [point for point in points if point["epoch"] >= .75 * end["epoch"]]
    start = tail[0]
    span = end["epoch"] - start["epoch"]
    return {"available": True, "total_epochs": curve.get("total_epochs"),
            "sampling": curve.get("sampling"), "first_epoch": points[0]["epoch"],
            "first_value": points[0][field], "last_epoch": end["epoch"], "last_value": end[field],
            "late_start_epoch": start["epoch"], "late_start_value": start[field],
            "late_sample_count": len(tail), "late_change": end[field] - start[field],
            "late_change_per_epoch": (end[field] - start[field]) / span if span else None}


def _job_key(row):
    return f"{row['dataset']}-{row['architecture']}-split{row['split']:02d}-seed{row['seed']}"


def _difference(a, b):
    return None if a is None or b is None else a - b


def compute_diagnostics(config, results, selection, training, index, arrays):
    """Compute diagnostics from parsed, verified evidence and an open NPZ archive."""
    indexed = {}
    for row in results["records"]:
        key = (row["dataset"], row["architecture"], row["seed"], row["split"], row["variant"])
        if key in indexed:
            raise ValueError("Duplicate diagnostic result")
        indexed[key] = row
    expected = {(d, a, se, sp, v) for d, spec in config["datasets"].items()
                for a in config["architectures"] for se in spec["seeds"]
                for sp in spec["splits"] for v in VARIANTS}
    if set(indexed) != expected:
        raise ValueError("Incomplete diagnostic result grid")
    groups = {}
    for dataset, spec in config["datasets"].items():
        seeds, splits = spec["seeds"], spec["splits"]
        jobs = [(se, sp) for se in seeds for sp in splits]
        for architecture in config["architectures"]:
            group_name = f"{dataset}/{architecture}"
            group = {"seeds": seeds, "splits": splits, "metrics": {}, "comparisons": {},
                     "per_class": {}, "timing": {}, "paired_timing": {},
                     "candidate_validation": {}, "matched_rate_full_minus_no_kl": {},
                     "selected_caps": {}, "alignment": {}}
            rows = {(se, sp, v): indexed[dataset, architecture, se, sp, v]
                    for se, sp in jobs for v in VARIANTS}
            aggregate = lambda grid: hierarchy(grid, seeds, splits)
            class_rows, predictions, truths = {}, {}, {}
            for se, sp in jobs:
                shared = f"{dataset}-split{sp:02d}"
                labels = arrays[f"{shared}__labels"]
                classes = index["splits"][shared]["num_classes"]
                for mask_name, mask_key in MASKS.items():
                    mask = arrays[f"{shared}__{mask_key}"]
                    truth = labels[mask]
                    truths[se, sp, mask_name] = truth
                    for variant in VARIANTS:
                        pred_key = _job_key(rows[se, sp, variant]) + f"-{variant}"
                        predicted = arrays[f"{pred_key}__predictions"][mask]
                        predictions[se, sp, variant, mask_name] = predicted
                        class_rows[se, sp, variant, mask_name] = class_metrics(truth, predicted, classes)
            for variant in VARIANTS:
                group["metrics"][variant] = {
                    mask: {metric: aggregate({(se, sp): rows[se, sp, variant][mask][metric]
                                              for se, sp in jobs})
                           for metric in ("accuracy", "macro_f1")} for mask in MASKS}
                group["timing"][variant] = aggregate({(se, sp): rows[se, sp, variant]["latency"]["median_ms"]
                                                        for se, sp in jobs})
                group["selected_caps"][variant] = {
                    "jobs": len(jobs), "training_reached_limit": sum(rows[se, sp, variant]["stopped_at_limit"] for se, sp in jobs),
                    "best_epoch_at_limit": sum(rows[se, sp, variant]["best_epoch_at_limit"] for se, sp in jobs),
                    "learning_rates": sorted({rows[se, sp, variant]["head_lr"] for se, sp in jobs
                                               if rows[se, sp, variant]["head_lr"] is not None})}
                group["per_class"][variant] = {
                    mask: {str(cls): {metric: aggregate({(se, sp): class_rows[se, sp, variant, mask][cls][metric]
                                                        for se, sp in jobs})
                                      for metric in ("support", "predicted", "true_positive", "false_positive",
                                                     "false_negative", "precision", "recall", "f1")}
                           for cls in range(classes)} for mask in MASKS}
            for a, b in PAIRS:
                pair = f"{a}_minus_{b}"
                group["comparisons"][pair] = {}
                for mask in MASKS:
                    compared = {"metrics": {}, "discordance": {}, "per_class": {}}
                    for metric, scale in (("accuracy_pp", 100), ("macro_f1", 1)):
                        source_metric = "accuracy" if metric == "accuracy_pp" else metric
                        compared["metrics"][metric] = aggregate({(se, sp): scale * (
                            rows[se, sp, a][mask][source_metric] - rows[se, sp, b][mask][source_metric]) for se, sp in jobs})
                    changes = {(se, sp): discordance(truths[se, sp, mask], predictions[se, sp, a, mask],
                                                    predictions[se, sp, b, mask]) for se, sp in jobs}
                    compared["discordance"] = {key: aggregate({job: value[key] for job, value in changes.items()})
                                                for key in next(iter(changes.values()))}
                    for cls in range(classes):
                        by_class = {}
                        for se, sp in jobs:
                            subset = truths[se, sp, mask] == cls
                            by_class[se, sp] = discordance(truths[se, sp, mask][subset],
                                                          predictions[se, sp, a, mask][subset],
                                                          predictions[se, sp, b, mask][subset])
                        compared["per_class"][str(cls)] = {
                            "metric_differences": {metric: aggregate({(se, sp): _difference(
                                class_rows[se, sp, a, mask][cls][metric], class_rows[se, sp, b, mask][cls][metric])
                                for se, sp in jobs}) for metric in ("precision", "recall", "f1")},
                            "discordance": {key: aggregate({job: value[key] for job, value in by_class.items()})
                                            for key in next(iter(by_class.values()))}}
                    group["comparisons"][pair][mask] = compared
                timing_a = {(se, sp): rows[se, sp, a]["latency"]["median_ms"] for se, sp in jobs}
                timing_b = {(se, sp): rows[se, sp, b]["latency"]["median_ms"] for se, sp in jobs}
                if min(timing_b.values()) <= 0:
                    raise ValueError("Non-positive latency")
                group["paired_timing"][pair] = {
                    "difference_ms": aggregate({job: timing_a[job] - timing_b[job] for job in jobs}),
                    "ratio": aggregate({job: timing_a[job] / timing_b[job] for job in jobs}),
                    "ratio_of_mean_run_medians": statistics.mean(timing_a.values()) / statistics.mean(timing_b.values())}
            candidate_grids = {}
            for variant in VARIANTS[1:]:
                variant_group = f"{group_name}/{variant}"
                selected_index = selection["selections"][variant_group]["selected_index"]
                rates = {}
                for i, rate in enumerate(config["head"]["lrs"]):
                    candidates, late = {}, {}
                    for se, sp in jobs:
                        item = training[_job_key(rows[se, sp, variant])]
                        candidate = item["record"]["variants"][variant]["candidates"][i]
                        candidates[se, sp] = candidate
                        late[f"{se}:{sp}"] = curve_description(item["curves"].get(candidate["history_file"]), "val_loss")
                    grid = {job: item["validation_loss"] for job, item in candidates.items()}
                    candidate_grids[variant, i] = grid
                    rates[str(rate)] = {"selected": i == selected_index, "validation_loss": aggregate(grid),
                                        "training_reached_limit": sum(x["stopped_at_limit"] for x in candidates.values()),
                                        "best_epoch_at_limit": sum(x["best_epoch_at_limit"] for x in candidates.values()),
                                        "late_stopping_loss_by_job": late,
                                        "validation_accuracy": {"available": False, "reason": "not saved for all candidate heads"}}
                group["candidate_validation"][variant] = rates
                selected = rates[str(config["head"]["lrs"][selected_index])]
                selected_late = selected["late_stopping_loss_by_job"]
                capped_late = [selected_late[f"{se}:{sp}"].get("late_change") for se, sp in jobs
                               if rows[se, sp, variant]["stopped_at_limit"]]
                group["selected_caps"][variant]["late_stopping_loss_change"] = {
                    "all_selected_jobs": describe(value.get("late_change") for value in selected_late.values()),
                    "capped_selected_jobs": describe(capped_late)}
            for i, rate in enumerate(config["head"]["lrs"]):
                group["matched_rate_full_minus_no_kl"][str(rate)] = aggregate({
                    job: candidate_grids["full", i][job] - candidate_grids["purifier", i][job] for job in jobs})
            for variant in ("proxy", "purifier", "full"):
                weight = config.get("alignment", {}).get("lambda_kl") if variant == "full" else 0.0
                logs = {}
                for se, sp in jobs:
                    item = training[_job_key(rows[se, sp, variant])]
                    curve = item["curves"].get(f"{variant}_alignment.json.gz")
                    parts = {field: curve_description(curve, field) for field in ("loss", "instance", "kl")}
                    parts["weighted_kl_last"] = (weight * parts["kl"]["last_value"]
                                                  if weight is not None and parts["kl"]["available"] else None)
                    logs[f"{se}:{sp}"] = parts
                group["alignment"][variant] = {"lambda_kl": weight, "by_job": logs,
                    "last_logged": {field: aggregate({(se, sp): logs[f"{se}:{sp}"][field].get("last_value")
                                                      for se, sp in jobs}) for field in ("loss", "instance", "kl")},
                    "weighted_kl_last": aggregate({(se, sp): logs[f"{se}:{sp}"]["weighted_kl_last"] for se, sp in jobs})}
            groups[group_name] = group
    return {"schema_version": 1, "groups": groups, "definitions": {
        "scope": "Descriptive post-hoc diagnostics of saved outputs. No training, inference, new selection, p-values, or confidence intervals.",
        "aggregation": "Average splits within each seed before seed summaries. Split summaries average seeds. All jobs remain present.",
        "spread": "Sample SD and linear-interpolation quartiles describe observed variation, not population uncertainty. Shared graphs and nodes are not independent samples.",
        "classes": "Numeric labels. Undefined precision/recall are null; aggregates containing null stay null. F1 uses zero when its denominator is zero, matching the original score convention.",
        "metric_precision": "Paired accuracy/F1 uses original saved float32 scores. Per-class metrics use float64 counts; small rounding differences are expected.",
        "discordance": "A-correct/B-wrong and A-wrong/B-correct are paired model outcomes, not changes over time. Counts average within seed, never sum reused test nodes as independent evidence.",
        "timing": "Saved per-job medians, paired by seed/split. Dispersion includes run conditions and does not establish a noise floor or service latency.",
        "curves": "Head val_loss means the stopping-mask loss. Late change uses the last sampled quarter and reports actual epochs. It does not bound future gain or prove convergence.",
        "alignment": "Logged training-mode losses precede each optimizer step. They are not fresh evaluation-mode alignment scores or held-out teacher baselines.",
        "matched_rates": "All configured rates are reported. Validation comparisons do not select new test models or establish an optimization-independent KL mechanism."}}


def short_summary(detail):
    output = {"schema_version": 1, "groups": {}}
    for name, group in detail["groups"].items():
        pairs = {}
        for a, b in PAIRS[:3]:
            pair = f"{a}_minus_{b}"
            pairs[pair] = {metric: {key: values["seed_means"][key] for key in ("mean", "sample_sd", "positive", "negative")}
                           for metric, values in group["comparisons"][pair]["test"]["metrics"].items()}
        output["groups"][name] = pairs
    return output


def report_markdown(detail):
    lines = ["# Saved-evidence diagnostics", "", detail["definitions"]["scope"], "",
             "All model comparisons retain every configured seed and split. Purifier means the no-KL variant.",
             "The detailed gzip JSON contains validation results, class tables, sampled losses, and source hashes.", "",
             "## Test comparisons", "", "Accuracy differences use percentage points. Macro-F1 differences use the 0–1 scale.",
             "SD describes variation across seed means. It is not a confidence interval.", "",
             "| Group | A minus B | Accuracy mean ± SD | F1 mean ± SD | Positive seed means, accuracy | Positive split means, accuracy |",
             "|---|---|---:|---:|---:|---:|"]
    fmt = lambda value: "undefined" if value is None else f"{value:.6f}"
    for name, group in detail["groups"].items():
        for a, b in PAIRS[:3]:
            pair = f"{a}_minus_{b}"
            metric = group["comparisons"][pair]["test"]["metrics"]
            acc, f1 = metric["accuracy_pp"]["seed_means"], metric["macro_f1"]["seed_means"]
            split = metric["accuracy_pp"]["split_means"]
            lines.append(f"| {name} | {a} − {b} | {acc['mean']:+.4f} ± {acc['sample_sd']:.4f} | "
                         f"{f1['mean']:+.6f} ± {f1['sample_sd']:.6f} | {acc['positive']}/{acc['n']} | {split['positive']}/{split['n']} |")
    lines += ["", "## Matched-rate validation loss", "", "Negative differences favor full on saved validation cross-entropy.",
              "Every rate appears below. These comparisons do not replace the frozen model choices.", "",
              "| Group | Head rate | Full minus no-KL, mean ± seed SD | Full cap hits | No-KL cap hits |", "|---|---:|---:|---:|---:|"]
    for name, group in detail["groups"].items():
        for rate, values in group["matched_rate_full_minus_no_kl"].items():
            stat = values["seed_means"]
            full, no_kl = (group["candidate_validation"][v][rate] for v in ("full", "purifier"))
            lines.append(f"| {name} | {rate} | {stat['mean']:+.6f} ± {stat['sample_sd']:.6f} | "
                         f"{full['training_reached_limit']} | {no_kl['training_reached_limit']} |")
    lines += ["", "## Timing dispersion", "", "Values describe saved run medians in milliseconds, paired by job.",
              "IQR and SD below use all job medians. They do not estimate an independent timing noise floor.", "",
              "| Group | Probe mean ± SD | Full mean ± SD | Paired difference mean | Paired difference IQR |", "|---|---:|---:|---:|---:|"]
    for name, group in detail["groups"].items():
        a, b = (group["timing"][v]["all_jobs"] for v in ("full", "probe"))
        delta = group["paired_timing"]["full_minus_probe"]["difference_ms"]["all_jobs"]
        lines.append(f"| {name} | {b['mean']:.3f} ± {b['sample_sd']:.3f} | {a['mean']:.3f} ± {a['sample_sd']:.3f} | {delta['mean']:+.3f} | {delta['iqr']:.3f} |")
    lines += ["", "## Selected heads at the epoch limit", "",
              "Late change compares the first and last recorded points in the final sampled quarter.",
              "The detail file records each actual epoch span. Negative change means lower stopping loss at the last sample.",
              "These changes do not establish convergence or bound future improvement.", "",
              "| Group | Variant | Reached cap | Best epoch at cap | Capped heads with negative late change | Mean capped late change |",
              "|---|---|---:|---:|---:|---:|"]
    for name, group in detail["groups"].items():
        for variant in ("purifier", "full"):
            caps = group["selected_caps"][variant]
            late = caps["late_stopping_loss_change"]["capped_selected_jobs"]
            count = "undefined" if late["negative"] is None else str(late["negative"])
            lines.append(f"| {name} | {variant} | {caps['training_reached_limit']}/{caps['jobs']} | "
                         f"{caps['best_epoch_at_limit']} | {count}/{late['n']} | {fmt(late['mean'])} |")
    lines += ["", "## Logged alignment losses", "", "These are final logged training-mode components, averaged within seed and then across seeds.",
              "They precede the final optimizer step. They do not measure held-out alignment or establish convergence.", "",
              "| Group | Variant | Instance loss | Weighted KL | Total loss |", "|---|---|---:|---:|---:|"]
    for name, group in detail["groups"].items():
        for variant, values in group["alignment"].items():
            loss = values["last_logged"]
            lines.append(f"| {name} | {variant} | {fmt(loss['instance']['seed_means']['mean'])} | "
                         f"{fmt(values['weighted_kl_last']['seed_means']['mean'])} | {fmt(loss['loss']['seed_means']['mean'])} |")
    if "wikics/gcn" in detail["groups"]:
        group = detail["groups"]["wikics/gcn"]
        lines += ["", "## WikiCS GCN class changes: full minus probe", "",
                  "Class IDs follow the archived labels. Counts are mean paired outcomes per job, not unique-node evidence totals.", "",
                  "| Class | Test support | Precision change | Recall change | F1 change | Full correct / probe wrong | Full wrong / probe correct |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for cls, values in group["comparisons"]["full_minus_probe"]["test"]["per_class"].items():
            support = group["per_class"]["full"]["test"][cls]["support"]["seed_means"]["mean"]
            metric, changes = values["metric_differences"], values["discordance"]
            numbers = [support, *[metric[key]["seed_means"]["mean"] for key in ("precision", "recall", "f1")],
                       *[changes[key]["seed_means"]["mean"] for key in ("a_correct_b_wrong", "a_wrong_b_correct")]]
            lines.append("| " + " | ".join([cls, *map(fmt, numbers)]) + " |")
    lines += ["", "Sampled head-loss changes and their actual epoch spans appear in the detailed JSON.",
              "A falling sampled loss does not bound further improvement. No seed, class, split, or rate was selected from these diagnostics.", ""]
    return "\n".join(lines)


def _inventory(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def run(publication, output):
    publication, output = Path(publication).resolve(), Path(output).resolve()
    if output == publication or publication in output.parents or output in publication.parents:
        raise ValueError("Output must be separate from the published evidence")
    if output.exists():
        raise FileExistsError("Use a new diagnostics output directory")
    before = _inventory(publication)
    spec = importlib.util.spec_from_file_location("_saved_evidence_export", Path(__file__).with_name("export_benchmark.py"))
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    audit = exporter.verify_export(publication)
    load = lambda name: exporter.read_json(publication / name)
    with np.load(publication / "predictions.npz", allow_pickle=False) as arrays:
        detail = compute_diagnostics(load("config.json"), load("results.json"), load("selection.json"),
                                     load("training_evidence.json"), load("compact_index.json"), arrays)
    if before != _inventory(publication):
        raise RuntimeError("Publication changed during diagnostics")
    detail["source_sha256"] = before
    detail["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    detail["verified_model_records"] = audit["records_checked"]
    encode = lambda value: (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    payloads = {"diagnostics.json.gz": gzip.compress(encode(detail), mtime=0),
                "summary.json": encode(short_summary(detail)), "DIAGNOSTICS.md": report_markdown(detail).encode("utf-8")}
    output.mkdir(parents=True)
    for name, data in payloads.items():
        (output / name).write_bytes(data)
    return detail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publication", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.publication, args.output)
    print(f"Wrote saved-evidence diagnostics for {result['verified_model_records']} model records")
