"""Check agreement among published benchmark records without loading a model."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path

VARIANTS = ("joint", "probe", "proxy", "purifier", "full")
MEAN_TOLERANCE = 1e-12
_SUMMARY_TOOLS = None


def _summary_tools():
    # An explicit adjacent import also works when the CLI uses Python -I.
    global _SUMMARY_TOOLS
    if _SUMMARY_TOOLS is None:
        path = Path(__file__).with_name("summarize_benchmark.py")
        spec = importlib.util.spec_from_file_location("_benchmark_summary_audit", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _SUMMARY_TOOLS = module
    return _SUMMARY_TOOLS


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _training_digest(record):
    # This is the exact schema-v1 training.json serialization, preserved in GZ.
    payload = json.dumps(record, indent=2, allow_nan=False) + "\n"
    return hashlib.sha256(payload.encode()).hexdigest()


def _job_key(record):
    return f"{record['dataset']}-{record['architecture']}-split{record['split']:02d}-seed{record['seed']}"


def _same(actual, expected, label):
    if actual != expected:
        raise ValueError(f"Published analysis mismatch: {label}")


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid finite number: {label}")


def _epoch_metadata(item, cap, label):
    best, epochs = item["best_epoch"], item["epochs_run"]
    if (type(best) is not int or type(epochs) is not int or not 1 <= best <= epochs <= cap):
        raise ValueError(f"Invalid epoch metadata: {label}")
    _same(item["stopped_at_limit"], epochs == cap, f"{label} reached cap")
    _same(item["best_epoch_at_limit"], best == cap, f"{label} best at cap")
    _finite(item["validation_loss"], f"{label} validation loss")


def _count_values(value):
    if isinstance(value, dict):
        return sum(_count_values(v) for v in value.values())
    if isinstance(value, list):
        return sum(_count_values(v) for v in value)
    return 1


def _audit_analysis(config, selection, results, summary, report_text, training_evidence):
    config_hash = _digest(config)
    _same(selection["config_sha256"], config_hash, "selection configuration")
    _same(results["config_sha256"], config_hash, "results configuration")
    jobs = [{"dataset": dataset, "architecture": architecture, "split": split, "seed": seed}
            for dataset, spec in config["datasets"].items()
            for architecture in config["architectures"]
            for split in spec["splits"] for seed in spec["seeds"]]
    expected_jobs = {_job_key(job): job for job in jobs}
    if len(expected_jobs) != len(jobs):
        raise ValueError("Duplicate jobs in the configured grid")
    _same(set(training_evidence), set(expected_jobs), "training evidence grid")
    _same(set(selection["training_record_sha256"]), set(expected_jobs), "frozen training grid")
    rates = config["head"]["lrs"]
    if not rates or len(set(rates)) != len(rates):
        raise ValueError("Invalid candidate learning-rate grid")
    for rate in rates:
        _finite(rate, "candidate learning rate")
        if rate <= 0:
            raise ValueError("Candidate learning rates must be positive")
    expected_groups = {f"{dataset}/{architecture}/{variant}"
                       for dataset in config["datasets"] for architecture in config["architectures"]
                       for variant in VARIANTS[1:]}
    _same(set(selection["selections"]), expected_groups, "selection group grid")
    training, grouped = {}, {}
    for key, job in expected_jobs.items():
        record = training_evidence[key]["record"]
        for field, value in job.items():
            _same(record[field], value, f"{key} {field}")
        _same(record["config_sha256"], config_hash, f"{key} configuration")
        _same(_training_digest(record), selection["training_record_sha256"][key],
              f"{key} frozen training record")
        backbone_hash = record["backbone_state_sha256"]
        if (not isinstance(backbone_hash, str) or len(backbone_hash) != 64 or
                any(c not in "0123456789abcdef" for c in backbone_hash)):
            raise ValueError(f"Invalid backbone state hash: {key}")
        _same(set(record["variants"]), set(VARIANTS[1:]), f"{key} training variants")
        _epoch_metadata(record["joint"], config["backbone"]["max_epochs"], key + "/joint")
        for variant in VARIANTS[1:]:
            candidates = record["variants"][variant]["candidates"]
            _same(len(candidates), len(rates), f"{key}/{variant} candidate count")
            for index, candidate in enumerate(candidates):
                if type(candidate["index"]) is not int:
                    raise ValueError("Candidate index must be an integer")
                _same(candidate["index"], index, f"{key}/{variant} candidate index")
                _same(candidate["learning_rate"], rates[index], f"{key}/{variant} candidate rate")
                _epoch_metadata(candidate, config["head"]["epochs"], f"{key}/{variant}/{index}")
            group = "/".join((job["dataset"], job["architecture"], variant))
            grouped.setdefault(group, []).append(candidates)
        training[key] = record
    for group, candidate_rows in grouped.items():
        means = [math.fsum(row[index]["validation_loss"] for row in candidate_rows) / len(candidate_rows)
                 for index in range(len(rates))]
        chosen = selection["selections"][group]
        _same(len(chosen["candidates"]), len(rates), f"{group} candidate summary count")
        for index, candidate in enumerate(chosen["candidates"]):
            _same(candidate["index"], index, f"{group} candidate summary index")
            _same(candidate["learning_rate"], rates[index], f"{group} candidate summary rate")
            _same(candidate["n_jobs"], len(candidate_rows), f"{group} candidate job count")
            _finite(candidate["mean_validation_loss"], f"{group} mean validation loss")
            if abs(candidate["mean_validation_loss"] - means[index]) > MEAN_TOLERANCE:
                raise ValueError(f"Published selection mean differs from candidate losses: {group}")
        winner = min(range(len(rates)), key=lambda index: (means[index], rates[index]))
        if type(chosen["selected_index"]) is not int:
            raise ValueError("Selected index must be an integer")
        _same(chosen["selected_index"], winner, f"{group} validation-selected index")
        _same(chosen["learning_rate"], rates[winner], f"{group} validation-selected rate")
    indexed = {}
    expected_rows = {(key, variant) for key in expected_jobs for variant in VARIANTS}
    for row in results["records"]:
        key, variant = _job_key(row), row["variant"]
        identity = (key, variant)
        if identity in indexed or identity not in expected_rows:
            raise ValueError("Duplicate or unexpected result identity")
        indexed[identity] = row
        record = training[key]
        for field in ("dataset", "architecture", "split", "seed"):
            _same(row[field], record[field], f"{key} result {field}")
        _same(row["backbone_state_sha256"], record["backbone_state_sha256"], f"{key} paired backbone")
        if variant == "joint":
            chosen = record["joint"]
            _same(row["head_lr"], None, f"{key} joint head rate")
        else:
            group = "/".join((row["dataset"], row["architecture"], variant))
            selected = selection["selections"][group]
            chosen = record["variants"][variant]["candidates"][selected["selected_index"]]
            _same(row["head_lr"], selected["learning_rate"], f"{key}/{variant} selected head rate")
        for field in ("validation_loss", "best_epoch", "epochs_run", "stopped_at_limit", "best_epoch_at_limit"):
            _same(row[field], chosen[field], f"{key}/{variant} selected {field}")
    _same(set(indexed), expected_rows, "result grid")
    _same(results["n_jobs"], len(expected_jobs), "reported training job count")
    _same(results["n_model_results"], len(expected_rows), "reported model result count")
    tools = _summary_tools()
    expected_summary = tools.summarize(results, config)
    _same({key: value for key, value in summary.items() if key != "results_sha256"},
          expected_summary, "summary derived from result records")
    _same(report_text, tools.report_markdown(expected_summary), "report derived from summary")
    return {"status": "passed", "training_jobs_checked": len(training),
            "candidate_fits_checked": len(training) * (len(VARIANTS) - 1) * len(rates),
            "selection_groups_checked": len(grouped), "result_records_checked": len(indexed),
            "summary_values_checked": _count_values(expected_summary), "report_checked": True,
            "selection_mean_tolerance": MEAN_TOLERANCE,
            "method": "Recomputed summaries and report; validation-only selection and selected-training metadata checks. No model inference."}


def audit_analysis(config, selection, results, summary, report_text, training_evidence):
    """Validate saved analysis and selection, using parsed archive objects only."""
    try:
        return _audit_analysis(config, selection, results, summary, report_text, training_evidence)
    except (KeyError, TypeError, IndexError, AttributeError, ZeroDivisionError) as exc:
        raise ValueError(f"Malformed published analysis evidence: {exc}") from exc
