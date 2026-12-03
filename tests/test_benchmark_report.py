"""Checks for the experiment matrix and the unit used to describe variation."""
import copy
import hashlib

import numpy as np
import pytest

from experiments.cora_wikics.summarize_benchmark import VARIANTS, summarize, verify_predictions


def fixture_results():
    config = {"datasets": {"wikics": {"splits": [0, 1], "seeds": [101, 102]}},
              "architectures": ["gcn"]}
    rows = []
    for seed in (101, 102):
        for split in (0, 1):
            for variant in VARIANTS:
                accuracy = {(101, 0): .5, (101, 1): .9, (102, 0): .7, (102, 1): .9}[(seed, split)]
                accuracy += .02 if variant == "full" else 0
                rows.append({"dataset": "wikics", "architecture": "gcn", "seed": seed, "split": split,
                             "variant": variant, "test": {"accuracy": accuracy, "macro_f1": accuracy},
                             "head_lr": .01, "best_epoch_at_limit": False, "stopped_at_limit": True,
                             "latency": {"median_ms": 1}})
    return {"records": rows}, config


def test_split_average_precedes_seed_sd_and_differences_are_paired():
    results, config = fixture_results()
    group = summarize(results, config)["groups"]["wikics/gcn"]
    acc = group["variants"]["joint"]["accuracy_percent"]
    assert acc["mean"] == pytest.approx(75)
    assert acc["sd"] == pytest.approx(7.0710678118654755)
    assert acc["n"] == 2
    difference = group["paired_differences_pp"]["full_minus_joint"]
    assert difference["mean"] == pytest.approx(2)
    assert difference["sd"] == pytest.approx(0, abs=1e-12)
    assert group["variants"]["full"]["stopped_at_limit"] == 4


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unexpected"])
def test_reject_bad_matrix(mutation):
    results, config = fixture_results()
    if mutation == "missing":
        results["records"].pop()
    elif mutation == "duplicate":
        results["records"].append(copy.deepcopy(results["records"][0]))
    else:
        results["records"][0]["seed"] = 999
    with pytest.raises(ValueError):
        summarize(results, config)


@pytest.fixture
def prediction_artifact(tmp_path):
    # Held-out truth [0,1,1,2], predictions [0,2,1,2]: accuracy 3/4,
    # class F1s [1,2/3,2/3], macro-F1 7/9. Training rows are wrong on purpose.
    predictions = np.array([0, 0, 0, 2, 1, 2], dtype=np.int64)
    logits = np.zeros((6, 3), dtype=np.float32)
    logits[np.arange(6), predictions] = 2
    arrays = {
        "logits": logits,
        "predictions": predictions,
        "labels": np.array([2, 1, 0, 1, 1, 2], dtype=np.int64),
        "test_mask": np.array([False, False, True, True, True, True]),
        "node_index": np.arange(6),
    }
    path = tmp_path / "predictions.npz"
    record = {"predictions_path": path.name,
              "test": {"accuracy": .75, "macro_f1": 7/9, "n_nodes": 4}}

    def save():
        np.savez_compressed(path, **arrays)
        record["predictions_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    save()
    return tmp_path, path, arrays, record, save


def test_independent_prediction_audit_recomputes_only_heldout_rows(prediction_artifact):
    root, _, _, record, _ = prediction_artifact
    audit = verify_predictions(root, {"records": [record]})
    assert audit["status"] == "passed"
    assert audit["records_checked"] == 1
    assert audit["records"][0]["metrics"] == pytest.approx(record["test"])


def test_prediction_audit_rejects_changed_artifact_hash(prediction_artifact):
    root, path, _, record, _ = prediction_artifact
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_predictions(root, {"records": [record]})


@pytest.mark.parametrize("changed", ["logits", "predictions"])
def test_prediction_audit_rejects_prediction_logit_disagreement(prediction_artifact, changed):
    root, _, arrays, record, save = prediction_artifact
    if changed == "logits":
        arrays["logits"][2, 1] = 3
    else:
        arrays["predictions"][2] = 1
    save()
    with pytest.raises(ValueError, match="differ from logits"):
        verify_predictions(root, {"records": [record]})


@pytest.mark.parametrize("metric", ["accuracy", "macro_f1", "n_nodes"])
def test_prediction_audit_rejects_wrong_reported_metrics(prediction_artifact, metric):
    root, _, _, record, _ = prediction_artifact
    record["test"][metric] += .1
    with pytest.raises(ValueError, match="Metric mismatch"):
        verify_predictions(root, {"records": [record]})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_prediction_audit_rejects_nonfinite_reported_metrics(prediction_artifact, bad):
    root, _, _, record, _ = prediction_artifact
    record["test"]["accuracy"] = bad
    with pytest.raises(ValueError):
        verify_predictions(root, {"records": [record]})


@pytest.mark.parametrize("bad_mask", ["empty", "wrong_type", "wrong_shape"])
def test_prediction_audit_rejects_invalid_test_mask(prediction_artifact, bad_mask):
    root, _, arrays, record, save = prediction_artifact
    if bad_mask == "empty":
        arrays["test_mask"][:] = False
    elif bad_mask == "wrong_type":
        arrays["test_mask"] = arrays["test_mask"].astype(np.int64)
    else:
        arrays["test_mask"] = arrays["test_mask"][:-1]
    save()
    with pytest.raises(ValueError, match="Invalid prediction"):
        verify_predictions(root, {"records": [record]})


def test_audits_allow_float32_f1_roundoff_but_reject_changed_scores(tmp_path):
    import torch
    from experiments.cora_wikics.export_benchmark import check_metrics

    # A ten-class case where float32 reduction differs from float64 by >1e-7.
    confusion = np.array([
        [39, 0, 0, 0, 1, 0, 0, 0, 0, 6],
        [2, 75, 3, 0, 6, 2, 0, 5, 3, 5],
        [0, 2, 264, 17, 12, 2, 3, 4, 1, 20],
        [2, 0, 40, 237, 5, 3, 0, 5, 0, 0],
        [0, 4, 13, 2, 367, 9, 0, 5, 2, 2],
        [0, 1, 9, 5, 14, 83, 0, 2, 3, 0],
        [0, 0, 25, 0, 4, 2, 33, 0, 0, 0],
        [1, 10, 8, 11, 9, 6, 0, 82, 2, 2],
        [0, 5, 6, 0, 4, 9, 0, 9, 38, 4],
        [2, 4, 12, 5, 2, 0, 0, 3, 17, 169],
    ])
    labels, predictions = [], []
    for truth, row in enumerate(confusion):
        for prediction, count in enumerate(row):
            labels.extend([truth] * count)
            predictions.extend([prediction] * count)
    labels, predictions = np.array(labels), np.array(predictions)
    logits = np.eye(10, dtype=np.float32)[predictions]
    counts = torch.from_numpy(confusion).float()
    recorded_f1 = float((2 * counts.diagonal() / (counts.sum(0) + counts.sum(1))).mean())
    exact_f1 = float((2 * confusion.diagonal() / (confusion.sum(0) + confusion.sum(1))).mean())
    assert abs(recorded_f1 - exact_f1) > 1e-7
    path = tmp_path / "roundoff.npz"
    np.savez_compressed(path, logits=logits, predictions=predictions, labels=labels,
                        test_mask=np.ones(len(labels), dtype=bool), node_index=np.arange(len(labels)))
    record = {"predictions_path": path.name, "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "test": {"accuracy": float(np.mean(labels == predictions)),
                       "macro_f1": recorded_f1, "n_nodes": len(labels)}}
    audit = verify_predictions(tmp_path, {"records": [record]})
    exact = audit["records"][0]["metrics"]
    check_metrics(exact, record["test"])
    changed = {**record["test"], "macro_f1": recorded_f1 + 1e-5}
    with pytest.raises(ValueError, match="metric"):
        check_metrics(exact, changed)
    with pytest.raises(ValueError, match="Metric mismatch"):
        verify_predictions(tmp_path, {"records": [{**record, "test": changed}]})
    with pytest.raises(ValueError, match="metric"):
        check_metrics(exact, {**record["test"], "n_nodes": len(labels) + 1e-8})
