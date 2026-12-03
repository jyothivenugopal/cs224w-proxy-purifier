"""Synthetic checks for frozen inputs, alignment baselines, and candidate scoring."""
import copy

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from experiments.cora_wikics.benchmark_data import MASK_KEYS, hash_json, hash_tensor
from experiments.cora_wikics.evaluate_followup import (alignment_statistics, evaluate_job, prediction_metrics,
                                run, train_mean_baseline, verify_output_job)
from experiments.cora_wikics.followup_common import (FollowupSource, atomic_json, prepare_output,
                             sha256_file, slice_graph)
from experiments.cora_wikics.run_benchmark import (evaluate_job as original_evaluate_job, initialize_run,
                           job_key, select_configuration, train_job)


@pytest.fixture
def frozen_source(tmp_path):
    """Build a complete tiny source study; never read real benchmark tensors."""
    config = {"datasets": {"wikics": {"splits": [0], "seeds": [101]}},
              "architectures": ["gcn"], "device": "cpu", "cpu_threads": 1,
              "selection": "group_mean_validation_loss",
              "backbone": {"hidden_dim": 4, "embedding_dim": 3, "dropout": 0.1,
                           "learning_rate": 0.01, "weight_decay": 0.0005,
                           "max_epochs": 3, "patience": 2},
              "alignment": {"epochs": 2, "learning_rate": 0.001, "weight_decay": 0.0005,
                            "lambda_kl": 0.001, "hidden_dim": 8, "dropout": 0.1},
              "head": {"lrs": [0.0005, 0.002, 0.01], "epochs": 4, "patience": 2, "weight_decay": 0.0005},
              "latency": {"warmup": 1, "repeats": 1}}
    root = tmp_path / "source"
    manifest = initialize_run(root, config)
    generator = torch.Generator().manual_seed(37)
    n = 18
    indices = torch.arange(n)
    edges = torch.stack((indices, (indices + 1) % n))
    masks = {}
    for name, subset in (("train", range(6)), ("stopping", range(6, 9)),
                         ("val", range(9, 12)), ("test", range(12, 18))):
        mask = torch.zeros(n, dtype=torch.bool)
        mask[list(subset)] = True
        masks[f"{name}_mask"] = mask
    data = Data(x=torch.rand(n, 4, generator=generator),
                edge_index=torch.cat((edges, edges.flip(0)), dim=1),
                y=indices % 3, num_classes=3, **masks)
    row_ids = [str(i) for i in range(n)]
    graph = {"schema_version": 1, "dataset": "wikics", "num_classes": 3,
             "row_ids": row_ids, "node_index": indices,
             **{k: data[k] for k in ("x", "edge_index", "y", *MASK_KEYS)}}
    for key in ("train_mask", "stopping_mask", "val_mask"):
        graph[key] = graph[key][:, None]
    identity = {"graph_sha256": hash_json({k: hash_tensor(graph[k]) for k in ("x", "edge_index", "y")}),
                "splits_sha256": hash_json({k: hash_tensor(graph[k]) for k in MASK_KEYS}),
                "row_ids_sha256": hash_json(row_ids), "texts_sha256": hash_json(["text"] * n)}
    graph.update(identity)
    teacher = torch.rand(n, 6, generator=generator)
    payload = {"schema_version": 1, "embeddings": teacher, "row_ids": row_ids,
               "node_index": indices, "model": "unit-test", "revision": "test", **identity}
    directory = root / "datasets" / "wikics"
    directory.mkdir()
    torch.save(graph, directory / "graph.pt")
    torch.save(payload, directory / "teacher.pt")
    metadata = {"dataset": "wikics", **identity}
    teacher_manifest = {"schema_version": 1, "dataset": "wikics", "model": "unit-test", "revision": "test",
                        "embedding_shape": list(teacher.shape), "embeddings_sha256": hash_tensor(teacher),
                        "artifact_sha256": sha256_file(directory / "teacher.pt"),
                        "graph_artifact_sha256": sha256_file(directory / "graph.pt"),
                        "data_provenance": metadata, **identity}
    teacher_manifest["manifest_sha256"] = hash_json(teacher_manifest)
    atomic_json(directory / "teacher_manifest.json", teacher_manifest)
    job = manifest["planned_jobs"][0]
    path = root / "jobs" / job_key(job)
    record = train_job(data, teacher, job, config, path,
                       {"dataset": metadata, "teacher": teacher_manifest})
    selection = select_configuration(root, manifest)
    rows = original_evaluate_job(data, record, config, selection, path,
                                 root / "evaluation" / job_key(job))
    atomic_json(root / "results.json", {"records": rows, "config_sha256": manifest["config_sha256"],
                                        "selection_sha256": sha256_file(root / "selection.json")})
    followup = {"schema_version": 1, "cpu_threads": 1,
                "source": {f"{name}_sha256": sha256_file(root / f"{name}.json")
                           for name in ("manifest", "config", "selection", "results")},
                "evaluation": {"variants": ["probe", "proxy", "purifier", "full"],
                               "candidate_indices": [0, 1, 2],
                               "alignment_variants": ["proxy", "purifier", "full"],
                               "pools": ["train", "stopping", "val", "test", "nontrain"]}}
    followup["source"]["source_sha256"] = manifest["source"]["source_sha256"]
    return FollowupSource(root, followup), followup, tmp_path


def test_mask_slicing_keeps_shared_test_and_rejects_overlap():
    payload = {"x": torch.zeros(8, 2), "edge_index": torch.tensor([[0, 1], [1, 0]]),
               "y": torch.zeros(8, dtype=torch.long), "num_classes": 1,
               "train_mask": torch.tensor([[1, 0], [0, 1], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], dtype=torch.bool),
               "stopping_mask": torch.tensor([[0, 0], [0, 0], [1, 0], [0, 1], [0, 0], [0, 0], [0, 0], [0, 0]], dtype=torch.bool),
               "val_mask": torch.tensor([[0, 0], [0, 0], [0, 0], [0, 0], [1, 0], [0, 1], [0, 0], [0, 0]], dtype=torch.bool),
               "test_mask": torch.tensor([0, 0, 0, 0, 0, 0, 1, 1], dtype=torch.bool)}
    left, right = slice_graph(payload, "wikics", 0), slice_graph(payload, "wikics", 1)
    assert torch.equal(left.test_mask, right.test_mask)
    assert not torch.equal(left.train_mask, right.train_mask)
    payload["test_mask"][1] = True
    with pytest.raises(ValueError, match="overlap"):
        slice_graph(payload, "wikics", 1)


def test_mean_baseline_uses_training_targets_only():
    teacher = torch.tensor([[1., 0.], [3., 2.], [100., 100.], [-50., -50.]])
    mask = torch.tensor([True, True, False, False])
    expected = torch.tensor([[2., 1.]]).expand_as(teacher)
    assert torch.equal(train_mean_baseline(teacher, mask), expected)
    teacher[~mask] = -1000
    assert torch.equal(train_mean_baseline(teacher, mask), expected)
    stats = alignment_statistics(expected, expected, mask)
    assert stats["mse_sum_features"] == 0
    assert stats["cosine_mean"] == pytest.approx(1)
    assert stats["feature_variance_mean"] == 0


def test_integer_prediction_metrics_with_absent_class():
    metrics = prediction_metrics(np.array([0, 1, 1]), np.array([0, 0, 1]),
                                 np.ones(3, dtype=bool), 3)
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx(4 / 9)
    with pytest.raises(ValueError, match="class index"):
        prediction_metrics(np.array([0, 3, 1]), np.array([0, 0, 1]), np.ones(3, dtype=bool), 3)


def test_source_rejects_changed_frozen_file(frozen_source):
    source, config, _ = frozen_source
    with (source.root / "config.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="checksum mismatch"):
        FollowupSource(source.root, config)


def test_initial_hash_and_artifact_checks(frozen_source):
    source, config, _ = frozen_source
    record, data, teacher, path = source.load_job(source.jobs[0])
    original_teacher = teacher.clone()
    teacher.zero_()
    assert torch.equal(source.load_job(source.jobs[0])[2], original_teacher)
    for variant in ("probe", "proxy", "purifier", "full"):
        model = source.initial_representation(record, variant)
        assert not model.training and all(not p.requires_grad for p in model.parameters())
    corrupt = copy.deepcopy(record)
    corrupt["variants"]["full"]["initial_representation_state_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Initial representation hash"):
        source.initial_representation(corrupt, "full")
    with (path / "full_head_0.pt").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="artifact checksum"):
        source.load_job(source.jobs[0])


def test_full_evaluation_and_strict_resume(frozen_source):
    source, config, tmp = frozen_source
    output = tmp / "followup"
    identity = run(source, config, output)
    job_path = output / "jobs" / job_key(source.jobs[0])
    record = verify_output_job(job_path, identity, source.jobs[0])
    assert len(record["records"]) == 12
    assert sum(r["selected_original"] for r in record["records"]) == 4
    assert set(record["alignment"]) == {"train_mean", "proxy", "purifier", "full"}
    with np.load(job_path / "predictions.npz", allow_pickle=False) as arrays:
        for row in record["records"]:
            for pool in config["evaluation"]["pools"]:
                assert prediction_metrics(arrays[row["prediction_key"]], arrays["labels"],
                                          arrays[f"{pool}_mask"], 3) == row["scores"][pool]
    assert run(source, config, output, resume=True) == identity
    with pytest.raises(ValueError, match="Output already exists"):
        run(source, config, output)
    altered = copy.deepcopy(config)
    altered["new_setting"] = True
    with pytest.raises(ValueError, match="source/config/implementation/runtime"):
        run(source, altered, output, resume=True)
    with (job_path / "record.json.gz").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="record checksum"):
        run(source, config, output, resume=True)


def test_selected_prediction_mismatch_aborts(frozen_source, monkeypatch):
    source, config, tmp = frozen_source
    original = source.original_predictions
    def changed(record, variant):
        result = original(record, variant)
        result["predictions"][0] = (result["predictions"][0] + 1) % 3
        return result
    monkeypatch.setattr(source, "original_predictions", changed)
    output = tmp / "failed"
    identity = prepare_output(output, source, config, "test")
    with pytest.raises(ValueError, match="predictions did not reproduce exactly"):
        evaluate_job(source, source.jobs[0], config, output / "job", identity)
    assert not (output / "job" / "complete.json").exists()
