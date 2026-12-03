"""Small-graph checks for the benchmark's data separation and evidence contracts."""
import copy
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from experiments.cora_wikics.benchmark_models import load_checkpoint, parameter_counts
from experiments.cora_wikics.run_benchmark import (VARIANTS, collect_jobs, digest_json, evaluate_matrix,
                           initialize_run, job_key, select_configuration,
                           sha256_file, train_job, train_matrix, validate_config,
                           verify_job, write_json)
from train_distillation import fit_head, state_copy


@pytest.fixture
def config():
    return {"datasets": {"cora": {"splits": [0], "seeds": [101]}},
            "architectures": ["gcn"], "device": "cpu", "cpu_threads": 1,
            "selection": "group_mean_validation_loss",
            "backbone": {"hidden_dim": 4, "embedding_dim": 3, "dropout": 0.1,
                         "learning_rate": 0.01, "weight_decay": 0.0005,
                         "max_epochs": 3, "patience": 2},
            "alignment": {"epochs": 2, "learning_rate": 0.001, "weight_decay": 0.0005,
                          "lambda_kl": 0.001, "hidden_dim": 8, "dropout": 0.1},
            "head": {"lrs": [0.001, 0.01], "epochs": 4, "patience": 2, "weight_decay": 0.0005},
            "latency": {"warmup": 1, "repeats": 2}}


@pytest.fixture
def small_data():
    generator = torch.Generator().manual_seed(17)
    n = 18
    source = torch.arange(n)
    edges = torch.stack((source, (source + 1) % n))
    masks = {}
    for name, indices in (("train", range(6)), ("stopping", range(6, 9)),
                          ("val", range(9, 12)), ("test", range(12, 18))):
        mask = torch.zeros(n, dtype=torch.bool)
        mask[list(indices)] = True
        masks[f"{name}_mask"] = mask
    return Data(x=torch.rand(n, 4, generator=generator),
                edge_index=torch.cat((edges, edges.flip(0)), dim=1),
                y=source % 3, num_classes=3, **masks)


@pytest.fixture
def teacher(small_data):
    return torch.rand(small_data.num_nodes, 6, generator=torch.Generator().manual_seed(28))


def test_config_rejects_ambiguous_job_grid(config):
    bad = copy.deepcopy(config)
    bad["datasets"]["cora"]["seeds"] = [101, 101]
    with pytest.raises(ValueError, match="unique"):
        validate_config(bad)
    bad = copy.deepcopy(config)
    bad["head"]["lrs"] = [0.01, 0.01]
    with pytest.raises(ValueError, match="unique"):
        validate_config(bad)


@pytest.mark.parametrize("architecture", ["gcn", "sage"])
def test_test_labels_and_heldout_teacher_do_not_change_fitting(tmp_path, config, small_data, teacher, architecture):
    job = {"dataset": "cora", "architecture": architecture, "split": 0, "seed": 101}
    original = train_job(small_data, teacher, job, config, tmp_path / "original")
    changed_data = small_data.clone()
    changed_data.y[changed_data.test_mask] = 999  # Even class-count inference must ignore these rows.
    changed_teacher = teacher.clone()
    changed_teacher[~small_data.train_mask] = 10000
    perturbed = train_job(changed_data, changed_teacher, job, config, tmp_path / "perturbed")
    assert original["backbone_state_sha256"] == perturbed["backbone_state_sha256"]
    for variant in VARIANTS[1:]:
        left, right = original["variants"][variant], perturbed["variants"][variant]
        assert left["representation_state_sha256"] == right["representation_state_sha256"]
        for a, b in zip(left["candidates"], right["candidates"]):
            assert a["validation_loss"] == b["validation_loss"]
            assert a["best_epoch"] == b["best_epoch"]
            lstate = torch.load(tmp_path / "original" / a["head_file"], weights_only=True)
            rstate = torch.load(tmp_path / "perturbed" / b["head_file"], weights_only=True)
            assert all(torch.equal(lstate[key], rstate[key]) for key in lstate)
    assert "test" not in original and "test_acc" not in str(original)
    assert original["variants"]["purifier"]["initial_representation_state_sha256"] == original["variants"]["full"]["initial_representation_state_sha256"]
    for variant in ("proxy", "purifier", "full"):
        assert original["variants"][variant]["candidates"][0]["initial_head_state_sha256"] == original["variants"]["proxy"]["candidates"][1]["initial_head_state_sha256"]


def test_wikics_validation_labels_select_but_do_not_fit(tmp_path, config, small_data, teacher):
    job = {"dataset": "wikics", "architecture": "gcn", "split": 0, "seed": 101}
    first = train_job(small_data, teacher, job, config, tmp_path / "first")
    changed = small_data.clone()
    changed.y[changed.val_mask] = (changed.y[changed.val_mask] + 1) % 3
    second = train_job(changed, teacher, job, config, tmp_path / "second")
    assert first["backbone_state_sha256"] == second["backbone_state_sha256"]
    different_validation_score = False
    for variant in VARIANTS[1:]:
        for a, b in zip(first["variants"][variant]["candidates"], second["variants"][variant]["candidates"]):
            assert a["best_epoch"] == b["best_epoch"]
            first_state = torch.load(tmp_path / "first" / a["head_file"], weights_only=True)
            second_state = torch.load(tmp_path / "second" / b["head_file"], weights_only=True)
            assert all(torch.equal(first_state[key], second_state[key]) for key in first_state)
            different_validation_score |= a["validation_loss"] != b["validation_loss"]
    assert different_validation_score


class TinyDataset:
    def __init__(self, data):
        self.data = data

    def split(self, index):
        assert index == 0
        return self.data.clone()


@pytest.mark.parametrize("architecture", ["gcn", "sage"])
def test_full_evidence_pipeline_and_teacher_free_reload(tmp_path, config, small_data, teacher, architecture):
    config["architectures"] = [architecture]
    config["datasets"]["cora"]["seeds"] = [101, 102]
    output = tmp_path / "run"
    manifest = initialize_run(output, config)
    inputs = {"cora": (TinyDataset(small_data), teacher, {"teacher": "synthetic"})}
    train_matrix(output, manifest, inputs)
    assert not (output / "results.json").exists()
    records = collect_jobs(output, manifest)
    assert records[0]["initial_backbone_state_sha256"] != records[1]["initial_backbone_state_sha256"]
    select_configuration(output, manifest)
    result = evaluate_matrix(output, manifest, inputs)
    assert len(result["records"]) == 10
    del teacher
    for row in result["records"]:
        model = load_checkpoint(output / row["checkpoint_path"])
        prediction = np.load(output / row["predictions_path"])
        with torch.no_grad():
            fresh = model(small_data.x, small_data.edge_index).numpy()
        np.testing.assert_array_equal(fresh, prediction["logits"])
        mask = prediction["test_mask"]
        accuracy = float((prediction["predictions"][mask] == prediction["labels"][mask]).mean())
        assert row["test"]["accuracy"] == pytest.approx(accuracy)
        assert row["reload"]["prediction_changes"]["all"] == 0
        assert row["checkpoint_sha256"] == sha256_file(output / row["checkpoint_path"])
        counts = parameter_counts(model)
        assert counts["checkpoint_parameter_count"] == sum(parameter.numel() for parameter in model.parameters())
        if row["variant"] == "joint":
            assert counts["unused_backbone_classifier_parameters"] == 0
        else:
            unused = (config["backbone"]["embedding_dim"] + 1) * small_data.num_classes
            assert counts["unused_backbone_classifier_parameters"] == unused
            assert counts["parameter_count"] == counts["checkpoint_parameter_count"] - unused
        assert all(row[key] == value for key, value in counts.items())
    for seed in (101, 102):
        paired = [row for row in result["records"] if row["seed"] == seed]
        assert len({row["backbone_state_sha256"] for row in paired}) == 1
    with pytest.raises(FileExistsError, match="already exist"):
        evaluate_matrix(output, manifest, inputs, resume=True)


def test_resume_requires_identical_inputs_and_verified_artifacts(tmp_path, config, small_data, teacher, monkeypatch):
    output = tmp_path / "run"
    manifest = initialize_run(output, config)
    inputs = {"cora": (TinyDataset(small_data), teacher, {})}
    train_matrix(output, manifest, inputs)
    with pytest.raises(FileExistsError):
        initialize_run(output, config)
    assert initialize_run(output, config, resume=True) == manifest
    changed = copy.deepcopy(config)
    changed["head"]["epochs"] += 1
    with pytest.raises(ValueError, match="mismatch"):
        initialize_run(output, changed, resume=True)
    monkeypatch.setattr("experiments.cora_wikics.run_benchmark.train_job", lambda *a, **k: pytest.fail("Completed job was trained twice"))
    train_matrix(output, manifest, inputs, resume=True)
    job = manifest["planned_jobs"][0]
    path = output / "jobs" / job_key(job)
    with (path / "probe_head_0.pt").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        verify_job(path, job, manifest["config_sha256"])


def test_selection_fails_on_missing_or_extra_jobs(tmp_path, config):
    output = tmp_path / "run"
    manifest = initialize_run(output, config)
    with pytest.raises(ValueError, match="Incomplete"):
        select_configuration(output, manifest)
    (output / "jobs" / "unexpected-copy").mkdir()
    with pytest.raises(ValueError, match="unexpected"):
        collect_jobs(output, manifest)


@pytest.mark.parametrize("component", ["python", "torch", "torch_geometric", "numpy",
                                       "platform", "machine", "cpu_threads", "device"])
def test_resume_rejects_runtime_drift(tmp_path, config, component):
    output = tmp_path / "run"
    manifest = initialize_run(output, config)
    manifest["runtime"][component] = "different-runtime"
    (output / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=f"runtime mismatch: {component}"):
        initialize_run(output, config, resume=True)


def test_source_manifest_covers_package_entrypoints(tmp_path, config):
    manifest = initialize_run(tmp_path / "run", config)
    assert "proxy_purifier/__init__.py" in manifest["source"]["file_sha256"]
    assert "knowledge_compression_loss/__init__.py" in manifest["source"]["file_sha256"]
    assert manifest["runtime"]["torch"] == str(torch.__version__)
    assert manifest["runtime"]["numpy"] == str(np.__version__)


def test_group_selection_uses_mean_validation_not_per_job_winner(tmp_path, config):
    config["datasets"]["cora"]["seeds"] = [101, 102]
    output = tmp_path / "run"
    manifest = initialize_run(output, config)
    for job, losses in zip(manifest["planned_jobs"], ([0.1, 0.2], [0.9, 0.3])):
        path = output / "jobs" / job_key(job)
        path.mkdir()
        record = {**job, "config_sha256": digest_json(config), "artifact_sha256": {}, "variants": {}}
        for variant in VARIANTS[1:]:
            record["variants"][variant] = {"candidates": [
                {"index": i, "learning_rate": lr, "validation_loss": loss}
                for i, (lr, loss) in enumerate(zip(config["head"]["lrs"], losses))]}
        write_json(path / "training.json", record)
    selection = select_configuration(output, manifest)
    assert all(group["selected_index"] == 1 for group in selection["selections"].values())
    assert not (output / "results.json").exists()


def test_presliced_head_fit_matches_original_loop(small_data):
    """The indexing optimization must preserve every iterate and selected epoch."""
    torch.manual_seed(52)
    optimized = torch.nn.Linear(small_data.x.shape[1], small_data.num_classes)
    reference = copy.deepcopy(optimized)
    features = small_data.x.clone().requires_grad_(True)
    kwargs = {"epochs": 12, "patience": 4, "learning_rate": 0.01, "weight_decay": 0.0005}
    history, best_epoch, best_loss = fit_head(optimized, features, small_data.y,
                                             small_data.train_mask, small_data.stopping_mask, **kwargs)
    detached = features.detach()
    optimizer = torch.optim.Adam(reference.parameters(), lr=kwargs["learning_rate"],
                                 weight_decay=kwargs["weight_decay"])
    old_history, old_best_loss, old_best_epoch, old_state = [], float("inf"), 0, None
    for epoch in range(1, kwargs["epochs"] + 1):
        reference.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(reference(detached[small_data.train_mask]), small_data.y[small_data.train_mask])
        loss.backward()
        optimizer.step()
        reference.eval()
        with torch.no_grad():
            val_loss = F.cross_entropy(reference(detached[small_data.stopping_mask]), small_data.y[small_data.stopping_mask]).item()
        old_history.append({"epoch": epoch, "train_loss": loss.item(), "val_loss": val_loss})
        if val_loss < old_best_loss:
            old_state, old_best_loss, old_best_epoch = state_copy(reference), val_loss, epoch
        if epoch - old_best_epoch >= kwargs["patience"]:
            break
    assert history == old_history
    assert (best_epoch, best_loss) == (old_best_epoch, old_best_loss)
    assert all(torch.equal(value, old_state[key]) for key, value in optimized.state_dict().items())
    assert features.grad is None
