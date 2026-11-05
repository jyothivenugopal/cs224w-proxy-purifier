"""Small-graph integration tests; no model/data download or Cora retraining."""
import hashlib
import json
import os
import shutil

import pytest
import torch
import torch.nn.functional as F

from gnn import GCNEncoderClassifier, freeze
from train_cora import graph_fingerprint
import train_distillation
from train_distillation import compare_reload_logits, load_bundle, load_inference, scores, train_experiment


@pytest.fixture
def bundle(tmp_path):
    torch.manual_seed(12)
    n = 12
    path = tmp_path / "source"
    path.mkdir()
    masks = {name: torch.zeros(n, dtype=torch.bool)
             for name in ("train_mask", "val_mask", "test_mask")}
    masks["train_mask"][:6] = True
    masks["val_mask"][6:9] = True
    masks["test_mask"][9:] = True
    nodes = torch.arange(n)
    graph = {"x": torch.rand(n, 5), "edge_index": torch.stack((nodes, nodes.roll(1))),
             "y": nodes % 3, "node_index": nodes, "node_index_kind": "pyg_planetoid_row", **masks}
    graph["graph_id"] = graph_fingerprint(graph)
    config = {"in_dim": 5, "hidden_dim": 5, "embedding_dim": 4, "num_classes": 3, "dropout": .2}
    backbone = freeze(GCNEncoderClassifier(**config))
    with torch.no_grad():
        z = backbone.encode(graph["x"], graph["edge_index"])
    identity = {key: graph[key] for key in ("graph_id", "node_index", "node_index_kind", *masks)}
    teacher = {**identity, "embeddings": F.normalize(torch.randn(n, 6), dim=-1),
               "alignment_mask": masks["train_mask"], "text_sha256": "a" * 64,
               "text_metadata": {"text_alignment_verified": True, "graph_id": graph["graph_id"],
                                 "text_sha256": "a" * 64}}
    for name, value in {
        "graph.pt": graph,
        "checkpoint.pt": {"graph_id": graph["graph_id"], "model_config": config,
                          "model_state_dict": backbone.state_dict(), "training_config": {"seed": 12}},
        "embeddings.pt": {**identity, "embeddings": z, "y": graph["y"]},
        "teacher_embeddings.pt": teacher,
    }.items():
        torch.save(value, path / name)
    return path


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def digest_files(path):
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in path.iterdir() if f.is_file()}


def run_small(bundle, destination, **kwargs):
    return train_experiment(bundle, output_dir=destination, alignment_epochs=3,
                            head_epochs=5, patience=2, hidden_dim=8, dropout=.1,
                            latency_runs=2, latency_warmup=1, **kwargs)


def test_all_variants_freeze_reload_and_input_integrity(bundle, tmp_path):
    before = digest_files(bundle)
    output = run_small(bundle, tmp_path / "fit")
    graph, checkpoint, gcn = [load(bundle / name) for name in ("graph.pt", "checkpoint.pt", "embeddings.pt")]
    summary = json.loads((output / "metrics.json").read_text())
    assert set(summary["variants"]) == {"gcn", "proxy", "purifier", "full"}
    assert summary["protocol"]["alignment_nodes"] == 6
    assert summary["source_backbone_seed"] == 12
    assert before == digest_files(bundle)
    # Reload and prediction must work after every source artifact, including teacher, disappears.
    shutil.rmtree(bundle)
    for variant, metrics in summary["variants"].items():
        saved = load(output / variant / "checkpoint.pt")
        restored = load_inference(output / variant / "checkpoint.pt")
        assert not restored.training
        assert all(not p.requires_grad and p.grad is None for p in restored.parameters())
        for name, value in checkpoint["model_state_dict"].items():
            assert torch.equal(saved["model_state_dict"][f"backbone.{name}"], value)
        representations = load(output / variant / "representations.pt")
        with torch.no_grad():
            logits = restored(graph["x"], graph["edge_index"])
            cached_logits = restored.head(representations["embeddings"])
        torch.testing.assert_close(logits, cached_logits)
        assert torch.equal(cached_logits, representations["reference_logits"])
        assert metrics["scores"]["test"] == scores(representations["reference_logits"], graph["y"], graph["test_mask"])
        assert "reference_logits" in metrics["score_reference"]
        assert metrics["head_selection_hit_cap"] == (metrics["best_head_epoch"] == 5)
        assert torch.isfinite(logits).all()
        assert logits.shape == (12, 3)
        if variant == "gcn":
            assert torch.equal(representations["embeddings"], gcn["embeddings"])
        assert all(metrics["checks"].values())
        assert metrics["alignment_epochs_run"] == (0 if variant == "gcn" else 3)
        history = json.loads((output / variant / "history.json").read_text())
        expected_epoch = min(history["head"], key=lambda item: item["val_loss"])["epoch"]
        assert metrics["best_head_epoch"] == expected_epoch
        assert metrics["latency"]["full_graph_gcn_representation_head"]["median_ms"] > 0
        if variant in ("proxy", "purifier"):
            assert all(row["kl"] == 0 for row in history["alignment"])
        elif variant == "full":
            assert metrics["lambda_kl_used"] == pytest.approx(1e-3)
            assert all(row["kl"] > 0 for row in history["alignment"])


def test_held_out_teacher_vectors_do_not_influence_any_fit(bundle, tmp_path):
    original = run_small(bundle, tmp_path / "original")
    teacher = load(bundle / "teacher_embeddings.pt")
    outside = ~teacher["alignment_mask"]
    teacher["embeddings"][outside] = F.normalize(torch.randn_like(teacher["embeddings"][outside]) * 100, dim=-1)
    torch.save(teacher, bundle / "teacher_embeddings.pt")
    changed = run_small(bundle, tmp_path / "changed")
    for variant in ("gcn", "proxy", "purifier", "full"):
        first = load(original / variant / "checkpoint.pt")["model_state_dict"]
        second = load(changed / variant / "checkpoint.pt")["model_state_dict"]
        assert all(torch.equal(first[key], second[key]) for key in first)
        assert (original / variant / "history.json").read_bytes() == (changed / variant / "history.json").read_bytes()


def test_test_labels_do_not_influence_training_or_selection(bundle, tmp_path):
    original = run_small(bundle, tmp_path / "original", variants=("full",))
    graph = load(bundle / "graph.pt")
    graph["y"][graph["test_mask"]] = (graph["y"][graph["test_mask"]] + 1) % 3
    graph["graph_id"] = graph_fingerprint(graph)
    torch.save(graph, bundle / "graph.pt")
    for name in ("checkpoint.pt", "embeddings.pt", "teacher_embeddings.pt"):
        artifact = load(bundle / name)
        artifact["graph_id"] = graph["graph_id"]
        if "y" in artifact:
            artifact["y"] = graph["y"]
        if "text_metadata" in artifact:
            artifact["text_metadata"]["graph_id"] = graph["graph_id"]
        torch.save(artifact, bundle / name)
    changed = run_small(bundle, tmp_path / "changed", variants=("full",))
    first = load(original / "full/checkpoint.pt")["model_state_dict"]
    second = load(changed / "full/checkpoint.pt")["model_state_dict"]
    assert all(torch.equal(first[key], second[key]) for key in first)
    assert (original / "full/history.json").read_bytes() == (changed / "full/history.json").read_bytes()


@pytest.mark.parametrize("case", ["graph_id", "node_order", "mask", "alignment_mask", "nan",
                                   "gcn_values", "shape", "overlap", "text_identity"])
def test_mismatched_bundle_is_rejected(bundle, case):
    name = "teacher_embeddings.pt"
    artifact = load(bundle / name)
    if case == "graph_id":
        artifact["graph_id"] = "wrong"
    elif case == "node_order":
        artifact["node_index"] = artifact["node_index"].roll(1)
    elif case == "mask":
        artifact["val_mask"] = artifact["val_mask"].roll(1)
    elif case == "alignment_mask":
        artifact["alignment_mask"] = torch.ones(12, dtype=torch.bool)
    elif case == "nan":
        artifact["embeddings"][0, 0] = float("nan")
    elif case == "gcn_values":
        name = "embeddings.pt"
        artifact = load(bundle / name)
        artifact["embeddings"] += 1
    elif case == "shape":
        artifact["embeddings"] = artifact["embeddings"][:-1]
    elif case == "text_identity":
        artifact["text_metadata"]["text_alignment_verified"] = False
    elif case == "overlap":
        for filename in ("graph.pt", "embeddings.pt", "teacher_embeddings.pt"):
            value = load(bundle / filename)
            value["val_mask"][0] = True
            torch.save(value, bundle / filename)
        with pytest.raises(ValueError, match="overlap"):
            load_bundle(bundle)
        return
    torch.save(artifact, bundle / name)
    with pytest.raises(ValueError):
        load_bundle(bundle)


@pytest.mark.parametrize("config", [{"lambda_kl": float("nan")}, {"alignment_lr": 0},
                                   {"alignment_epochs": 0}, {"variants": ("full", "full")}])
def test_invalid_config_is_rejected_before_outputs(bundle, tmp_path, config):
    destination = tmp_path / "invalid"
    with pytest.raises(ValueError):
        train_experiment(bundle, output_dir=destination, **config)
    assert not destination.exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware unavailable")
def test_cuda_training_and_teacher_free_reload(bundle, tmp_path):
    result = run_small(bundle, tmp_path / "cuda", device="cuda", variants=("full",))
    restored = load_inference(result / "full/checkpoint.pt", "cuda")
    graph = load(bundle / "graph.pt")
    with torch.no_grad():
        output = restored(graph["x"].cuda(), graph["edge_index"].cuda())
    assert output.is_cuda and torch.isfinite(output).all()
    metrics = json.loads((result / "metrics.json").read_text())
    assert metrics["runtime"]["device"] == "cuda"
    assert metrics["runtime"]["deterministic_algorithms"] is True
    assert metrics["runtime"]["deterministic_warn_only"] is True
    assert metrics["runtime"]["cuda_matmul_allow_tf32"] is False
    assert metrics["runtime"]["cudnn_deterministic"] is True
    # Saved artifacts must have no CUDA storage dependency, and CPU inference must agree numerically.
    checkpoint = torch.load(result / "full/checkpoint.pt", weights_only=True)
    representations = torch.load(result / "full/representations.pt", weights_only=True)
    assert all(value.device.type == "cpu" for value in checkpoint["model_state_dict"].values())
    assert all(value.device.type == "cpu" for value in representations.values() if isinstance(value, torch.Tensor))
    cpu_model = load_inference(result / "full/checkpoint.pt", "cpu")
    with torch.no_grad():
        cpu_logits = cpu_model(graph["x"], graph["edge_index"])
    assert cpu_logits.device.type == "cpu" and torch.isfinite(cpu_logits).all()
    compare_reload_logits(cpu_logits, output.cpu(), graph)


def test_near_tied_reload_preserves_reference_scores_and_reports_changes(bundle, tmp_path, monkeypatch):
    cached = load(bundle / "embeddings.pt")
    # This cache difference is inside load_bundle's numerical tolerance.
    cached["embeddings"][9, 0] += 8e-6
    torch.save(cached, bundle / "embeddings.pt")
    graph, _, _, _, backbone = load_bundle(bundle)
    with torch.no_grad():
        fresh_z = backbone.encode(graph["x"], graph["edge_index"])
    original_fit_alignment = train_distillation.fit_alignment
    captured = {}

    def capture_representation(model, *args, **kwargs):
        history = original_fit_alignment(model, *args, **kwargs)
        captured["representation"] = model
        return history

    def construct_near_tied_head(head, features, labels, train_mask, val_mask, **kwargs):
        # Construct a decision boundary between the real cached and fresh full-model features.
        with torch.no_grad():
            fresh_features = captured["representation"](fresh_z)
            difference = features[9] - fresh_features[9]
            coordinate = int(difference.abs().argmax())
            direction = difference[coordinate].sign()
            head.weight.zero_()
            head.bias.fill_(-1)
            head.bias[1] = 0
            head.weight[0, coordinate] = direction
            head.bias[0] = -direction * (features[9, coordinate] + fresh_features[9, coordinate]) / 2
            val_loss = F.cross_entropy(head(features[val_mask]), labels[val_mask]).item()
        freeze(head)
        epoch = kwargs["epochs"]
        return [{"epoch": epoch, "train_loss": 1.0, "val_loss": val_loss}], epoch, val_loss

    monkeypatch.setattr(train_distillation, "fit_alignment", capture_representation)
    monkeypatch.setattr(train_distillation, "fit_head", construct_near_tied_head)
    output = run_small(bundle, tmp_path / "near_tie", variants=("full",))
    saved = load(output / "full/representations.pt")
    model = load_inference(output / "full/checkpoint.pt")
    with torch.no_grad():
        fresh_logits = model(graph["x"], graph["edge_index"])
    reference_logits = saved["reference_logits"]
    metrics = json.loads((output / "full/metrics.json").read_text())
    assert metrics["scores"]["test"] == scores(reference_logits, graph["y"], graph["test_mask"])
    assert scores(fresh_logits, graph["y"], graph["test_mask"])["accuracy"] != metrics["scores"]["test"]["accuracy"]
    assert metrics["reload_comparison"]["prediction_changes"] == {"all": 1, "train": 0, "val": 0, "test": 1}
    assert 0 < metrics["reload_comparison"]["max_abs_logit_difference"] < 2e-5
    assert metrics["head_selection_hit_cap"] is True
    assert metrics["checks"]["teacher_free_reload_logits"] is True
    # The relaxed prediction check must still reject materially corrupted logits.
    corrupted = fresh_logits.clone()
    corrupted[9, 0] += .1
    with pytest.raises(AssertionError):
        compare_reload_logits(corrupted, reference_logits, graph)


def test_shared_setup_preserves_cpu_fits_and_full_torch_seed(bundle, tmp_path, monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    # A seed outside NumPy's range remains valid for the public Torch training API.
    seed = 2 ** 32 + 42
    shared = run_small(bundle, tmp_path / "shared_setup", seed=seed)
    metrics = json.loads((shared / "metrics.json").read_text())
    assert metrics["config"]["seed"] == seed
    assert metrics["runtime"]["deterministic_algorithms"] is True
    assert metrics["runtime"]["deterministic_warn_only"] is False
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"

    def previous_cpu_setup(config, device):
        device = train_distillation.resolve_device(device)
        torch.set_num_threads(config["cpu_threads"])
        torch.use_deterministic_algorithms(True)
        return device

    monkeypatch.setattr(train_distillation, "setup", previous_cpu_setup)
    previous = run_small(bundle, tmp_path / "previous_setup", seed=seed)
    for variant in ("gcn", "proxy", "purifier", "full"):
        shared_state = load(shared / variant / "checkpoint.pt")["model_state_dict"]
        previous_state = load(previous / variant / "checkpoint.pt")["model_state_dict"]
        assert all(torch.equal(shared_state[key], previous_state[key]) for key in shared_state)
        assert (shared / variant / "history.json").read_bytes() == (previous / variant / "history.json").read_bytes()
