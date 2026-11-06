from types import SimpleNamespace
import json
import sys

import pytest
import torch
from torch_geometric.data import Data

import embed_cora
import gnn
import train_cora


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA hardware unavailable"))]


def test_backwards_imports_and_unavailable_cuda(monkeypatch, tmp_path):
    assert train_cora.GCNEncoderClassifier is gnn.GCNEncoderClassifier
    assert train_cora.freeze is gnn.freeze
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert gnn.resolve_device("auto") == torch.device("cpu")
    with pytest.raises(RuntimeError, match="Runtime.*Change runtime type.*T4 GPU"):
        gnn.check_runtime("cuda")
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        train_cora.run(root=tmp_path, device="cuda")
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        embed_cora.generate(tmp_path, tmp_path / "text", tmp_path / "metadata", device="cuda")


def test_imported_main_ignores_notebook_arguments(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["ipykernel", "-f", "connection.json"])
    monkeypatch.setattr(train_cora, "run", lambda *args: tmp_path)
    assert train_cora.main() == tmp_path


@pytest.mark.parametrize("device", DEVICES)
def test_gcn_training_freeze_and_portable_export(tmp_path, device):
    config = {**train_cora.CONFIG, "max_epochs": 4, "patience": 3}
    resolved = train_cora.setup(config, device)
    data = Data(
        x=torch.randn(9, 5),
        edge_index=torch.tensor([[0, 1, 1, 2, 2, 0, 3, 4, 5, 6, 7, 8],
                                 [1, 0, 2, 1, 0, 2, 4, 5, 3, 7, 8, 6]]),
        y=torch.arange(9) % 3,
        train_mask=torch.arange(9) < 3,
        val_mask=(torch.arange(9) >= 3) & (torch.arange(9) < 6),
        test_mask=torch.arange(9) >= 6,
    ).to(resolved)
    model_config = dict(in_dim=5, hidden_dim=8, embedding_dim=4, num_classes=3, dropout=0.2)
    model = gnn.GCNEncoderClassifier(**model_config).to(resolved)
    training = train_cora.train(model, data, config)
    frozen = {key: value.detach().clone() for key, value in model.state_dict().items()}
    z, logits, scores, latency = train_cora.evaluate(model, data)
    assert z.device.type == logits.device.type == "cpu"
    assert z.shape == (9, 4)
    assert not model.training and not any(parameter.requires_grad for parameter in model.parameters())
    assert all(torch.equal(value, frozen[key]) for key, value in model.state_dict().items())
    out = tmp_path / "run"
    train_cora.save_artifacts(out, model, data, model_config, config, training, z, scores, latency,
                              baseline_logits=logits)
    restored, graph, exported = train_cora.verify_artifacts(out)
    assert next(restored.parameters()).device.type == "cpu"
    assert exported["embeddings"].device.type == "cpu"
    for key in train_cora.GRAPH_KEYS:
        assert graph[key].device.type == "cpu"
    assert torch.equal(exported["node_index"], torch.arange(9))
    assert torch.equal(exported["train_mask"], data.train_mask.cpu())
    assert torch.equal(exported["baseline_logits"], logits)
    if device == "cpu":
        del exported["baseline_logits"]
        torch.save(exported, out / "embeddings.pt")
        train_cora.verify_artifacts(out)


def test_benchmark_synchronizes_each_measurement(monkeypatch):
    events = []
    monkeypatch.setattr(train_cora, "synchronize", lambda device: events.append("sync"))
    train_cora.benchmark(lambda: events.append("forward"), "cuda", warmup=2, repeats=3)
    assert events == ["forward", "forward"] + ["sync", "forward", "sync"] * 3


def test_cpu_simulated_cuda_near_tie_uses_saved_score_reference(tmp_path):
    data = Data(
        x=torch.ones(6, 2), edge_index=torch.empty((2, 0), dtype=torch.long),
        y=torch.zeros(6, dtype=torch.long), train_mask=torch.arange(6) < 2,
        val_mask=(torch.arange(6) >= 2) & (torch.arange(6) < 4),
        test_mask=torch.arange(6) >= 4,
    )
    model_config = dict(in_dim=2, hidden_dim=3, embedding_dim=3, num_classes=2, dropout=0)
    model = gnn.GCNEncoderClassifier(**model_config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    gnn.freeze(model)
    with torch.no_grad():
        z = model.encode(data.x, data.edge_index)
        logits = model(data.x, data.edge_index)
    reference = logits.clone()
    reference[:, 1] += 1e-6
    scores = {name: train_cora.classification_metrics(reference, data.y, data[f"{name}_mask"])
              for name in ("train", "val", "test")}
    assert scores["test"]["accuracy"] == 0
    assert train_cora.classification_metrics(logits, data.y, data.test_mask)["accuracy"] == 1
    training = {"best_epoch": 1, "best_val_loss": float(torch.nn.functional.cross_entropy(
        reference[data.val_mask], data.y[data.val_mask])), "history": []}
    out = tmp_path / "near_tie"
    train_cora.save_artifacts(out, model, data, model_config, train_cora.CONFIG,
                              training, z, scores, {}, baseline_logits=reference)
    # Exercise CUDA tolerances on CPU; this is not a hardware execution test.
    metrics_path = out / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics["runtime"]["device"] = "cuda"
    metrics_path.write_text(json.dumps(metrics))
    train_cora.verify_artifacts(out)
    verification = json.loads((out / "verification.json").read_text())
    assert verification["score_reference"] == "saved_baseline_logits"
    assert verification["cpu_reload_prediction_changes"] == 6
    exported = torch.load(out / "embeddings.pt", weights_only=True)
    exported["baseline_logits"][0, 1] = 0.25
    torch.save(exported, out / "embeddings.pt")
    with pytest.raises(AssertionError):
        train_cora.verify_artifacts(out)


class SmallTeacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = torch.nn.Embedding(16, 384)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.tokens(input_ids))


def tokenize_fixture(texts, **kwargs):
    lengths = [len(text.split()) for text in texts]
    ids = torch.zeros(len(texts), max(lengths), dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, length in enumerate(lengths):
        ids[i, :length] = torch.arange(1, length + 1)
        mask[i, :length] = 1
    return {"input_ids": ids, "attention_mask": mask}


@pytest.mark.parametrize("device", DEVICES)
def test_teacher_batches_export_cpu_and_ignore_padding(device):
    resolved = train_cora.setup({"seed": 42, "cpu_threads": 2}, device)
    model = gnn.freeze(SmallTeacher().to(resolved))
    texts = ["one", "two tokens", "three separate tokens"]
    batched = embed_cora.encode(texts, tokenize_fixture, model, batch_size=3)
    single = embed_cora.encode(texts, tokenize_fixture, model, batch_size=1)
    embed_cora.validate_embeddings(batched, 3)
    torch.testing.assert_close(batched, single, rtol=1e-5, atol=1e-6)
    assert not batched.requires_grad and batched.device.type == "cpu"


@pytest.mark.parametrize("device", DEVICES)
def test_runtime_probe_executes_backward_and_preserves_rng(device, monkeypatch):
    train_cora.setup({"seed": 19, "cpu_threads": 2}, device)
    policy = (torch.are_deterministic_algorithms_enabled(),
              torch.is_deterministic_algorithms_warn_only_enabled())
    cpu_state = torch.random.get_rng_state().clone()
    cuda_state = torch.cuda.get_rng_state().clone() if device == "cuda" else None
    backward_calls = []
    original_backward = torch.Tensor.backward

    def track_backward(tensor, *args, **kwargs):
        backward_calls.append(tensor.device.type)
        return original_backward(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "backward", track_backward)
    with torch.no_grad():
        runtime = gnn.check_runtime(device)
    assert backward_calls == [device]
    assert runtime["device"] == device
    assert runtime["device_name"]
    assert runtime["gcn_forward_backward"] == "passed"
    json.dumps(runtime, allow_nan=False)
    assert torch.equal(cpu_state, torch.random.get_rng_state())
    assert policy == (torch.are_deterministic_algorithms_enabled(),
                      torch.is_deterministic_algorithms_warn_only_enabled())
    if device == "cuda":
        assert torch.equal(cuda_state, torch.cuda.get_rng_state())
        assert len(runtime["cuda_capability"]) == 2
        assert runtime["total_memory_gib"] > 0
    else:
        assert runtime["cuda_capability"] is None
        assert runtime["total_memory_gib"] is None


def test_runtime_probe_rejects_nonfinite_execution(monkeypatch):
    original_forward = gnn.GCNEncoderClassifier.forward

    def nonfinite_forward(self, *args):
        return original_forward(self, *args) * float("nan")

    monkeypatch.setattr(gnn.GCNEncoderClassifier, "forward", nonfinite_forward)
    before = torch.random.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="non-finite"):
        gnn.check_runtime("cpu")
    assert torch.equal(before, torch.random.get_rng_state())
