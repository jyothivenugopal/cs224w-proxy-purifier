"""Train and verify a frozen Cora GCN encoder. Run: python train_cora.py."""
import copy
import hashlib
import json
import platform
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric
from torch import nn
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from torch_geometric.transforms import NormalizeFeatures

CONFIG = {
    "seed": 42,
    "hidden_dim": 64,
    "embedding_dim": 64,
    "dropout": 0.5,
    "learning_rate": 0.01,
    "weight_decay": 5e-4,
    "max_epochs": 500,
    "patience": 100,
    "cpu_threads": 2,
}


def setup(config):
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    return torch.device("cpu")


class DirectPlanetoid(Planetoid):
    # Same upstream dataset, direct raw endpoint avoids GitHub HTML/redirect headers.
    url = "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data"


def load_cora(root):
    dataset = DirectPlanetoid(str(root), name="Cora", split="public",
                       transform=NormalizeFeatures())
    data = dataset[0]
    assert data.x.shape == (2708, 1433)
    assert dataset.num_classes == 7
    masks = [data.train_mask, data.val_mask, data.test_mask]
    assert [int(m.sum()) for m in masks] == [140, 500, 1000]
    assert all(m.dtype == torch.bool for m in masks)
    assert not ((masks[0] & masks[1]) | (masks[0] & masks[2]) |
                (masks[1] & masks[2])).any()
    print(f"Cora: {data.num_nodes} nodes, {data.num_features} features, "
          f"{data.num_edges} directed edge entries; split = 140/500/1000")
    return data


GRAPH_KEYS = ("x", "edge_index", "y", "train_mask", "val_mask", "test_mask")


def graph_fingerprint(tensors):
    digest = hashlib.sha256()
    for key in GRAPH_KEYS:
        value = tensors[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class GCNEncoderClassifier(nn.Module):
    """Two GCN encoder layers, then a separate linear classification head."""

    def __init__(self, in_dim=1433, hidden_dim=64, embedding_dim=64,
                 num_classes=7, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim, cached=False)
        self.conv2 = GCNConv(hidden_dim, embedding_dim, cached=False)
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.dropout = dropout

    def encode(self, x, edge_index):
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return F.relu(self.conv2(h, edge_index))

    def forward(self, x, edge_index):
        z = self.encode(x, edge_index)
        return self.classifier(F.dropout(z, p=self.dropout, training=self.training))


def freeze(model):
    model.eval()
    model.requires_grad_(False)
    return model


def train(model, data, config):
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    best_loss, best_epoch, best_state = float("inf"), 0, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(data.x, data.edge_index)
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(data.x, data.edge_index)[data.val_mask]
            val_loss = F.cross_entropy(val_logits, data.y[data.val_mask]).item()
        if not np.isfinite(val_loss):
            raise RuntimeError("Non-finite validation loss; do not export this run.")
        history.append({"epoch": epoch, "train_loss": loss.item(), "val_loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 50 == 0:
            print(f"Epoch {epoch:3d}: train loss={loss.item():.4f}; val loss={val_loss:.4f}")
        if epoch - best_epoch >= config["patience"]:
            break
    if best_state is None:
        raise RuntimeError("No valid checkpoint was selected.")
    model.load_state_dict(best_state)
    freeze(model)
    print(f"Restored epoch {best_epoch}; validation loss={best_loss:.4f}")
    return {"best_epoch": best_epoch, "best_val_loss": best_loss,
            "epochs_run": epoch, "training_seconds": time.perf_counter() - started,
            "history": history}


def classification_metrics(logits, labels, mask):
    truth, pred = labels[mask], logits[mask].argmax(dim=-1)
    counts = torch.bincount(truth * 7 + pred, minlength=49).reshape(7, 7).float()
    tp = counts.diagonal()
    per_class_f1 = 2 * tp / (counts.sum(0) + counts.sum(1)).clamp(min=1)
    return {"accuracy": float((pred == truth).float().mean()),
            "macro_f1": float(per_class_f1.mean()), "n_nodes": int(mask.sum())}


def benchmark_cpu(fn, warmup=20, repeats=100):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        measurements = []
        for _ in range(repeats):
            started = time.perf_counter()
            fn()
            measurements.append(1000 * (time.perf_counter() - started))
    return {"median_ms": statistics.median(measurements),
            "p95_ms": float(np.percentile(measurements, 95)),
            "warmup": warmup, "repeats": repeats}


def evaluate(model, data):
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    with torch.no_grad():
        z = model.encode(data.x, data.edge_index).detach().cpu()
        logits = model.classifier(z)
    assert z.shape == (data.num_nodes, model.classifier.in_features) and torch.isfinite(z).all()
    assert not z.requires_grad
    scores = {name: classification_metrics(logits, data.y, data[f"{name}_mask"])
              for name in ("train", "val", "test")}
    latency = {
        "full_graph_gcn_and_head": benchmark_cpu(lambda: model(data.x, data.edge_index)),
        "head_on_cached_embeddings": benchmark_cpu(lambda: model.classifier(z)),
        "scope": "All 2708 nodes, warm CPU, no disk I/O or preprocessing; GCN cached=False",
    }
    print(json.dumps(scores, indent=2))
    return z, logits, scores, latency


def save_artifacts(out, model, data, model_config, config, run, z, scores, latency):
    out.mkdir(parents=True, exist_ok=False)
    tensors = {key: data[key].detach().cpu().clone() for key in GRAPH_KEYS}
    graph_id = graph_fingerprint(tensors)
    identity = {"schema_version": 1, "graph_id": graph_id,
                "node_index_kind": "pyg_planetoid_row", "paper_ids": None,
                "text_alignment_status": "UNRESOLVED: verified row-to-paper mapping required"}
    versions = {"python": platform.python_version(), "torch": str(torch.__version__),
                "torch_geometric": str(torch_geometric.__version__), "numpy": str(np.__version__)}
    torch.save({**identity, **tensors, "node_index": torch.arange(data.num_nodes),
                "dataset": "Cora", "split": "public", "transform": "NormalizeFeatures"},
               out / "graph.pt")
    torch.save({**identity, "model_config": model_config, "training_config": config,
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "best_epoch": run["best_epoch"], "best_val_loss": run["best_val_loss"],
                "versions": versions, "freeze_on_load": True}, out / "checkpoint.pt")
    torch.save({**identity, "embeddings": z, "node_index": torch.arange(data.num_nodes),
                **{k: tensors[k] for k in ("y", "train_mask", "val_mask", "test_mask")}},
               out / "embeddings.pt")
    metrics = {**identity, "config": config, "model_config": model_config,
               "architecture": f"GCN {model_config['in_dim']}->{model_config['hidden_dim']}->"
                               f"{model_config['embedding_dim']}, ReLU after each layer, "
                               f"Linear {model_config['embedding_dim']}->{model_config['num_classes']}",
               "protocol": "Transductive public split; train labels only; best validation loss",
               "versions": versions, "runtime": {"device": "cpu", "platform": platform.platform(),
               "machine": platform.machine(), "threads": torch.get_num_threads()},
               "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "run": {k: v for k, v in run.items() if k != "history"},
               "scores": scores, "latency": latency,
               "limitation": "One seed, one runtime; not a multi-seed final project benchmark"}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out / "training_history.json").write_text(json.dumps(run["history"], indent=2) + "\n")
    return out


def verify_artifacts(out):
    ckpt = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
    graph = torch.load(out / "graph.pt", map_location="cpu", weights_only=True)
    export = torch.load(out / "embeddings.pt", map_location="cpu", weights_only=True)
    metrics = json.loads((out / "metrics.json").read_text())
    assert graph_fingerprint(graph) == graph["graph_id"] == ckpt["graph_id"] == export["graph_id"]
    assert metrics["graph_id"] == graph["graph_id"]
    assert torch.equal(export["node_index"], torch.arange(2708))
    assert torch.equal(graph["node_index"], export["node_index"])
    for key in ("y", "train_mask", "val_mask", "test_mask"):
        assert torch.equal(export[key], graph[key])
    restored = GCNEncoderClassifier(**ckpt["model_config"])
    restored.load_state_dict(ckpt["model_state_dict"])
    freeze(restored)  # requires_grad and eval mode are not stored in a state_dict.
    with torch.no_grad():
        fresh_z = restored.encode(graph["x"], graph["edge_index"])
        fresh_logits = restored(graph["x"], graph["edge_index"])
        torch.testing.assert_close(fresh_z, export["embeddings"], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(fresh_logits, restored.classifier(export["embeddings"]),
                                   rtol=1e-5, atol=1e-6)
        for name in ("train", "val", "test"):
            recalculated = classification_metrics(fresh_logits, graph["y"], graph[f"{name}_mask"])
            for key, value in recalculated.items():
                assert np.isclose(value, metrics["scores"][name][key], rtol=1e-6, atol=1e-8)
        val_loss = F.cross_entropy(fresh_logits[graph["val_mask"]], graph["y"][graph["val_mask"]]).item()
        assert np.isclose(val_loss, ckpt["best_val_loss"], rtol=1e-6, atol=1e-8)
    assert not any(p.requires_grad for p in restored.parameters())
    expected_shape = (2708, ckpt["model_config"]["embedding_dim"])
    assert export["embeddings"].shape == expected_shape
    assert torch.isfinite(export["embeddings"]).all()
    result = {"passed": True, "embedding_shape": list(expected_shape), "graph_id": graph["graph_id"],
              "checks": ["graph fingerprint", "row order and masks", "checkpoint reload",
                         "embedding equality", "logit equality", "frozen parameters", "saved scores",
                         "selected validation loss"]}
    (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {out}: embeddings {list(expected_shape)}, matching checkpoint, graph, masks and scores.")
    return restored, graph, export


def main():
    device = setup(CONFIG)
    data = load_cora(Path("data")).to(device)
    model_config = {"in_dim": data.num_features, "hidden_dim": CONFIG["hidden_dim"],
                    "embedding_dim": CONFIG["embedding_dim"], "num_classes": 7,
                    "dropout": CONFIG["dropout"]}
    model = GCNEncoderClassifier(**model_config).to(device)
    run = train(model, data, CONFIG)
    z, logits, scores, latency = evaluate(model, data)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path("runs") / f"cora_seed{CONFIG['seed']}_{stamp}"
    save_artifacts(out, model, data, model_config, CONFIG, run, z, scores, latency)
    verify_artifacts(out)
    print(f"Finished. Share the entire output directory: {out.resolve()}")
    return out


if __name__ == "__main__":
    main()
