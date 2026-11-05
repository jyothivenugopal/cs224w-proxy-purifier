"""Train and verify a frozen Cora GCN encoder. Run: python train_cora.py."""
import argparse
import copy
import hashlib
import json
import os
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
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures

from gnn import GCNEncoderClassifier, freeze, resolve_device, synchronize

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


def setup(config, device="cpu"):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = resolve_device(device)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True, warn_only=device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return device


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


def train(model, data, config):
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    best_loss, best_epoch, best_state = float("inf"), 0, None
    history = []
    synchronize(data.x.device)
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
    synchronize(data.x.device)
    print(f"Restored epoch {best_epoch}; validation loss={best_loss:.4f}")
    return {"best_epoch": best_epoch, "best_val_loss": best_loss,
            "epochs_run": epoch, "training_seconds": time.perf_counter() - started,
            "history": history}


def classification_metrics(logits, labels, mask):
    truth, pred = labels[mask], logits[mask].argmax(dim=-1)
    num_classes = logits.shape[-1]
    counts = torch.bincount(truth * num_classes + pred, minlength=num_classes**2)
    counts = counts.reshape(num_classes, num_classes).float()
    tp = counts.diagonal()
    per_class_f1 = 2 * tp / (counts.sum(0) + counts.sum(1)).clamp(min=1)
    return {"accuracy": float((pred == truth).float().mean()),
            "macro_f1": float(per_class_f1.mean()), "n_nodes": int(mask.sum())}


def benchmark(fn, device="cpu", warmup=20, repeats=100):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        measurements = []
        for _ in range(repeats):
            synchronize(device)
            started = time.perf_counter()
            fn()
            synchronize(device)
            measurements.append(1000 * (time.perf_counter() - started))
    return {"median_ms": statistics.median(measurements),
            "p95_ms": float(np.percentile(measurements, 95)),
            "warmup": warmup, "repeats": repeats}


def benchmark_cpu(fn, warmup=20, repeats=100):
    return benchmark(fn, "cpu", warmup, repeats)


def evaluate(model, data):
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    with torch.no_grad():
        z = model.encode(data.x, data.edge_index).detach()
        logits = model.classifier(z)
    assert z.shape == (data.num_nodes, model.classifier.in_features) and torch.isfinite(z).all()
    assert not z.requires_grad
    scores = {name: classification_metrics(logits, data.y, data[f"{name}_mask"])
              for name in ("train", "val", "test")}
    latency = {
        "full_graph_gcn_and_head": benchmark(lambda: model(data.x, data.edge_index), data.x.device),
        "head_on_cached_embeddings": benchmark(lambda: model.classifier(z), data.x.device),
        "scope": f"All {data.num_nodes} nodes, warm {data.x.device}, no disk I/O or preprocessing; GCN cached=False",
    }
    print(json.dumps(scores, indent=2))
    return z.cpu(), logits.cpu(), scores, latency


def save_artifacts(out, model, data, model_config, config, run, z, scores, latency,
                   baseline_logits=None):
    reference = {}
    if baseline_logits is not None:
        baseline_logits = baseline_logits.detach().cpu()
        if (baseline_logits.shape != (data.num_nodes, model_config["num_classes"])
                or not torch.isfinite(baseline_logits).all()):
            raise ValueError("Baseline logits must be finite with one row per node.")
        reference["baseline_logits"] = baseline_logits
    out = Path(out)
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
    torch.save({**identity, **reference, "embeddings": z.detach().cpu(), "node_index": torch.arange(data.num_nodes),
                **{k: tensors[k] for k in ("y", "train_mask", "val_mask", "test_mask")}},
               out / "embeddings.pt")
    metrics = {**identity, "config": config, "model_config": model_config,
               "architecture": f"GCN {model_config['in_dim']}->{model_config['hidden_dim']}->"
                               f"{model_config['embedding_dim']}, ReLU after each layer, "
                               f"Linear {model_config['embedding_dim']}->{model_config['num_classes']}",
               "protocol": "Transductive public split; train labels only; best validation loss",
               "versions": versions, "runtime": {"device": str(data.x.device), "platform": platform.platform(),
               "machine": platform.machine(), "threads": torch.get_num_threads(),
               "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
               "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
               "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")},
               "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "run": {k: v for k, v in run.items() if k != "history"},
               "scores": scores, "latency": latency,
               "limitation": "One seed, one runtime; not a multi-seed final project benchmark"}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out / "training_history.json").write_text(json.dumps(run["history"], indent=2) + "\n")
    return out


def verify_artifacts(out):
    out = Path(out)
    ckpt = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
    graph = torch.load(out / "graph.pt", map_location="cpu", weights_only=True)
    export = torch.load(out / "embeddings.pt", map_location="cpu", weights_only=True)
    metrics = json.loads((out / "metrics.json").read_text())
    assert graph_fingerprint(graph) == graph["graph_id"] == ckpt["graph_id"] == export["graph_id"]
    assert metrics["graph_id"] == graph["graph_id"]
    num_nodes = graph["x"].shape[0]
    assert torch.equal(export["node_index"], torch.arange(num_nodes))
    assert torch.equal(graph["node_index"], export["node_index"])
    for key in ("y", "train_mask", "val_mask", "test_mask"):
        assert torch.equal(export[key], graph[key])
    restored = GCNEncoderClassifier(**ckpt["model_config"])
    restored.load_state_dict(ckpt["model_state_dict"])
    freeze(restored)  # requires_grad and eval mode are not stored in a state_dict.
    cuda_run = metrics["runtime"]["device"].startswith("cuda")
    rtol, atol = (1e-4, 1e-5) if cuda_run else (1e-5, 1e-6)
    with torch.no_grad():
        fresh_z = restored.encode(graph["x"], graph["edge_index"])
        fresh_logits = restored(graph["x"], graph["edge_index"])
        torch.testing.assert_close(fresh_z, export["embeddings"], rtol=rtol, atol=atol)
        torch.testing.assert_close(fresh_logits, restored.classifier(export["embeddings"]),
                                   rtol=rtol, atol=atol)
        reference_logits = export.get("baseline_logits", fresh_logits)
        assert reference_logits.shape == (num_nodes, ckpt["model_config"]["num_classes"])
        assert torch.isfinite(reference_logits).all()
        torch.testing.assert_close(fresh_logits, reference_logits, rtol=rtol, atol=atol)
        for name in ("train", "val", "test"):
            recalculated = classification_metrics(reference_logits, graph["y"], graph[f"{name}_mask"])
            for key, value in recalculated.items():
                assert np.isclose(value, metrics["scores"][name][key], rtol=1e-6, atol=1e-8)
        val_loss = F.cross_entropy(fresh_logits[graph["val_mask"]], graph["y"][graph["val_mask"]]).item()
        assert np.isclose(val_loss, ckpt["best_val_loss"], rtol=rtol, atol=atol)
    assert not any(p.requires_grad for p in restored.parameters())
    expected_shape = (num_nodes, ckpt["model_config"]["embedding_dim"])
    assert export["embeddings"].shape == expected_shape
    assert torch.isfinite(export["embeddings"]).all()
    result = {"passed": True, "embedding_shape": list(expected_shape), "graph_id": graph["graph_id"],
              "recompute_device": "cpu", "rtol": rtol, "atol": atol,
              "score_reference": "saved_baseline_logits" if "baseline_logits" in export else "cpu_recompute",
              "cpu_reload_prediction_changes": int((fresh_logits.argmax(-1) != reference_logits.argmax(-1)).sum()),
              "checks": ["graph fingerprint", "row order and masks", "checkpoint reload",
                         "embedding equality", "logit equality", "frozen parameters", "saved scores",
                         "selected validation loss"]}
    (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {out}: embeddings {list(expected_shape)}, matching checkpoint, graph, masks and scores.")
    return restored, graph, export


def run(root="data", output_dir="runs", config=None, device="cpu"):
    config = {**CONFIG, **(config or {})}
    device = setup(config, device)
    data = load_cora(Path(root)).to(device)
    model_config = {"in_dim": data.num_features, "hidden_dim": config["hidden_dim"],
                    "embedding_dim": config["embedding_dim"], "num_classes": 7,
                    "dropout": config["dropout"]}
    model = GCNEncoderClassifier(**model_config).to(device)
    training = train(model, data, config)
    z, logits, scores, latency = evaluate(model, data)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path(output_dir) / f"cora_seed{config['seed']}_{stamp}"
    save_artifacts(out, model, data, model_config, config, training, z, scores, latency,
                   baseline_logits=logits)
    verify_artifacts(out)
    print(f"Finished. Share the entire output directory: {out}")
    return out


def main(argv=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    parser.add_argument("--max-epochs", type=int, default=CONFIG["max_epochs"])
    args = parser.parse_args(argv)
    return run(args.data_dir, args.output_dir,
               {"seed": args.seed, "max_epochs": args.max_epochs}, args.device)


if __name__ == "__main__":
    main(None)
