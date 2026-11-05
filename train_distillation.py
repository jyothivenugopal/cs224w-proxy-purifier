"""Train frozen-GCN ablations, then validation-selected linear classifiers.

Run ``python train_distillation.py --run-dir RUN_DIR --device auto`` after Steps 1 and 2.
Alignment uses training-node teacher vectors for a fixed number of epochs.
"""
import argparse
import json
import math
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_geometric
from torch import nn

from gnn import GCNEncoderClassifier, freeze, resolve_device
from knowledge_compression_loss import KnowledgeCompressionLoss
from proxy_purifier import ProxyPurifier
from train_cora import graph_fingerprint, setup

VARIANTS = ("gcn", "proxy", "purifier", "full")
MASKS = ("train_mask", "val_mask", "test_mask")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def state_copy(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def assert_frozen(model, before):
    if model.training or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise RuntimeError("A frozen module has training mode, gradients, or trainable parameters.")
    if any(not torch.equal(value.detach().cpu(), before[key])
           for key, value in model.state_dict().items()):
        raise RuntimeError("Frozen parameters changed during training.")


def matrix(value, name, rows, columns=None):
    require(isinstance(value, torch.Tensor) and value.ndim == 2,
            f"{name} must be a matrix.")
    require(value.shape[0] == rows and value.shape[1] > 0 and
            (columns is None or value.shape[1] == columns), f"{name} shape mismatch.")
    require(value.dtype == torch.float32 and bool(torch.isfinite(value).all()),
            f"{name} must contain finite float32 values.")


def load_bundle(run_dir):
    """Validate identity, splits, dimensions, and the frozen checkpoint on CPU."""
    run_dir = Path(run_dir)
    graph, checkpoint, gcn, teacher = [
        torch.load(run_dir / name, map_location="cpu", weights_only=True)
        for name in ("graph.pt", "checkpoint.pt", "embeddings.pt", "teacher_embeddings.pt")
    ]
    require(isinstance(graph.get("x"), torch.Tensor) and graph["x"].ndim == 2,
            "Graph features must be a matrix.")
    n = graph["x"].shape[0]
    require(n > 0, "Graph must contain nodes.")
    matrix(graph["x"], "Graph features", n)
    edges, labels = graph["edge_index"], graph["y"]
    require(edges.dtype == torch.long and edges.ndim == 2 and edges.shape[0] == 2,
            "edge_index must be an int64 [2, edges] tensor.")
    require(edges.numel() == 0 or (int(edges.min()) >= 0 and int(edges.max()) < n),
            "edge_index contains an invalid node.")
    require(labels.dtype == torch.long and labels.shape == (n,), "Invalid graph labels.")
    config = checkpoint["model_config"]
    require(config["in_dim"] == graph["x"].shape[1] and config["num_classes"] > 1,
            "Checkpoint feature/class dimensions mismatch.")
    require(int(labels.min()) >= 0 and int(labels.max()) < config["num_classes"],
            "Graph labels exceed the checkpoint classes.")
    expected_rows = torch.arange(n)
    for name, artifact in (("graph", graph), ("GCN", gcn), ("teacher", teacher)):
        require(artifact.get("node_index_kind") == "pyg_planetoid_row", f"{name} row kind mismatch.")
        rows = artifact.get("node_index")
        require(isinstance(rows, torch.Tensor) and rows.dtype == torch.long and
                torch.equal(rows, expected_rows), f"{name} node row order mismatch.")
        for key in MASKS:
            mask = artifact[key]
            require(mask.dtype == torch.bool and mask.shape == (n,) and bool(mask.any()),
                    f"{name} {key} must be a nonempty boolean node mask.")
            require(torch.equal(mask, graph[key]), f"{name} {key} mismatch.")
    require(not bool((graph["train_mask"] & graph["val_mask"] |
                      graph["train_mask"] & graph["test_mask"] |
                      graph["val_mask"] & graph["test_mask"]).any()), "Split masks overlap.")
    fingerprint = graph_fingerprint(graph)
    require(all(artifact.get("graph_id") == fingerprint for artifact in
                (graph, checkpoint, gcn, teacher)), "Graph fingerprint mismatch.")
    require(torch.equal(gcn["y"], labels), "GCN labels mismatch.")
    require(teacher["alignment_mask"].dtype == torch.bool and
            torch.equal(teacher["alignment_mask"], graph["train_mask"]),
            "Teacher alignment mask must equal the training mask.")
    metadata = teacher.get("text_metadata", {})
    require(metadata.get("text_alignment_verified") is True and
            metadata.get("graph_id") == fingerprint and
            metadata.get("text_sha256") == teacher.get("text_sha256") and
            isinstance(teacher.get("text_sha256"), str) and len(teacher["text_sha256"]) == 64,
            "Verified teacher text identity is required.")
    matrix(gcn["embeddings"], "GCN embeddings", n, config["embedding_dim"])
    matrix(teacher["embeddings"], "Teacher embeddings", n)
    backbone = GCNEncoderClassifier(**config)
    backbone.load_state_dict(checkpoint["model_state_dict"])
    freeze(backbone)
    require(all(bool(torch.isfinite(p).all()) for p in backbone.parameters()),
            "Non-finite backbone parameters.")
    with torch.no_grad():
        fresh = backbone.encode(graph["x"], edges)
    require(torch.allclose(fresh, gcn["embeddings"], rtol=1e-4, atol=1e-5),
            "Saved GCN embeddings do not match the checkpoint.")
    return graph, checkpoint, gcn, teacher, backbone


def make_representation(variant, config):
    if variant == "gcn":
        return nn.Identity()
    if variant == "proxy":
        return nn.Linear(config["graph_dim"], config["text_dim"])
    require(variant in ("purifier", "full"), f"Unknown variant: {variant}")
    return ProxyPurifier(**config)


class DistilledClassifier(nn.Module):
    """Teacher-free inference: graph features/edges -> GCN -> representation -> head."""

    def __init__(self, backbone, representation, head):
        super().__init__()
        self.backbone, self.representation, self.head = backbone, representation, head

    def forward(self, x, edge_index):
        return self.head(self.representation(self.backbone.encode(x, edge_index)))


def load_inference(checkpoint_path, device="cpu"):
    """Restore a self-contained checkpoint; no teacher or source run is accessed."""
    device = resolve_device(device)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    require(saved.get("schema_version") == 1, "Unsupported inference checkpoint schema.")
    backbone = GCNEncoderClassifier(**saved["backbone_config"])
    representation = make_representation(saved["variant"], saved["representation_config"])
    model = DistilledClassifier(backbone, representation, nn.Linear(**saved["head_config"]))
    model.load_state_dict(saved["model_state_dict"])
    require(all(bool(torch.isfinite(p).all()) for p in model.parameters()),
            "Non-finite inference checkpoint parameters.")
    return freeze(model.to(device))


def fit_alignment(model, z, teacher, mask, *, epochs, learning_rate, weight_decay, lambda_kl):
    # Slice before the forward pass: neither held-out targets nor their moments enter KCL.
    inputs, targets = z[mask].detach(), teacher[mask].detach()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    objective = KnowledgeCompressionLoss(lambda_kl=lambda_kl)
    history = []
    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, instance, kl = objective(model(inputs), targets, return_parts=True)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite alignment loss; run aborted.")
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch, "loss": loss.item(),
                        "instance": instance.item(), "kl": kl.item()})
    model.zero_grad(set_to_none=True)
    freeze(model)
    return history


def fit_head(head, features, labels, train_mask, val_mask, *, epochs, patience,
             learning_rate, weight_decay):
    """Fit on training labels and select on validation labels; never inspect test rows."""
    features = features.detach()
    optimizer = torch.optim.Adam(head.parameters(), lr=learning_rate, weight_decay=weight_decay)
    history, best_state, best_loss, best_epoch = [], None, math.inf, 0
    for epoch in range(1, epochs + 1):
        head.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(features[train_mask]), labels[train_mask])
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite classifier loss; run aborted.")
        loss.backward()
        optimizer.step()
        head.eval()
        with torch.no_grad():
            val_loss = F.cross_entropy(head(features[val_mask]), labels[val_mask]).item()
        if not math.isfinite(val_loss):
            raise RuntimeError("Non-finite classifier validation loss; run aborted.")
        history.append({"epoch": epoch, "train_loss": loss.item(), "val_loss": val_loss})
        if val_loss < best_loss:
            best_state, best_loss, best_epoch = state_copy(head), val_loss, epoch
        if epoch - best_epoch >= patience:
            break
    head.load_state_dict(best_state)
    head.zero_grad(set_to_none=True)
    freeze(head)
    return history, best_epoch, best_loss


def scores(logits, labels, mask):
    truth, prediction = labels[mask], logits[mask].argmax(-1)
    classes = logits.shape[1]
    counts = torch.bincount(truth * classes + prediction, minlength=classes ** 2).reshape(classes, classes)
    f1 = 2 * counts.diagonal() / (counts.sum(0) + counts.sum(1)).clamp(min=1)
    return {"accuracy": float((truth == prediction).float().mean()),
            "macro_f1": float(f1.mean()), "n_nodes": int(mask.sum())}


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark(fn, device, warmup, repeats):
    samples = []
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        synchronize(device)
        for _ in range(repeats):
            synchronize(device)
            started = time.perf_counter()
            fn()
            synchronize(device)
            samples.append((time.perf_counter() - started) * 1000)
    return {"median_ms": statistics.median(samples),
            "p95_ms": float(torch.tensor(samples, dtype=torch.float64).quantile(.95)),
            "warmup": warmup, "repeats": repeats}


def compare_reload_logits(fresh_logits, reference_logits, masks):
    """Check numerical agreement without treating near-tied argmax changes as corruption."""
    torch.testing.assert_close(fresh_logits, reference_logits, rtol=2e-4, atol=2e-5)
    changed = fresh_logits.argmax(-1) != reference_logits.argmax(-1)
    return {"max_abs_logit_difference": float((fresh_logits - reference_logits).abs().max()),
            "prediction_changes": {"all": int(changed.sum()), **{
                name: int(changed[masks[f"{name}_mask"]].sum())
                for name in ("train", "val", "test")}},
            "rtol": 2e-4, "atol": 2e-5}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def train_experiment(run_dir, device="cpu", *, output_dir=None, variants=VARIANTS,
                     alignment_epochs=200, head_epochs=300, patience=50,
                     alignment_lr=1e-4, head_lr=5e-4, weight_decay=5e-4,
                     hidden_dim=512, dropout=0.1, lambda_kl=1e-3, seed=42,
                     latency_runs=100, latency_warmup=20, cpu_threads=2):
    """Run paired ablations on one fixed backbone; return a new output directory.

    ``seed`` controls representation/head fitting, not backbone pretraining.
    ``purifier`` uses instance alignment only; ``full`` adds diagonal-Gaussian KL.
    """
    variants = tuple(variants)
    require(bool(variants) and len(set(variants)) == len(variants) and
            all(v in VARIANTS for v in variants), "Invalid or repeated variants.")
    for name, value in (("alignment_epochs", alignment_epochs), ("head_epochs", head_epochs),
                        ("patience", patience), ("hidden_dim", hidden_dim),
                        ("latency_runs", latency_runs), ("cpu_threads", cpu_threads)):
        require(type(value) is int and value > 0, f"{name} must be a positive integer.")
    require(type(latency_warmup) is int and latency_warmup >= 0, "Invalid latency_warmup.")
    require(type(seed) is int and 0 <= seed < 2 ** 63 - 1, "Invalid seed.")
    for name, value in (("alignment_lr", alignment_lr), ("head_lr", head_lr),
                        ("weight_decay", weight_decay), ("dropout", dropout), ("lambda_kl", lambda_kl)):
        require(math.isfinite(value) and value >= 0, f"{name} must be finite and nonnegative.")
    require(alignment_lr > 0 and head_lr > 0 and dropout <= 1, "Invalid learning rate or dropout.")
    # NumPy's shared setup seed is 32-bit; preserve the full Torch fitting seed.
    device = setup({"seed": seed % (2 ** 32), "cpu_threads": cpu_threads}, device)
    torch.manual_seed(seed)
    graph, source_checkpoint, gcn, teacher, backbone = load_bundle(run_dir)
    backbone = freeze(backbone.to(device))
    backbone_before = state_copy(backbone)
    teacher_before = teacher["embeddings"].clone()
    z = gcn["embeddings"].detach().clone().to(device)
    targets = teacher["embeddings"].detach().clone().to(device)
    tensors = {key: graph[key].to(device) for key in ("x", "edge_index", "y", *MASKS)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path(output_dir) if output_dir is not None else Path(run_dir).parent / f"distillation_seed{seed}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    config = {"alignment_epochs": alignment_epochs, "head_epochs": head_epochs, "patience": patience,
              "alignment_lr": alignment_lr, "head_lr": head_lr, "weight_decay": weight_decay,
              "hidden_dim": hidden_dim, "dropout": dropout, "lambda_kl": lambda_kl, "seed": seed}
    representation_config = {"graph_dim": z.shape[1], "text_dim": targets.shape[1],
                             "hidden_dim": hidden_dim, "dropout": dropout}
    baseline_path = Path(run_dir) / "metrics.json"
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else None
    if baseline is not None:
        require(baseline.get("graph_id") == graph["graph_id"], "Baseline metrics graph mismatch.")
    summary = {
        "schema_version": 1, "graph_id": graph["graph_id"], "text_sha256": teacher["text_sha256"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "config": config,
        "protocol": {"alignment": "training nodes only; fixed epochs; no teacher-based checkpoint selection",
                     "head": "fresh linear head per frozen representation; minimum validation cross entropy",
                     "test": "scored once per variant after selection", "alignment_nodes": int(graph["train_mask"].sum()),
                     "gcn": "frozen GCN + fresh linear head; distinct from the pretrained baseline head",
                     "seed_scope": "alignment and head seed; backbone checkpoint is fixed",
                     "limitation": "One backbone and one fitting seed per run; no test-based hyperparameter tuning"},
        "runtime": {"device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or platform.machine(),
                    "threads": torch.get_num_threads(), "python": platform.python_version(),
                    "torch": str(torch.__version__), "torch_geometric": str(torch_geometric.__version__),
                    "cuda": torch.version.cuda, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                    "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
                    "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                    "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else None,
                    "cudnn_deterministic": torch.backends.cudnn.deterministic if device.type == "cuda" else None},
        "source_baseline": {"scores": baseline.get("scores"), "label": "Original jointly trained GCN and head"} if baseline else None,
        "source_backbone_seed": source_checkpoint.get("training_config", {}).get("seed"),
        "source_teacher": {key: teacher.get(key) for key in
                           ("model", "revision", "pooling", "normalization", "max_length")},
        "variants": {},
    }
    for variant in variants:
        torch.manual_seed(seed)
        representation = make_representation(variant, representation_config).to(device)
        synchronize(device)
        started = time.perf_counter()
        alignment_history = []
        if variant != "gcn":
            alignment_history = fit_alignment(
                representation, z, targets, tensors["train_mask"], epochs=alignment_epochs,
                learning_rate=alignment_lr, weight_decay=weight_decay,
                lambda_kl=lambda_kl if variant == "full" else 0.0)
        else:
            freeze(representation)
        synchronize(device)
        alignment_seconds = time.perf_counter() - started
        representation_before = state_copy(representation)
        with torch.no_grad():
            features = representation(z).detach()
        matrix(features, "Refined embeddings", len(z))
        torch.manual_seed(seed + 1)
        head = nn.Linear(features.shape[1], source_checkpoint["model_config"]["num_classes"]).to(device)
        synchronize(device)
        started = time.perf_counter()
        head_history, best_epoch, best_val_loss = fit_head(
            head, features, tensors["y"], tensors["train_mask"], tensors["val_mask"],
            epochs=head_epochs, patience=patience, learning_rate=head_lr, weight_decay=weight_decay)
        synchronize(device)
        head_seconds = time.perf_counter() - started
        assert_frozen(backbone, backbone_before)
        assert_frozen(representation, representation_before)
        if targets.requires_grad or targets.grad is not None or not torch.equal(targets.cpu(), teacher_before):
            raise RuntimeError("Teacher embeddings changed during fitting.")
        model = freeze(DistilledClassifier(backbone, representation, head))
        with torch.no_grad():
            logits = head(features)
            all_scores = {name: scores(logits, tensors["y"], tensors[f"{name}_mask"])
                          for name in ("train", "val", "test")}
        latency = {
            "full_graph_gcn_representation_head": benchmark(lambda: model(tensors["x"], tensors["edge_index"]), device, latency_warmup, latency_runs),
            "head_on_cached_representation": benchmark(lambda: head(features), device, latency_warmup, latency_runs),
            "scope": f"All {len(z)} nodes; resident tensors; GCN cached=False; excludes I/O, teacher, and preprocessing; synchronized CUDA when used",
        }
        variant_dir = output / variant
        variant_dir.mkdir()
        saved = {"schema_version": 1, "variant": variant, "graph_id": graph["graph_id"],
                 "backbone_config": source_checkpoint["model_config"],
                 "representation_config": representation_config,
                 "head_config": {"in_features": features.shape[1], "out_features": logits.shape[1]},
                 "model_state_dict": state_copy(model), "freeze_on_load": True,
                 "training_config": config, "best_head_epoch": best_epoch}
        torch.save(saved, variant_dir / "checkpoint.pt")
        torch.save({"embeddings": features.cpu(), "reference_logits": logits.cpu(),
                    "graph_id": graph["graph_id"],
                    "node_index": graph["node_index"], "node_index_kind": "pyg_planetoid_row",
                    "y": graph["y"], **{key: graph[key] for key in MASKS}, "variant": variant},
                   variant_dir / "representations.pt")
        restored = load_inference(variant_dir / "checkpoint.pt", device)
        with torch.no_grad():
            fresh_logits = restored(tensors["x"], tensors["edge_index"])
        reload_comparison = compare_reload_logits(fresh_logits, logits, tensors)
        metrics = {"variant": variant, "scores": all_scores, "best_head_epoch": best_epoch,
                   "score_reference": "Saved reference_logits: selected head on frozen cached representations",
                   "reload_comparison": reload_comparison,
                   "head_selection_hit_cap": best_epoch == head_epochs,
                   "lambda_kl_used": lambda_kl if variant == "full" else 0.0,
                   "best_val_loss": best_val_loss, "head_epochs_run": len(head_history),
                   "alignment_epochs_run": len(alignment_history), "alignment_seconds": alignment_seconds,
                   "head_seconds": head_seconds, "latency": latency,
                   "checks": {"backbone_unchanged": True, "representation_frozen_during_head": True,
                              "teacher_unchanged": True, "teacher_free_reload_logits": True}}
        write_json(variant_dir / "history.json", {"alignment": alignment_history, "head": head_history})
        write_json(variant_dir / "metrics.json", metrics)
        summary["variants"][variant] = metrics
        print(f"{variant:8s} test accuracy={all_scores['test']['accuracy']:.4f}; "
              f"macro-F1={all_scores['test']['macro_f1']:.4f}; head epoch={best_epoch}; "
              f"full-graph median={latency['full_graph_gcn_representation_head']['median_ms']:.3f} ms")
    write_json(output / "metrics.json", summary)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="cpu, cuda, cuda:N, or auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Fitting seeds; source backbone stays fixed")
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=VARIANTS)
    parser.add_argument("--alignment-epochs", type=int, default=200)
    parser.add_argument("--head-epochs", type=int, default=300)
    parser.add_argument("--alignment-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    args = vars(parser.parse_args())
    for seed in args.pop("seeds"):
        print(train_experiment(**args, seed=seed))


if __name__ == "__main__":
    main()
