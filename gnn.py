"""Reusable Cora GCN encoder and device helpers."""
import platform

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv


def resolve_device(device="cpu"):
    if str(device) == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Device must be cpu, cuda, or auto.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but no CUDA device is available. "
                               "In Colab, choose Runtime → Change runtime type → T4 GPU, "
                               "then save and reconnect.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {device.index} is not available.")
    return device


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


class GCNEncoderClassifier(nn.Module):
    """Two GCN encoder layers followed by a linear classification head."""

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
    return model.eval().requires_grad_(False)


def check_runtime(device="auto"):
    """Probe real GCN forward/backward support without advancing experiment RNG state."""
    device = resolve_device(device)
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices), torch.inference_mode(False), torch.enable_grad():
        model = GCNEncoderClassifier(in_dim=3, hidden_dim=4, embedding_dim=4,
                                     num_classes=2, dropout=0).to(device)
        x = torch.tensor([[1., 0., 1.], [0., 1., 1.], [1., 1., 0.], [1., 1., 1.]], device=device)
        edges = torch.tensor([[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]], device=device)
        labels = torch.tensor([0, 1, 0, 1], device=device)
        loss = F.cross_entropy(model(x, edges), labels)
        loss.backward()
        synchronize(device)
        if not bool(torch.isfinite(loss)) or any(
            parameter.grad is None or not bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
        ):
            raise RuntimeError(f"GCN runtime probe on {device} produced non-finite loss or missing/non-finite gradients.")
    properties = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    return {"device": str(device), "device_name": properties.name if properties else platform.processor() or platform.machine(),
            "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
            "cuda_capability": [properties.major, properties.minor] if properties else None,
            "total_memory_gib": round(properties.total_memory / 1024 ** 3, 2) if properties else None,
            "gcn_forward_backward": "passed"}
