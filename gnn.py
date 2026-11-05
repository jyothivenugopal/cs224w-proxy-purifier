"""Reusable Cora GCN encoder and device helpers."""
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
            raise RuntimeError("CUDA was requested, but no CUDA device is available.")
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
