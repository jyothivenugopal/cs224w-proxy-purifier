"""Train a graph model with a toy teacher. Run on CPU with PyTorch and PyG."""
import argparse
import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.utils import index_to_mask


class GraphNet(nn.Module):
    def __init__(self, conv, input_dim, num_classes):
        super().__init__()
        self.first = conv(input_dim, 16)
        self.second = conv(16, 8)
        self.head = nn.Linear(8, num_classes)

    def encode(self, x, edges):
        return self.second(self.first(x, edges).relu(), edges).relu()

    def forward(self, x, edges):
        return self.head(self.encode(x, edges))


def toy_graph():
    torch.manual_seed(7)
    ids = torch.arange(24)
    y = ids % 3
    x = torch.randn(24, 8)
    x[:, :3] += 1.5 * F.one_hot(y, num_classes=3)
    rings = torch.stack((ids, ids.roll(-3)))
    bridges = torch.tensor([[0, 1, 2], [1, 2, 0]])
    # PyG sends messages from edge_index[0] to edge_index[1]. Add reverse edges here.
    edges = torch.cat((rings, bridges), dim=1)
    edges = torch.cat((edges, edges.flip(0)), dim=1)
    data = Data(x=x, edge_index=edges, y=y, train_mask=ids < 12,
                val_mask=(ids >= 12) & (ids < 18), test_mask=ids >= 18)
    return data, x @ torch.randn(8, 12)


class ProxyPurifier(nn.Module):
    def __init__(self, graph_dim, text_dim, hidden_dim=512, dropout=0.1, residual_scale_init=1.0):
        super().__init__()
        self.proxy = nn.Linear(graph_dim, text_dim)
        self.purifier = nn.Sequential(nn.Linear(graph_dim + text_dim, hidden_dim),
                                      nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, text_dim))
        self.residual_scale = nn.Parameter(torch.full((text_dim,), float(residual_scale_init)))

    def forward(self, z):
        proxy = self.proxy(z)
        residual = self.purifier(torch.cat((z, proxy), dim=-1))
        return proxy + self.residual_scale * residual


def alignment_loss(p, t, kl_weight=0.001, eps=1e-6):
    paired = (p - t).square().sum(dim=-1).mean()
    if kl_weight == 0:
        return paired
    var_p = p.var(dim=0, correction=0) + eps
    var_t = t.var(dim=0, correction=0) + eps
    gap = (p.mean(dim=0) - t.mean(dim=0)).square()
    kl = 0.5 * (var_t.log() - var_p.log() + (var_p + gap) / var_t - 1).sum()
    return paired + kl_weight * kl


class KnowledgeCompressionLoss(nn.Module):
    def __init__(self, lambda_kl=0.001, eps=1e-6):
        super().__init__()
        if lambda_kl < 0 or eps <= 0:
            raise ValueError("Use a nonnegative KL weight and positive variance offset.")
        self.lambda_kl, self.eps = lambda_kl, eps

    def forward(self, p, t):
        if p.ndim != 2 or p.shape != t.shape or not p.size(0):
            raise ValueError("Pass two matching, nonempty matrices of paper vectors.")
        return alignment_loss(p, t, self.lambda_kl, self.eps)


def fit_labels(model, logits, y, train, val):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    best_loss = float("inf")
    for _ in range(30):
        model.train()
        optimizer.zero_grad()
        F.cross_entropy(logits()[train], y[train]).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = F.cross_entropy(logits()[val], y[val]).item()
        if not math.isfinite(val_loss):
            raise ValueError("Validation loss is nonfinite; check inputs and training scale.")
        if val_loss < best_loss:
            best_loss = val_loss
            best = deepcopy(model.state_dict())
    model.load_state_dict(best)
    model.eval().requires_grad_(False)


def split_mask(values, n):
    values = torch.as_tensor(values, device="cpu")
    if values.dtype == torch.bool and values.shape == (n,):
        return values
    if values.dtype not in (torch.int32, torch.int64) or values.ndim != 1:
        raise ValueError("Use a boolean mask of length N or a 1-D list of unique node indices.")
    if values.numel() and (values.min() < 0 or values.max() >= n or values.unique().numel() != values.numel()):
        raise ValueError("Split indices must be unique and between zero and N-1.")
    return index_to_mask(values.long(), size=n)


def compare(data, teacher, num_classes, backbone="gcn", kl_weight=0.001, seed=7):
    """Compare both heads on a CPU graph. Each teacher row belongs to the same graph row."""
    torch.manual_seed(seed)
    data = data.cpu()
    data.validate(raise_on_error=True)
    x, edges, y = data.x.detach().float(), data.edge_index, data.y
    n = data.num_nodes
    if x.ndim != 2 or not x.size(1) or len(x) != n or not x.isfinite().all() or edges.dtype != torch.long:
        raise ValueError("Provide a finite N-by-D feature matrix and int64 edge indices.")
    if y.dtype not in (torch.int32, torch.int64) or y.shape not in ((n,), (n, 1)):
        raise ValueError("Give each node one integer class ID, with shape (N,) or (N,1).")
    y = y.reshape(-1).long()
    train, val, test = (split_mask(m, n) for m in (data.train_mask, data.val_mask, data.test_mask))
    if train.sum() < 2 or not val.any() or not test.any() or ((train & val) | (train & test) | (val & test)).any():
        raise ValueError("Use disjoint splits, at least two training nodes, and nonempty validation and test sets.")
    known = y[train | val | test]
    if type(num_classes) is not int or num_classes < 2 or known.min() < 0 or known.max() >= num_classes:
        raise ValueError("Labels in the three splits must be between zero and num_classes-1.")
    teacher = teacher.detach().cpu().float()
    if teacher.ndim != 2 or teacher.size(0) != n or not teacher.size(1) or not teacher[train].isfinite().all():
        raise ValueError("Provide N teacher rows and finite values on training nodes.")
    if not math.isfinite(kl_weight) or kl_weight < 0:
        raise ValueError("Use a finite, nonnegative KL weight.")
    net = GraphNet({"gcn": GCNConv, "sage": SAGEConv}[backbone], x.size(1), num_classes)
    fit_labels(net, lambda: net(x, edges), y, train, val)
    with torch.no_grad():
        z = net.encode(x, edges)
    purifier = ProxyPurifier(z.size(1), teacher.size(1), hidden_dim=16)
    objective = KnowledgeCompressionLoss(lambda_kl=kl_weight)
    optimizer = torch.optim.Adam(purifier.parameters(), lr=0.01)

    def train_loss():
        return objective(purifier(z[train]), teacher[train])

    purifier.eval()
    with torch.no_grad():
        initial = train_loss().item()
    purifier.train()
    for _ in range(30):
        optimizer.zero_grad()
        train_loss().backward()
        optimizer.step()
    purifier.eval().requires_grad_(False)
    with torch.no_grad():
        print(f"Training alignment loss: {initial:.3f} -> {train_loss().item():.3f}")

    for name, transform in (("Graph", nn.Identity()), ("Purifier", purifier)):
        torch.manual_seed(seed + 4)
        features = transform(z)
        head = nn.Linear(features.size(1), num_classes)
        fit_labels(head, lambda: head(features), y, train, val)
        with torch.inference_mode():
            logits = head(transform(net.encode(x, edges)))
            correct = (logits[test].argmax(dim=1) == y[test]).sum().item()
        print(f"{name}: {correct}/{test.sum().item()} test papers correct")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=["gcn", "sage"], default="gcn")
    parser.add_argument("--no-kl", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data, teacher = toy_graph()
    compare(data, teacher, 3, args.backbone, 0.0 if args.no_kl else 0.001, args.seed)
