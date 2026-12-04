"""Check the optional Metal training path against CPU on fixed inputs."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from experiments.cora_wikics.benchmark_models import make_backbone
from experiments.arxiv.study_runtime import setup
from experiments.arxiv import teacher_screen

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal GPU required")


@pytest.mark.parametrize("architecture", ["gcn", "sage"])
def test_metal_backbone_logits_and_gradients_match_cpu(architecture):
    setup({"seed": 101, "cpu_threads": 1}, "mps")
    config = dict(in_dim=8, hidden_dim=16, embedding_dim=8, num_classes=3, dropout=0.0)
    cpu = make_backbone(architecture, config)
    metal = make_backbone(architecture, config).to("mps")
    metal.load_state_dict(cpu.state_dict())
    nodes = torch.randn(256, 8)
    edges = torch.randint(256, (2, 1024))
    labels = torch.randint(3, (256,))
    a = cpu(nodes, edges)
    b = metal(nodes.to("mps"), edges.to("mps"))
    torch.testing.assert_close(a, b.cpu(), rtol=1e-4, atol=1e-5)
    F.cross_entropy(a, labels).backward()
    F.cross_entropy(b, labels.to("mps")).backward()
    for param_cpu, param_metal in zip(cpu.parameters(), metal.parameters()):
        torch.testing.assert_close(param_cpu.grad, param_metal.grad.cpu(), rtol=1e-4, atol=1e-5)


def test_metal_screen_uses_same_validation_head_objective(monkeypatch):
    monkeypatch.setattr(teacher_screen, "HEAD", {**teacher_screen.HEAD, "epochs": 3})
    gen = torch.Generator().manual_seed(42)
    features = torch.randn(64, 8, generator=gen)
    rows = torch.arange(64)
    data = Data(y=rows % 4, train_mask=rows < 32, stopping_mask=(rows >= 32) & (rows < 48),
                val_mask=(rows >= 32) & (rows < 48), test_mask=rows >= 48, num_classes=4)
    cpu = teacher_screen.fit_teacher_head(features, data, 101)
    gpu = teacher_screen.fit_teacher_head(features.to('mps'), data.to('mps'), 101, device='mps')
    for a, b in zip(cpu, gpu):
        assert b['validation_loss'] == pytest.approx(a['validation_loss'], rel=1e-4, abs=1e-5)
        assert math.isfinite(b['validation_loss'])
        assert (a['test_prediction'] == b['test_prediction']).all()
