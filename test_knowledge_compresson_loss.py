"""Unit tests for :class:`KnowledgeCompressionLoss`."""
import math
import torch
import pytest
from knowledge_compression_loss import KnowledgeCompressionLoss

def make_inputs(num_nodes=64, dim=16, seed=0, dtype=torch.float64):
    gen = torch.Generator(device='cpu').manual_seed(seed)
    p = torch.randn(num_nodes, dim, generator=gen, dtype=dtype)
    # Shift and scale t for different distribution
    t = torch.randn(num_nodes, dim, generator=gen, dtype=dtype) * 0.5 + 1.0
    return p, t

def test_repr():
    loss = KnowledgeCompressionLoss()
    assert repr(loss) == f"KnowledgeCompressionLoss(lambda_kl={loss.lambda_kl}, eps={loss.eps})"

# This case should have zero loss
def test_perfect_alignment():
    loss = KnowledgeCompressionLoss()
    p, t = make_inputs()
    # Perfect alignment means p == t
    p = t.clone()
    output = loss(p, t)
    assert torch.allclose(output, torch.tensor(0.0, dtype=p.dtype))
    assert output.item() == pytest.approx(0.0, abs=1e-9)

def test_instance_loss_matches_eq4():
    p, t = make_inputs(num_nodes = 32, dim = 8)
    loss = KnowledgeCompressionLoss()
    instance_loss = loss.instance_loss(p, t)
    # Manually compute the instance loss as per equation 4
    # manual_instance_loss = (p - t).pow(2).sum(dim=-1).mean()
    expected = torch.stack([torch.linalg.vector_norm(p[i] - t[i]) ** 2 for i in range(p.shape[0])]).mean()
    assert instance_loss.item() == pytest.approx(expected.item(), rel=1e-12)

    element_wise_mse = torch.nn.functional.mse_loss(p, t)
    assert instance_loss.item() == pytest.approx(8 * element_wise_mse.item(), rel=1e-12)

def test_kl_matches_torch_distributions():
    p, t = make_inputs (num_nodes = 256, dim = 12)
    eps = 1e-6
    loss = KnowledgeCompressionLoss(eps=eps)
    kl_loss = loss.kl_loss(p, t)
    # Manually compute the KL divergence as per equation 5
    distribution_g = torch.distributions.Normal(p.mean(0), (p.var(0, correction=0) + eps).sqrt())
    distribution_t = torch.distributions.Normal(t.mean(0), (t.var(0, correction=0) + eps).sqrt())
    expected = (p * torch.log((p + eps) / (t + eps))).sum(dim=-1).mean()
    assert kl_loss.item() == pytest.approx(expected.item(), rel=1e-12)
    # Compare with torch.distributions KL divergence
    kl_div = torch.distributions.kl_divergence(distribution_g, distribution_t).sum()
    assert kl_loss.item() == pytest.approx(kl_div.item(), rel=1e-10)