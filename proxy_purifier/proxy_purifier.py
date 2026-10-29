"""Hierarchical Proxy-Purifier from Chen et al. (ACL 2026).

Reference: https://aclanthology.org/2026.acl-long.1398/
Equations (2)-(3) and Appendix C describe the projection and refinement.
"""

import math

import torch
from torch import Tensor, nn


class ProxyPurifier(nn.Module):
    """Project graph embeddings into text space and refine them residually.

    Computes ``proxy = Linear(z)`` followed by
    ``proxy + residual_scale * purifier(cat([z, proxy], dim=-1))``.
    The purifier is Linear -> ReLU -> Dropout -> Linear, with no extra
    normalization. Text embeddings are training targets, not forward inputs.

    Args:
        graph_dim: Dimension of each input GNN embedding.
        text_dim: Dimension of each output (and target LLM embedding).
        hidden_dim: Purifier hidden width; Appendix C uses 512.
        dropout: Hidden dropout probability; Appendix C uses 0.1.
        residual_scale_init: Initial value of each learnable residual scale
            component. Defaults to 1.0 (an implementation choice).

    Inputs:
        z: Floating tensor of shape ``(..., graph_dim)``.

    Returns:
        Refined embeddings of shape ``(..., text_dim)``. Gradients flow
        through both branches into the input GNN embeddings.

    Example:
        >>> module = ProxyPurifier(graph_dim=128, text_dim=768)
        >>> module(torch.randn(8, 128)).shape
        torch.Size([8, 768])
    """

    def __init__(
        self,
        graph_dim: int,
        text_dim: int,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        residual_scale_init: float = 1.0,
    ) -> None:
        super().__init__()
        for name, value in (
            ("graph_dim", graph_dim),
            ("text_dim", text_dim),
            ("hidden_dim", hidden_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be between 0 and 1")
        if not math.isfinite(residual_scale_init):
            raise ValueError("residual_scale_init must be finite")

        self.graph_dim = graph_dim
        self.text_dim = text_dim
        self.proxy = nn.Linear(graph_dim, text_dim)
        self.purifier = nn.Sequential(
            nn.Linear(graph_dim + text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, text_dim),
        )
        self.residual_scale = nn.Parameter(
            torch.full((text_dim,), float(residual_scale_init))
        )

    def forward(self, z: Tensor) -> Tensor:
        """Return proxy embeddings plus an element-wise scaled refinement."""
        if z.ndim < 1 or z.shape[-1] != self.graph_dim:
            raise ValueError(
                f"Expected input shape (..., {self.graph_dim}), got {tuple(z.shape)}"
            )
        proxy = self.proxy(z)
        residual = self.purifier(torch.cat((z, proxy), dim=-1))
        return proxy + self.residual_scale * residual
