from typing import Optional, Tuple, Union
import torch
from torch import Tensor

class KnowledgeCompressionLoss(torch.nn.Module):
    r"""Knowledge Compression objective of Hierarchical Proxy-Purifer model from
    `"Compressing LLM Knowledge into Graph Representations for Text-attributed Graphs Learning"`
    `<https://aclanthology.org/2026.acl-long.1398>`
    
    .. math::
    \mathcal{L}_{\textrm{align}} = \underbrace{\frac{1}{|A|} \sum_{i \in A} \| \mathbf{p}_i - \mathbf{t}_i \|_2^2}_{\mathcal{L}_{\textrm{inst}}} + \lambda_{\textrm{KL}} \cdot D_{\textrm{KL}}\!\left(\mathcal{N}(\boldsymbol{\mu}_g, \boldsymbol{\sigma}_g^2)\,\|\, \mathcal{N}(\boldsymbol{\mu}_t, \boldsymbol{\sigma}_t^2) \right)
    
    where :math:`\mathbf{p}_i` are purified graph representations, :math:`\mathbf{t}_i` are the frozen LLM text embeddings, and the diagonal Gaussian moments are estimated empirically over the alignment pool.

    Arguments:
        lambda_kl (float, optional): weight of the distribution-level KL regularizer. If set to ''0.0'', will recover the pure instance-level MSE objective (refer to Proxy + Purifier ablation in table 4 of the paper). Default is 1e-3.
        eps (float, optional): small constant added to both empirical variances to avoid division by zero. Default is 1e-6.

    """

    def __init__(self, lambda_kl: float = 1e-3, eps: float = 1e-6):
        super().__init__()
        if lambda_kl < 0:
            raise ValueError(f"lambda_kl must be non-negative, received {lambda_kl}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, received {eps}")
        self.lambda_kl = lambda_kl
        self.eps = eps

    def instance_loss(self, p: Tensor, t: Tensor) -> Tensor:
        r"""Instance-level alignment constraint derived from paper's equation 4 - squared Euclidean distance per node averaged over nodes.
        
        This differs from :func:`torch.nn.functional.mse_loss` in that this function is over the alignment set only whereas the built-in for MSE loss is averaging over all elements."""
        return (p - t).pow(2).sum(dim=-1).mean()

    def kl_loss(self, p: Tensor, t: Tensor) -> Tensor:
        r"""Distribution-level structure regularization derived from paper's equations 10-11.

        Closed-form KL divergence between diagonal Gaussian distributions fit to the empirical moments of p from the graph side and t from the LLM side.

        Follows direction :math:`D_{\textrm{KL}}(\mathcal{N}_g \,\|\, \mathcal{N}_t)`.
        """
        # note that population (biased) variance is used here to adhere to moment-matching interpretation
        # otherwise, if there is a single sample the variance degenerates to 0, only to be corrected by epsilon.
        mu_g = p.mean(dim=0)
        sigma_g = p.var(dim=0, correction=0) + self.eps
        mu_t = t.mean(dim=0)
        sigma_t = t.var(dim=0, correction=0) + self.eps

        kl_div = 0.5 * (sigma_t.log() - sigma_g.log() 
                        + (sigma_g + (mu_g - mu_t).pow(2)) / sigma_t - 1.0).sum()
        return kl_div

    def forward(self, p: Tensor, t: Tensor, index: Optional[Tensor] = None, return_parts: bool = False,) -> Union[Tensor, Tuple[Tensor, Tensor, Tensor]]:
        r"""Computes the stage 1 alignment objective.
        
        Arguments:
            p (Tensor): Purified graph representations :math:`\mathbf{p}_i \in \mathbb{R}^{d_t}` produced by Proxy-Purifier module. Shape is :obj:`[num_nodes, d_t]`.
            t (Tensor): LLM text embeddings :math:`\mathbf{t}_i \in \mathbb{R}^{d_t}` produced by the LLM. Shape is :obj:`[num_nodes, d_t]`.
                        These act as fixed supervision targets, so they may be detached if they carry gradients you want to avoid backpropagating through.
            index (Tensor, optional): Indices of alignment set :math:`A` (equally used as moment-estimation pool :math:`S`). Defaults to None.
            return_parts (bool, optional): Whether to return two unweighted components :math:`(\mathcal{L}_{\textrm{instance}}, \mathcal{L}_{\textrm{KL}})`. Defaults to False

        Returns:
            Union[Tensor, Tuple[Tensor, Tensor, Tensor]]: Total loss, or a tuple of (total loss, instance loss, KL loss) if return_parts is True.
        """
        # input handling
        if p.dim() != 2 or t.dim() != 2:
            raise ValueError(f"Both p and t must be 2-dimensional tensors of shape [num_nodes, d_t]. Received {list(p.size())} and {list(t.size())}")
        if p.size() != t.size():
            raise ValueError(f"p and t must have the same shape. Received purified embeddings {list(p.size())} and text embeddings {list(t.size())}")
        if index is not None:
            p = p[index]
            t = t[index]
        if p.size(0) == 0:
            raise ValueError("The alignment set cannot be empty.")

        instance_loss = self.instance_loss(p, t)
        # Skip moment computation when regularizer disabled, so ablation path creates zero overhead
        if self.lambda_kl > 0:
            kl_loss = self.kl_loss(p, t)
        else:
            kl_loss = torch.zeros((), dtype=p.dtype, device=p.device)
        total_loss = instance_loss + self.lambda_kl * kl_loss

        if return_parts:
            return total_loss, instance_loss, kl_loss
        return total_loss

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(lambda_kl={self.lambda_kl}, eps={self.eps})"