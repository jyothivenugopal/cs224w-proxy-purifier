"""Architecture-aware, teacher-free checkpoints for the paired benchmark."""
from pathlib import Path

import torch
from torch import nn
from torch_geometric.nn import SAGEConv

from gnn import GCNEncoderClassifier, freeze
from train_distillation import DistilledClassifier, make_representation, state_copy


class GraphSAGEEncoderClassifier(GCNEncoderClassifier):
    """Use the same depth, activations, dropout and head as the GCN control."""

    def __init__(self, in_dim, hidden_dim=64, embedding_dim=64,
                 num_classes=7, dropout=0.5):
        nn.Module.__init__(self)
        self.conv1 = SAGEConv(in_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.dropout = dropout


def make_backbone(architecture, config):
    if architecture not in {"gcn", "sage"}:
        raise ValueError(f"Unknown backbone architecture: {architecture}")
    cls = GCNEncoderClassifier if architecture == "gcn" else GraphSAGEEncoderClassifier
    return cls(**config)


def make_model(payload):
    """Restore only model parameters; no teacher or training directory is needed."""
    if payload.get("schema_version") != 1 or payload.get("kind") != "paired_benchmark":
        raise ValueError("Unsupported paired-benchmark checkpoint")
    backbone = make_backbone(payload["architecture"], payload["backbone_config"])
    if payload["variant"] == "joint":
        model = backbone
    else:
        variant = "gcn" if payload["variant"] == "probe" else payload["variant"]
        representation = make_representation(variant, payload["representation_config"])
        model = DistilledClassifier(backbone, representation, nn.Linear(**payload["head_config"]))
    model.load_state_dict(payload["model_state_dict"])
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("Non-finite checkpoint parameters")
    model.zero_grad(set_to_none=True)
    return freeze(model)


def load_checkpoint(path, device="cpu"):
    payload = torch.load(Path(path), weights_only=True, map_location="cpu")
    return make_model(payload).to(device)


def parameter_counts(model):
    """Separate inference parameters from the retained, unused backbone head."""
    total = sum(parameter.numel() for parameter in model.parameters())
    unused = (sum(parameter.numel() for parameter in model.backbone.classifier.parameters())
              if isinstance(model, DistilledClassifier) else 0)
    return {"parameter_count": total - unused, "checkpoint_parameter_count": total,
            "unused_backbone_classifier_parameters": unused}


def checkpoint_payload(model, *, architecture, variant, backbone_config,
                       representation_config=None, head_config=None):
    return {"schema_version": 1, "kind": "paired_benchmark", "architecture": architecture,
            "variant": variant, "backbone_config": backbone_config,
            "representation_config": representation_config, "head_config": head_config,
            "model_state_dict": state_copy(model)}
