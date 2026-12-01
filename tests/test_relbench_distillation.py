"""Tests for the RelBench Stage 2 head search and Stage 1 convergence check.

These use a small stand-in for a RelBench task, so RelBench itself is not needed.
"""

import pytest
import torch
from sklearn.metrics import roc_auc_score

from experiments.relbench.train_relbench_distillation import (
    StandardizedHead, TypeAwarePurifier, alignment_summary, fit_head, load_test_labels,
)


class FakeTask:
    def __init__(self, val_labels):
        self.val_labels = val_labels

    def get_table(self, split, **kwargs):
        if kwargs:
            raise TypeError("labels are hidden")
        return split

    def evaluate(self, predictions, table):
        assert table == "val"
        return {"roc_auc": roc_auc_score(self.val_labels, predictions)}


def make_data(scale=1.0, n=300, seed=0):
    generator = torch.Generator().manual_seed(seed)
    def split():
        x = torch.randn(n, 8, generator=generator)
        y = (x[:, 0] + 0.5 * torch.randn(n, generator=generator) > 0).float()
        return x * scale + 50 * scale, y
    (train, y_train), (val, y_val), (test, _) = split(), split(), split()
    return {"train": train, "val": val, "test": test}, {"train": {"labels": y_train}}, y_val


def test_head_search_is_scale_invariant_and_uses_validation_only():
    features, splits, y_val = make_data()
    task = FakeTask(y_val.numpy())
    _, small = fit_head(features, splits, task, epochs=40, seed=1)
    scaled, _, _ = make_data(scale=1000.0)
    _, large = fit_head(scaled, splits, task, epochs=40, seed=1)
    # Standardization makes the selected validation score independent of feature scale.
    assert small["val_roc_auc"] == pytest.approx(large["val_roc_auc"], abs=1e-6)
    assert small["val_roc_auc"] > 0.8
    assert small["lr"] in small["search"]["learning_rates"]
    assert small["weight_decay"] in small["search"]["weight_decays"]
    assert 1 <= small["best_epoch"] <= 40


def test_selected_head_reproduces_its_validation_score():
    features, splits, y_val = make_data()
    task = FakeTask(y_val.numpy())
    head, scores = fit_head(features, splits, task, epochs=30, seed=2)
    assert isinstance(head, StandardizedHead) and not head.training
    with torch.no_grad():
        val = head(features["val"]).squeeze(-1).sigmoid().numpy()
    assert roc_auc_score(y_val.numpy(), val) == pytest.approx(scores["val_roc_auc"])
    reloaded = StandardizedHead(torch.zeros(8), torch.ones(8))
    reloaded.load_state_dict(head.state_dict())
    assert torch.equal(reloaded(features["test"]), head(features["test"]))


def test_alignment_summary_flags_unfinished_training():
    assert alignment_summary([10.0] + [5.0] * 99)["converged"]
    still_falling = alignment_summary([100.0 - i for i in range(30)])
    assert not still_falling["converged"]
    assert still_falling["epochs"] == 30 and still_falling["final"] == 71.0
    assert alignment_summary([3.0])["converged"]


def test_missing_test_labels_return_none():
    assert load_test_labels(FakeTask([0, 1])) is None


def test_type_aware_purifier_starts_as_shared_purifier():
    torch.manual_seed(0)
    purifier = TypeAwarePurifier(4, 6, relation_dim=3).eval()
    z, relations = torch.randn(5, 4), torch.randn(5, 3)
    ids = torch.ones(5, dtype=torch.long)
    # Zero-initialized type and relation terms leave the shared purifier unchanged.
    assert torch.equal(purifier(z, ids, relations), purifier.purifier(z))
