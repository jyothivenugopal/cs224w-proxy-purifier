"""Teacher screen: pooling, encoding order, and the teacher-only head protocol."""

import types

import numpy as np
import pytest
import torch

from experiments.arxiv import teacher_screen as screen


class StubTokenizer:
    """Encodes each text as its characters' codes; pads with zeros."""

    def __call__(self, texts, padding, truncation, max_length, return_tensors):
        rows = [[ord(c) % 50 + 1 for c in t][:max_length] for t in texts]
        width = max(len(r) for r in rows)
        ids = torch.tensor([r + [0] * (width - len(r)) for r in rows])
        return StubBatch(input_ids=ids, attention_mask=(ids > 0).long())


class StubBatch(dict):
    def __getattr__(self, key):
        return self[key]

    def to(self, device):
        return self


class StubModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(64, 6)
        self.config = types.SimpleNamespace(hidden_size=6)

    def forward(self, input_ids, attention_mask):
        return types.SimpleNamespace(last_hidden_state=self.embed(input_ids))


def test_pooling_modes():
    hidden = torch.tensor([[[1.0, 0.0], [3.0, 2.0], [9.0, 9.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert torch.equal(screen.pool(hidden, mask, "cls"), torch.tensor([[1.0, 0.0]]))
    assert torch.allclose(screen.pool(hidden, mask, "mean"), torch.tensor([[2.0, 1.0]]))


def test_encoding_restores_order_and_ignores_batching():
    torch.manual_seed(0)
    model = StubModel().eval()
    texts = ["a much longer text here", "b", "mid length", "zz", "another fairly long one"]
    batched = screen.encode_texts(texts, StubTokenizer(), model, "mean", batch_size=2)
    single = torch.cat([screen.encode_texts([t], StubTokenizer(), model, "mean", batch_size=1) for t in texts])
    torch.testing.assert_close(batched, single)
    torch.testing.assert_close(batched.norm(dim=-1), torch.ones(len(texts)))


def synthetic_dataset(n=90, classes=3, seed=0):
    from torch_geometric.data import Data
    generator = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % classes
    masks = {name: torch.zeros(n, dtype=torch.bool) for name in ("train", "val", "test")}
    masks["train"][:30], masks["val"][30:60], masks["test"][60:] = True, True, True
    data = Data(x=torch.zeros(n, 1), y=y, train_mask=masks["train"], val_mask=masks["val"],
                test_mask=masks["test"], stopping_mask=masks["val"].clone())
    data.num_classes = classes
    informative = torch.nn.functional.one_hot(y, 8).float() * 3 + torch.randn(n, 8, generator=generator)
    dataset = types.SimpleNamespace(num_classes=classes, split=lambda i: data.clone(), split_count=1)
    return dataset, informative, torch.randn(n, 8, generator=generator)


def test_score_separates_informative_from_noise_and_selects_on_validation(monkeypatch):
    monkeypatch.setattr(screen, "HEAD", {"lrs": [0.002, 0.01], "epochs": 60, "patience": 20,
                                         "weight_decay": 0.0005})
    dataset, informative, noise = synthetic_dataset()
    good = screen.score_dataset(dataset, informative, splits=[0], seeds=[101, 102])
    bad = screen.score_dataset(dataset, noise, splits=[0], seeds=[101, 102])
    assert good["accuracy"]["mean"] > 80 and bad["accuracy"]["mean"] < 60
    chosen = screen.HEAD["lrs"].index(good["selected_rate"])
    assert good["mean_validation_losses"][chosen] == min(good["mean_validation_losses"])
    assert good["accuracy"]["seeds"] == 2 and good["jobs"] == 2


def test_seed_summary_averages_splits_first():
    result = screen.seed_summary([(1, 10.0), (1, 30.0), (2, 40.0)])
    assert result["mean"] == 30.0 and result["seeds"] == 2


def test_teachers_are_pinned():
    for spec in screen.TEACHERS.values():
        assert len(spec["revision"]) == 40 and spec["pooling"] in ("mean", "cls")


def test_render_handles_missing_speed():
    row = {"accuracy": {"mean": 70.0, "sd": 0.1}, "macro_f1": {"mean": 0.6, "sd": 0.01},
           "selected_rate": 0.002, "heads_at_limit": 0, "jobs": 5}
    text = screen.render({"cora": {"minilm": row}}, {"cora/gcn": 79.6})
    assert "| minilm | 384 | 70.00 ± 0.10 |" in text and "| — |" in text and "GCN 79.60" in text


def test_features_phase_scores_node_features_and_skips_done(monkeypatch, tmp_path):
    import json
    monkeypatch.setattr(screen, "HEAD", {"lrs": [0.01], "epochs": 30, "patience": 10, "weight_decay": 0.0005})
    monkeypatch.setattr(screen, "SEEDS", [101])
    dataset, informative, _ = synthetic_dataset()
    dataset.data = types.SimpleNamespace(x=informative)
    calls = []
    from experiments.arxiv import study_data
    monkeypatch.setattr(study_data, "load_study_dataset", lambda name, *a, **k: calls.append(name) or dataset)
    args = types.SimpleNamespace(output=tmp_path, datasets=["cora"], data_dir=tmp_path, text_root=tmp_path,
                                 device="cpu")
    screen.features_phase(args)
    screen.features_phase(args)  # second call skips the finished dataset
    saved = json.loads((tmp_path / "node_features.json").read_text())
    assert calls == ["cora"] and saved["cora"]["feature_dim"] == 8 and saved["cora"]["accuracy"]["mean"] > 60
