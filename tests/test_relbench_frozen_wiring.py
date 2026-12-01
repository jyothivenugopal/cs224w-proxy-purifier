"""End-to-end wiring test of ``run_frozen_experiment`` with RelBench stubbed out.

The embedding export and teacher are replaced by small synthetic tensors, so
this checks variant construction, matched initialization, the KCL settings,
the extra relation control, head selection and the bootstrap report.
"""

import json
import sys
import types
from argparse import Namespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import experiments.relbench.train_relbench_distillation as distill

N, GRAPH_DIM, TEXT_DIM, RELATIONS = 120, 8, 12, 3


def synthetic(seed=0):
    generator = torch.Generator().manual_seed(seed)
    splits = {}
    for split in ("train", "val", "test"):
        z = torch.randn(N, GRAPH_DIM, generator=generator)
        labels = (z[:, 0] + 0.5 * torch.randn(N, generator=generator) > 0).float()
        splits[split] = {"embeddings": z, "relations": torch.rand(N, RELATIONS, generator=generator),
                         "labels": labels}
    races = {"embeddings": torch.randn(40, GRAPH_DIM, generator=generator),
             "relations": torch.rand(40, RELATIONS, generator=generator),
             "race_id": torch.arange(40)}
    return splits, races


class StubTask:
    target_col = "did_not_finish"

    def __init__(self, splits):
        self.splits = splits

    def get_table(self, split, mask_input_cols=True):
        labels = self.splits[split]["labels"].numpy()
        return types.SimpleNamespace(split=split, df=pd.DataFrame({self.target_col: labels}))

    def evaluate(self, predictions, table):
        return {"roc_auc": roc_auc_score(table.df[self.target_col], predictions)}


def install_stubs(monkeypatch, splits, races):
    def write_prediction_table(task, predictions, path):
        pd.DataFrame({"prediction": predictions}).to_csv(path, index=False)

    def evaluate_task(name, path):
        predictions = pd.read_csv(path)["prediction"].to_numpy()
        return {"roc_auc": roc_auc_score(splits["test"]["labels"].numpy(), predictions)}

    submit = types.ModuleType("relbench.submit")
    submit.write_prediction_table, submit.evaluate_task = write_prediction_table, evaluate_task
    monkeypatch.setitem(sys.modules, "relbench", types.ModuleType("relbench"))
    monkeypatch.setitem(sys.modules, "relbench.submit", submit)

    def export(encode, make_loader, task, device, *, include_races, edge_types=()):
        kept = {s: {k: v for k, v in d.items() if edge_types or k != "relations"}
                for s, d in splits.items()}
        return kept, (races if include_races else None)

    def teacher(db, task, train, race_data, device):
        generator = torch.Generator().manual_seed(9)
        groups = [torch.randn(len(train["embeddings"]), TEXT_DIM, generator=generator)]
        if race_data is not None:
            groups.append(torch.randn(len(race_data["embeddings"]), TEXT_DIM, generator=generator))
        return groups, {"model": "stub"}

    monkeypatch.setattr(distill, "export_embeddings", export)
    monkeypatch.setattr(distill, "teacher_targets", teacher)


def run(tmp_path, monkeypatch, **flags):
    splits, races = synthetic()
    install_stubs(monkeypatch, splits, races)
    checkpoint = tmp_path / "checkpoint.pt"
    backbone = torch.nn.Linear(2, 2)
    torch.save({"config": {"task": "t", "dataset": "d"}, "model_state_dict": backbone.state_dict(), "epoch": 1},
               checkpoint)
    args = Namespace(frozen_checkpoint=checkpoint, device="cpu", seed=0, batch_size=32, epochs=15,
                     alignment_epochs=20, alignment_lr=1e-3, lambda_kl=1e-3,
                     bootstrap_resamples=200, control_only=False, output=tmp_path / "out",
                     compare_types=False, compare_relations=False, kcl_ablations=False)
    for key, value in flags.items():
        setattr(args, key, value)
    edge_types = [("results", "rev_f2p", "drivers")] * RELATIONS
    distill.run_frozen_experiment(args, backbone, None, None, StubTask(splits), None,
                                  edge_types, {"task": "t", "dataset": "d"})
    return json.loads((args.output / "metrics.json").read_text()), args.output


def test_all_variants_are_built_and_scored(tmp_path, monkeypatch):
    report, output = run(tmp_path, monkeypatch, compare_types=True, compare_relations=True,
                         kcl_ablations=True)
    expected = ["frozen_control", "frozen_control_relations", "proxy_only",
                "shared_purifier_no_kl", "shared_purifier", "type_aware_purifier",
                "relation_aware_purifier"]
    assert list(report["variants"]) == expected
    for scores in report["variants"].values():
        assert 0 <= scores["test_roc_auc"] <= 1 and "lr" in scores
    assert report["lambda_kl"]["proxy_only"] == report["lambda_kl"]["shared_purifier_no_kl"] == 0.0
    assert report["lambda_kl"]["shared_purifier"] == 1e-3
    assert set(report["alignment_summary"]) == set(expected[2:])
    assert "drivers with more races count more" in report["alignment_row_weighting"]
    gaps = report["test_bootstrap"]["frozen_control"]["variants"]
    assert set(gaps) == set(expected)
    assert set(report["test_bootstrap"]["shared_purifier"]["variants"]) == set(expected)
    for name in expected:
        assert (output / f"{name}_test.csv").exists()
    modules = torch.load(output / "heads_and_purifier.pt", weights_only=True)
    # The relation control's head sees the embedding plus the relation counts.
    assert modules["frozen_control_relations"]["linear.weight"].shape == (1, GRAPH_DIM + RELATIONS)
    # Proxy-only starts from (and keeps the shape of) the shared purifier's proxy.
    assert modules["proxy_only_module"]["weight"].shape == (TEXT_DIM, GRAPH_DIM)


def test_default_run_keeps_pr8_report_shape(tmp_path, monkeypatch):
    report, _ = run(tmp_path, monkeypatch)
    assert list(report["variants"]) == ["frozen_control", "shared_purifier"]
    assert isinstance(report["alignment_loss"], list)  # Unchanged from PR #8.
    assert len(report["alignment_loss"]) == 20


def test_bootstrap_can_be_disabled(tmp_path, monkeypatch):
    report, _ = run(tmp_path, monkeypatch, bootstrap_resamples=0)
    assert "skipped" in report["test_bootstrap"]
