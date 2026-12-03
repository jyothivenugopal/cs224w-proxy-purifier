"""End-to-end checks of the alignment-schedule study on a tiny synthetic graph."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from experiments.cora_wikics import run_alignment_study as study

CONFIG = json.loads(Path("experiments/configs/alignment-2026-11-30.json").read_text())


def tiny_config():
    config = copy.deepcopy(CONFIG)
    config["datasets"] = {"cora": {"splits": [0], "seeds": [101, 102]}}
    config["schedule"].update(pilot_splits={"cora": [0]}, learning_rates=[1e-3, 1e-2],
                              epoch_checkpoints=[5, 20])
    config["backbone"].update(max_epochs=15, patience=5, hidden_dim=8, embedding_dim=8)
    config["alignment"]["hidden_dim"] = 16
    config["head"].update(epochs=30, patience=10)
    return study.validate_config(config)


def tiny_graph(n=60, classes=3, seed=0):
    generator = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % classes
    x = torch.randn(n, 10, generator=generator) + torch.nn.functional.one_hot(y, 10).float() * 2
    edges = torch.randint(0, n, (2, 4 * n), generator=generator)
    masks = {name: torch.zeros(n, dtype=torch.bool) for name in ("train", "val", "test")}
    masks["train"][:24], masks["val"][24:42], masks["test"][42:] = True, True, True
    data = Data(x=x, y=y, edge_index=edges, train_mask=masks["train"], val_mask=masks["val"],
                test_mask=masks["test"], stopping_mask=masks["val"].clone())
    data.num_classes = classes
    teacher = torch.nn.functional.normalize(torch.randn(n, 12, generator=generator) + y[:, None], dim=-1)
    return data, teacher


def test_config_rejects_pilot_seed_reuse_and_bad_checkpoints():
    config = tiny_config()
    bad = copy.deepcopy(config)
    bad["datasets"]["cora"]["seeds"].append(config["schedule"]["pilot_seed"])
    with pytest.raises(ValueError, match="Pilot seed"):
        study.validate_config(bad)
    bad = copy.deepcopy(config)
    bad["schedule"]["epoch_checkpoints"] = [20, 5]
    with pytest.raises(ValueError, match="increasing"):
        study.validate_config(bad)


def test_schedule_uses_validation_rows_only_and_selects_minimum():
    config = tiny_config()
    data, teacher = tiny_graph()
    # Corrupt test-row teacher vectors: the schedule must not change.
    corrupted = teacher.clone()
    corrupted[data.test_mask] = 100.0
    job = study.pilot_jobs(config)[0]
    clean = study.schedule_job(data, teacher, job, config)
    dirty = study.schedule_job(data, corrupted, job, config)
    assert clean["curves"] == dirty["curves"]
    selection = study.select_schedule([clean], config)
    for variant in study.ALIGNED:
        chosen = selection[f"cora/gcn/{variant}"]
        options = [clean["curves"][f"{variant}@{r}"]["checkpoints"][str(e)]["val"]["objective"]
                   for r in config["schedule"]["learning_rates"] for e in config["schedule"]["epoch_checkpoints"]]
        assert chosen["mean_val_objective"] == pytest.approx(min(options))


def test_train_select_evaluate_round_trip(tmp_path):
    config = tiny_config()
    config["architectures"] = ["gcn"]
    data, teacher = tiny_graph()
    pilot = [study.schedule_job(data, teacher, job, config) for job in study.pilot_jobs(config)]
    schedule = study.select_schedule(pilot, config)
    (tmp_path / "jobs").mkdir()
    records = []
    for job in study.study_jobs(config):
        records.append(study.train_job(data, teacher, job, config, schedule,
                                       tmp_path / "jobs" / study.job_key(job)))
    record = records[0]
    assert list(record["arms"]) == list(study.ARMS)
    # Shuffled arms keep their true counterpart's schedule and share its initialization.
    assert record["arms"]["shuffled_full"]["schedule"] == record["arms"]["full"]["schedule"]
    assert record["arms"]["shuffled_purifier"]["lambda_kl"] == 0.0
    assert record["arms"]["shuffled_full"]["lambda_kl"] == config["alignment"]["lambda_kl"]
    assert record["shuffle"]["fixed_points"] <= int(data.train_mask.sum())
    # Training stores predictions only for test rows and no test score.
    saved = np.load(tmp_path / "jobs" / study.job_key(record["job"]) / "test_predictions.npz")
    assert saved["full_0"].shape == (int(data.test_mask.sum()),)
    assert "accuracy" not in json.dumps(record)

    selections = study.select_heads(study.collect(tmp_path))
    assert set(selections) == {f"cora/gcn/{arm}" for arm in study.ARMS}

    def labels_for(job):
        return data.y[data.test_mask].numpy(), 3, tmp_path / "jobs" / study.job_key(job)

    summary = study.evaluate(study.collect(tmp_path), selections, labels_for)
    block = summary["cora/gcn"]
    assert block["arms"]["full"]["accuracy"]["seeds"] == 2
    full = block["arms"]["full"]["accuracy"]["per_seed"]
    probe = block["arms"]["probe"]["accuracy"]["per_seed"]
    paired = block["paired_accuracy_points"]["full - probe"]["per_seed"]
    assert paired == pytest.approx([f - p for f, p in zip(full, probe)])
    assert "constant_baseline" in block["alignment_fit"]
    text = study.render(summary, schedule)
    assert "Does Stage 1 fit now?" in text and "Shuffled teacher, no KL" in text


def test_seed_summary_averages_splits_first():
    jobs = [({"seed": 1}, 1.0), ({"seed": 1}, 3.0), ({"seed": 2}, 4.0)]
    result = study.seed_summary(jobs)
    assert result["per_seed"] == [2.0, 4.0] and result["mean"] == 3.0
