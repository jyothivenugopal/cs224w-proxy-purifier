"""The alignment study's arXiv/GPU additions leave the Cora/WikiCS path unchanged."""

import json
import types
from pathlib import Path

import pytest
import torch

from experiments.cora_wikics import run_alignment_study as study
from experiments.arxiv.teacher_screen import sha256_tensor

CONFIGS = Path("experiments/configs")


def test_original_config_stays_cpu_and_keeps_its_frozen_hash():
    config = json.loads((CONFIGS / "alignment-2026-11-30.json").read_text())
    assert study.device_of(config) == "cpu" and "teacher" not in config
    frozen = json.loads(Path("experiments/results/alignment-2026-11-30/schedule_selection.json").read_text())
    assert frozen["config_sha256"] == study.digest(config)


def test_arxiv_config_validates_and_targets_gpu():
    config = study.validate_config(json.loads((CONFIGS / "alignment-arxiv.json").read_text()))
    assert study.device_of(config) == "cuda" and config["teacher"] in ("minilm", "mpnet", "bge-base")
    assert config["shuffle"]["shuffle_dataset_offsets"]["arxiv"] > 0
    jobs = study.study_jobs(config)
    assert len(jobs) == 5 * len(config["architectures"]) and {j["dataset"] for j in jobs} == {"arxiv"}
    assert all(j["seed"] != config["schedule"]["pilot_seed"] for j in jobs)


def test_teacher_screen_vectors_are_checked(tmp_path):
    vectors = torch.nn.functional.normalize(torch.randn(4, 6), dim=-1)
    folder = tmp_path / "arxiv" / "minilm"
    folder.mkdir(parents=True)
    torch.save({"embeddings": vectors, "row_ids": [1, 2, 3, 4]}, folder / "teacher.pt")
    (folder / "manifest.json").write_text(json.dumps({"embeddings_sha256": sha256_tensor(vectors)}))
    dataset = types.SimpleNamespace(name="arxiv", row_ids=[1, 2, 3, 4])
    loaded, _ = study.load_teacher_screen_vectors(dataset, tmp_path, "minilm")
    assert torch.equal(loaded, vectors)
    with pytest.raises(ValueError, match="row order"):
        study.load_teacher_screen_vectors(types.SimpleNamespace(name="arxiv", row_ids=[4, 3, 2, 1]),
                                          tmp_path, "minilm")
    (folder / "manifest.json").write_text(json.dumps({"embeddings_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="changed after encoding"):
        study.load_teacher_screen_vectors(dataset, tmp_path, "minilm")
