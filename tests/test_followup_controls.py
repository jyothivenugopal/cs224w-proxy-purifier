"""Synthetic checks for paired controls, exact replay, and the evaluation gate."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.cora_wikics import train_followup_controls as followup
from experiments.cora_wikics.followup_common import FollowupSource, json_gz, prepare_output, read_json, sha256_file
from experiments.cora_wikics.run_benchmark import job_key, train_job as original_train_job
from tests.test_benchmark import config, small_data, teacher


class SyntheticSource:
    load_backbone = FollowupSource.load_backbone
    initial_representation = FollowupSource.initial_representation
    trained_representation = FollowupSource.trained_representation

    def __init__(self, root, config, data, teacher, architectures=("gcn",), *, head_epochs=3, head_patience=8):
        self.root, self.data, self.teacher = root, data, teacher
        self.config = copy.deepcopy(config)
        self.config["datasets"] = {"wikics": {"splits": [0], "seeds": [101]}}
        self.config["architectures"] = list(architectures)
        self.config["head"].update(epochs=head_epochs, patience=head_patience)
        self.identity = {"synthetic_source": "fixed"}
        self.jobs = [{"dataset": "wikics", "architecture": a, "split": 0, "seed": 101} for a in architectures]
        self.records, selections, digests = {}, {}, {}
        for job in self.jobs:
            path = root / "jobs" / job_key(job)
            record = original_train_job(data, teacher, job, self.config, path, input_identity={"synthetic": True})
            self.records[job_key(job)] = record
            digests[job_key(job)] = sha256_file(path / "training.json")
            for variant in ("proxy", "full", "purifier"):
                best = min(record["variants"][variant]["candidates"],
                           key=lambda c: (c["validation_loss"], c["learning_rate"]))
                selections[f"wikics/{job['architecture']}/{variant}"] = {"selected_index": best["index"]}
        expected_pairs = sum(any(r["variants"][v]["candidates"][i]["stopped_at_limit"]
                                 for v in followup.BUDGET_VARIANTS)
                             for r in self.records.values() for i in range(len(config["head"]["lrs"])))
        self.selection = {"training_record_sha256": digests, "selections": selections}
        indices = list(range(len(config["head"]["lrs"])))
        self.followup_config = {
            "cpu_threads": 1,
            "controls": {"variants": list(followup.CONTROLS), "candidate_indices": indices,
                         "shuffle_seed_offset": 3000, "shuffle_split_multiplier": 10000,
                         "shuffle_dataset_offsets": {"cora": 0, "wikics": 1000000},
                         "alignment_epochs": self.config["alignment"]["epochs"],
                         "head_epochs": self.config["head"]["epochs"], "reuse_original_config": True},
            "budget_sensitivity": {"variants": list(followup.BUDGET_VARIANTS), "candidate_indices": indices,
                                   "head_epochs": 2 * head_epochs, "pair_criterion": "either_original_head_reached_cap",
                                   "expected_pairs": expected_pairs, "require_exact_original_history_prefix": True}}

    def load_job(self, job):
        return (copy.deepcopy(self.records[job_key(job)]), self.data.clone(), self.teacher.clone(),
                self.root / "jobs" / job_key(job))


@pytest.fixture
def source(tmp_path, config, small_data, teacher):
    return SyntheticSource(tmp_path / "original", config, small_data, teacher)


def make_manifest(path, source):
    return prepare_output(path, source, source.followup_config, "controls_and_budget",
                          implementation_files=(Path(followup.__file__), Path(followup.evaluate_followup.__file__)))


def test_shuffle_preserves_pool_heldout_rows_and_model_rng(source):
    job = source.jobs[0]
    settings = source.followup_config["controls"]
    torch.manual_seed(951)
    before = torch.get_rng_state().clone()
    shuffled, mapping = followup.shuffled_targets(source.teacher, source.data.train_mask, job, settings)
    assert torch.equal(torch.get_rng_state(), before)
    other, other_mapping = followup.shuffled_targets(source.teacher, source.data.train_mask,
                                                    {**job, "architecture": "sage"}, settings)
    assert mapping == other_mapping and torch.equal(shuffled, other)
    assert torch.equal(shuffled[~source.data.train_mask], source.teacher[~source.data.train_mask])
    assert sorted(mapping["train_node_indices"]) == sorted(mapping["source_node_indices"])
    assert torch.equal(shuffled[source.data.train_mask], source.teacher[mapping["source_node_indices"]])


def test_controls_ignore_test_labels_and_test_teacher_features(source, tmp_path):
    manifest = make_manifest(tmp_path / "run", source)
    first = followup.train_job(source, source.jobs[0], tmp_path / "first", manifest)
    source.data.y[source.data.test_mask] = 999
    source.teacher[source.data.test_mask] = 10000
    second = followup.train_job(source, source.jobs[0], tmp_path / "second", manifest)
    for variant in followup.CONTROLS:
        a, b = first["controls"][variant], second["controls"][variant]
        if variant != "teacher":
            assert a["representation_state_sha256"] == b["representation_state_sha256"]
            base = followup.REPRESENTATIONS[variant]
            assert a["initial_representation_state_sha256"] == source.records[job_key(source.jobs[0])]["variants"][base]["initial_representation_state_sha256"]
        for left, right in zip(a["candidates"], b["candidates"]):
            assert left["head_state_sha256"] == right["head_state_sha256"]
            assert left["validation_loss"] == right["validation_loss"]
    assert not (tmp_path / "first" / "predictions.npz").exists()
    assert "scores" not in first and "test" not in first


def test_exact_budget_replay_rejects_changed_original_history(source):
    original, data, teacher, path = source.load_job(source.jobs[0])
    backbone = source.load_backbone(original, path)
    rep = source.trained_representation(original, "full", path)
    with torch.no_grad():
        features = rep(backbone.encode(data.x, data.edge_index)).detach()
    candidate = original["variants"]["full"]["candidates"][0]
    history = json_gz(path / candidate["history_file"])
    history[0]["train_loss"] += 0.00001
    head = followup.initial_head(original, features, source)
    options = {"epochs": 6, "patience": 8, "learning_rate": candidate["learning_rate"], "weight_decay": 0.0005}
    state = torch.load(path / candidate["head_file"], weights_only=True)
    with pytest.raises(ValueError, match="history replay mismatch at epoch 1"):
        followup.fit_budget_head(head, features, data, options, history, state)
    history = json_gz(path / candidate["history_file"])
    head = followup.initial_head(original, features, source)
    state["bias"][0] += 0.1
    with pytest.raises(ValueError, match="best tensor state replay mismatch"):
        followup.fit_budget_head(head, features, data, options, history, state)


def test_all_candidate_evaluation_requires_sealed_selection(source, tmp_path):
    output = tmp_path / "followup"
    manifest = make_manifest(output, source)
    followup.validate_protocol(source)
    followup.train_matrix(source, output, manifest)
    records = followup.collect_records(source, output, manifest)
    for variant in followup.BUDGET_VARIANTS:
        for candidate in records[0]["budget"][variant]["candidates"]:
            assert candidate["refit"] and candidate["exact_history_prefix"] and candidate["original_best_state_verified"]
    assert not (output / "evaluation").exists()
    selection = followup.select_configuration(source, output, manifest)
    assert len(selection["selections"]) == len(followup.CONTROLS)
    with pytest.raises(ValueError, match="frozen selection hash mismatch"):
        followup.evaluate_matrix(source, output, manifest, selection_sha256="wrong")
    assert not (output / "evaluation").exists()
    result = followup.evaluate_matrix(source, output, manifest, selection_sha256=sha256_file(output / "selection.json"))
    assert result["n_model_results"] == 12
    path = output / "evaluation" / job_key(source.jobs[0])
    payload = followup.verify_output_job(path, manifest, source.jobs[0])
    assert set(payload["records"][0]["scores"]) == {"train", "stopping", "val", "test", "nontrain"}
    with np.load(path / "predictions.npz", allow_pickle=False) as arrays:
        for row in payload["records"]:
            predicted = arrays[row["prediction_key"]]
            mask = arrays["test_mask"]
            assert row["scores"]["test"]["accuracy"] == np.mean(predicted[mask] == arrays["labels"][mask])
            if row["variant"] == "teacher":
                assert row["teacher_required_at_inference"] and row["architecture_independent_duplicate"]
    assert sum(r["selected_by_validation"] for r in payload["records"]) == 6
    with pytest.raises(ValueError, match="already exist"):
        followup.evaluate_matrix(source, output, manifest, selection_sha256=sha256_file(output / "selection.json"), resume=True)


def test_training_mutation_after_selection_is_rejected(source, tmp_path):
    output = tmp_path / "followup"
    manifest = make_manifest(output, source)
    followup.train_matrix(source, output, manifest)
    followup.select_configuration(source, output, manifest)
    path = output / "jobs" / job_key(source.jobs[0]) / "training.json"
    record = read_json(path)
    record["controls"]["teacher"]["candidates"][0]["validation_loss"] += 0.1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="changed after selection"):
        followup.evaluate_matrix(source, output, manifest, selection_sha256=sha256_file(output / "selection.json"))


def test_resume_verifies_saved_control_artifacts(source, tmp_path, monkeypatch):
    output = tmp_path / "followup"
    manifest = make_manifest(output, source)
    followup.train_matrix(source, output, manifest)
    monkeypatch.setattr(followup, "train_job", lambda *a, **k: pytest.fail("Repeated a completed fit"))
    followup.train_matrix(source, output, manifest, resume=True)
    path = output / "jobs" / job_key(source.jobs[0]) / "proxy_kl_head_0.pt"
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        followup.train_matrix(source, output, manifest, resume=True)


def test_teacher_heads_are_architecture_independent(tmp_path, config, small_data, teacher):
    source = SyntheticSource(tmp_path / "original", config, small_data, teacher, ("gcn", "sage"))
    output = tmp_path / "followup"
    manifest = make_manifest(output, source)
    followup.train_matrix(source, output, manifest)
    records = followup.collect_records(source, output, manifest)
    a, b = [r["controls"]["teacher"] for r in records]
    assert a["architecture_independent_duplicate"] and b["architecture_independent_duplicate"]
    assert [c["head_state_sha256"] for c in a["candidates"]] == [c["head_state_sha256"] for c in b["candidates"]]
    assert [c["validation_loss"] for c in a["candidates"]] == [c["validation_loss"] for c in b["candidates"]]


def test_unaffected_budget_pairs_reuse_original_heads(tmp_path, config, small_data, teacher):
    small_data.x.zero_()
    small_data.y[small_data.train_mask] = 0
    small_data.y[small_data.stopping_mask | small_data.val_mask] = 1
    teacher.fill_(1)
    source = SyntheticSource(tmp_path / "original", config, small_data, teacher, head_epochs=20, head_patience=1)
    assert source.followup_config["budget_sensitivity"]["expected_pairs"] == 0
    output = tmp_path / "followup"
    manifest = make_manifest(output, source)
    followup.train_matrix(source, output, manifest)
    record = followup.collect_records(source, output, manifest)[0]
    assert all(not c["refit"] for v in record["budget"].values() for c in v["candidates"])
    assert not list((output / "jobs" / job_key(source.jobs[0])).glob("budget_*"))
    followup.select_configuration(source, output, manifest)
    result = followup.evaluate_matrix(source, output, manifest, selection_sha256=sha256_file(output / "selection.json"))
    assert len([r for r in result["records"] if r["kind"] == "budget" and r["refit"] is False]) == 4
