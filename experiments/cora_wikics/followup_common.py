"""Verified, read-only access to the frozen benchmark and follow-up outputs."""
import gzip
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch_geometric.data import Data

from experiments.cora_wikics.benchmark_data import MASK_KEYS, hash_json, hash_tensor, validate_masks
from experiments.cora_wikics.benchmark_models import make_backbone
from gnn import freeze
from experiments.cora_wikics.run_benchmark import (digest_json, expected_jobs, job_key, runtime_manifest,
                           sha256_file, state_hash, verify_job)
from train_cora import setup
from train_distillation import make_representation


def require(condition, message):
    if not condition:
        raise ValueError(message)


canonical_hash = digest_json


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _atomic_bytes(path, payload):
    """Publish once; never replace an existing evidence file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def atomic_json(path, value):
    _atomic_bytes(path, (json.dumps(value, sort_keys=True, indent=2,
                                  allow_nan=False) + "\n").encode("utf-8"))


def atomic_json_gz(path, value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    _atomic_bytes(path, gzip.compress(payload, mtime=0))


def slice_graph(payload, dataset, split):
    """Slice only split-indexed masks; WikiCS keeps a shared 1-D test mask."""
    require(type(split) is int and split >= 0, "Invalid split index")
    values = {key: payload[key].clone() for key in ("x", "edge_index", "y", *MASK_KEYS)}
    for key in MASK_KEYS:
        if values[key].ndim == 2:
            require(split < values[key].shape[1], "Split index out of range")
            values[key] = values[key][:, split].clone()
    if dataset == "cora":
        require(split == 0, "Cora has only split zero")
    data = Data(**values, num_classes=payload["num_classes"])
    validate_masks(data, stopping_is_validation=dataset == "cora")
    return data


class FollowupSource:
    """Load only inputs named by the frozen follow-up configuration."""

    def __init__(self, source_dir, followup_config):
        self.root = Path(source_dir)
        self.followup_config = followup_config
        pinned = followup_config["source"]
        for filename, key in (("manifest.json", "manifest_sha256"),
                              ("config.json", "config_sha256"),
                              ("selection.json", "selection_sha256"),
                              ("results.json", "results_sha256")):
            require(sha256_file(self.root / filename) == pinned[key],
                    f"Frozen source checksum mismatch: {filename}")
        self.manifest = read_json(self.root / "manifest.json")
        self.config = read_json(self.root / "config.json")
        self.selection = read_json(self.root / "selection.json")
        self.results = read_json(self.root / "results.json")
        source = self.manifest["source"]
        require(source["source_sha256"] == pinned["source_sha256"]
                == canonical_hash(source["file_sha256"]), "Frozen training source mismatch")
        code_root = Path(__file__).resolve().parents[2]
        for name, digest in source["file_sha256"].items():
            require(sha256_file(code_root / name) == digest, f"Training source changed: {name}")
        config_hash = canonical_hash(self.config)
        require(self.manifest["config"] == self.config
                and self.manifest["config_sha256"] == config_hash
                and self.selection["config_sha256"] == config_hash
                and self.results["config_sha256"] == config_hash,
                "Frozen config identity mismatch")
        require(self.results["selection_sha256"] == pinned["selection_sha256"],
                "Original results selection mismatch")
        self.jobs = self.manifest["planned_jobs"]
        require(self.jobs == expected_jobs(self.config), "Unexpected original job matrix")
        require(set(self.selection["training_record_sha256"]) == {job_key(j) for j in self.jobs},
                "Selection training-record grid mismatch")
        require(followup_config.get("cpu_threads") == self.config["cpu_threads"],
                "Follow-up must use original thread count")
        setup({"seed": 0, "cpu_threads": followup_config["cpu_threads"]}, "cpu")
        require(runtime_manifest(self.config) == self.manifest["runtime"],
                "Original runtime mismatch")
        self.identity = {key: pinned[key] for key in (
            "manifest_sha256", "config_sha256", "selection_sha256", "results_sha256", "source_sha256")}
        self._datasets = {}
        self._rows = {(job_key(row), row["variant"]): row for row in self.results["records"]}
        require(len(self._rows) == len(self.results["records"]) == len(self.jobs) * 5,
                "Original result grid mismatch")
        require(set(self._rows) == {(job_key(job), variant) for job in self.jobs
                                    for variant in ("joint", "probe", "proxy", "purifier", "full")},
                "Original result identities mismatch")

    def _load_dataset(self, name):
        if name in self._datasets:
            return self._datasets[name]
        directory = self.root / "datasets" / name
        manifest = read_json(directory / "teacher_manifest.json")
        require(manifest["manifest_sha256"] == hash_json({k: v for k, v in manifest.items()
                                                         if k != "manifest_sha256"}),
                "Teacher manifest checksum mismatch")
        require(sha256_file(directory / "teacher.pt") == manifest["artifact_sha256"],
                "Teacher file checksum mismatch")
        require(sha256_file(directory / "graph.pt") == manifest["graph_artifact_sha256"],
                "Graph file checksum mismatch")
        graph = torch.load(directory / "graph.pt", map_location="cpu", weights_only=True)
        teacher = torch.load(directory / "teacher.pt", map_location="cpu", weights_only=True)
        n = graph["x"].shape[0]
        require(graph["schema_version"] == teacher["schema_version"] == 1
                and graph["dataset"] == manifest["dataset"] == name, "Dataset schema mismatch")
        for item in (graph, teacher):
            require(torch.equal(item["node_index"], torch.arange(n)), "Node row order mismatch")
            require(item["row_ids"] == graph["row_ids"]
                    and len(set(item["row_ids"])) == n, "Teacher row identities mismatch")
            for key in ("graph_sha256", "splits_sha256", "texts_sha256", "row_ids_sha256"):
                require(item[key] == manifest[key], f"Teacher identity mismatch: {key}")
        require(hash_json(graph["row_ids"]) == manifest["row_ids_sha256"], "Row IDs checksum mismatch")
        require(hash_json({k: hash_tensor(graph[k]) for k in ("x", "edge_index", "y")})
                == manifest["graph_sha256"], "Graph tensor checksum mismatch")
        require(hash_json({k: hash_tensor(graph[k]) for k in MASK_KEYS}) == manifest["splits_sha256"],
                "Split tensor checksum mismatch")
        embeddings = teacher["embeddings"]
        require(embeddings.dtype == torch.float32 and list(embeddings.shape) == manifest["embedding_shape"]
                and embeddings.shape[0] == n and bool(torch.isfinite(embeddings).all()),
                "Invalid teacher embeddings")
        require(hash_tensor(embeddings) == manifest["embeddings_sha256"], "Teacher tensor checksum mismatch")
        require(teacher["model"] == manifest["model"] and teacher["revision"] == manifest["revision"],
                "Teacher model mismatch")
        self._datasets[name] = graph, embeddings, manifest
        return self._datasets[name]

    def load_job(self, job):
        key = job_key(job)
        require(job in self.jobs, f"Unplanned job: {key}")
        path = self.root / "jobs" / key
        require(sha256_file(path / "training.json") == self.selection["training_record_sha256"][key],
                "Training record changed after selection")
        record = verify_job(path, job, self.manifest["config_sha256"])
        graph, teacher, manifest = self._load_dataset(job["dataset"])
        require(record["input_identity"] == {"dataset": manifest["data_provenance"], "teacher": manifest},
                "Job input identity mismatch")
        for variant in ("probe", "proxy", "purifier", "full"):
            candidates = record["variants"][variant]["candidates"]
            require(len(candidates) == len(self.config["head"]["lrs"]), "Incomplete head candidate grid")
            for index, (candidate, lr) in enumerate(zip(candidates, self.config["head"]["lrs"])):
                filename = f"{variant}_head_{index}.pt"
                require(candidate["index"] == index and candidate["learning_rate"] == lr
                        and candidate["head_file"] == filename
                        and candidate["head_sha256"] == record["artifact_sha256"][filename],
                        "Head candidate identity mismatch")
        return record, slice_graph(graph, job["dataset"], job["split"]), teacher.clone(), path

    def load_backbone(self, record, path):
        saved = torch.load(Path(path) / "backbone.pt", map_location="cpu", weights_only=True)
        require(saved["config"] == record["backbone_config"], "Backbone configuration mismatch")
        require(state_hash(saved["state"]) == record["backbone_state_sha256"], "Backbone state mismatch")
        model = make_backbone(record["architecture"], record["backbone_config"])
        model.load_state_dict(saved["state"])
        require(all(bool(torch.isfinite(v).all()) for v in model.state_dict().values()), "Non-finite backbone")
        return freeze(model)

    def initial_representation(self, record, variant):
        setup({"seed": record["seed"] + 1000, "cpu_threads": self.followup_config["cpu_threads"]}, "cpu")
        model = make_representation("gcn" if variant == "probe" else variant, record["representation_config"])
        require(state_hash(model.state_dict()) == record["variants"][variant]["initial_representation_state_sha256"],
                "Initial representation hash mismatch")
        return freeze(model)

    def trained_representation(self, record, variant, path):
        model = self.initial_representation(record, variant)
        saved = torch.load(Path(path) / f"{variant}_representation.pt", map_location="cpu", weights_only=True)
        require(state_hash(saved) == record["variants"][variant]["representation_state_sha256"],
                "Representation state mismatch")
        model.load_state_dict(saved)
        require(all(bool(torch.isfinite(v).all()) for v in model.state_dict().values()), "Non-finite representation")
        return freeze(model)

    def original_predictions(self, record, variant):
        row = self._rows[(job_key(record), variant)]
        path = self.root / row["predictions_path"]
        require(sha256_file(path) == row["predictions_sha256"], "Original predictions checksum mismatch")
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key].copy() for key in archive.files}


def output_identity(source, config, kind, implementation_files=()):
    files = [Path(__file__), *(Path(p) for p in implementation_files)]
    return {"schema_version": 1, "kind": kind, "source": source.identity,
            "followup_config_sha256": canonical_hash(config),
            "implementation_sha256": {p.name: sha256_file(p) for p in files},
            "runtime": runtime_manifest(source.config)}


def prepare_output(output, source, config, kind, *, resume=False, implementation_files=()):
    output = Path(output)
    identity = output_identity(source, config, kind, implementation_files)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    try:
        atomic_json(path, identity)
    except FileExistsError:
        require(resume, "Output already exists; use --resume for the same frozen run")
        require(read_json(path) == identity, "Follow-up source/config/implementation/runtime mismatch")
    return identity
