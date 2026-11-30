"""Experiments B, C, and D and their frozen GraphSAGE control for RelBench driver-dnf."""

import hashlib
import json
from pathlib import Path

import torch
from relbench.submit import evaluate_task, write_prediction_table

from knowledge_compression_loss import KnowledgeCompressionLoss
from proxy_purifier import ProxyPurifier


RACE_TYPE = "races"


class TypeAwarePurifier(torch.nn.Module):
    """Add a learned node-type embedding before the shared proxy and purifier."""

    def __init__(self, graph_dim, text_dim, relation_dim=0):
        super().__init__()
        self.type_embedding = torch.nn.Embedding(2, graph_dim)
        torch.nn.init.zeros_(self.type_embedding.weight)
        self.purifier = ProxyPurifier(graph_dim, text_dim)

        self.relation_projection = None
        if relation_dim:
            self.relation_projection = torch.nn.Linear(relation_dim, graph_dim, bias=False)
            torch.nn.init.zeros_(self.relation_projection.weight)

    def forward(self, z, type_ids, relations=None):
        conditioned = z + self.type_embedding(type_ids)
        if self.relation_projection is not None:
            conditioned = conditioned + self.relation_projection(relations)
        return self.purifier(conditioned)


def relation_counts(batch, node_type, edge_types):
    """Count incoming sampled edges per relation and log-scale the counts."""
    counts = torch.zeros(batch[node_type].num_nodes, len(edge_types),
                         device=batch[node_type].n_id.device)
    for column, edge_type in enumerate(edge_types):
        if edge_type[2] == node_type and edge_type in batch.edge_types:
            destinations = batch[edge_type].edge_index[1]
            counts[:, column] = torch.bincount(destinations, minlength=len(counts))
    return counts.log1p()


@torch.no_grad()
def export_embeddings(encode, make_loader, task, device, *, include_races, edge_types=()):
    splits = {}
    races = {}
    race_cutoffs = {}
    race_relations = {}
    for split in ("train", "val", "test"):
        table = task.get_table(split)
        vectors, row_ids, driver_ids, driver_relations = [], [], [], []
        for batch in make_loader(split):
            seeds = batch[task.entity_table]
            row_ids.append(seeds.input_id.cpu())
            driver_ids.append(seeds.n_id[:seeds.batch_size].cpu())
            batch = batch.to(device)
            if edge_types:
                driver_relations.append(
                    relation_counts(batch, task.entity_table, edge_types)[:seeds.batch_size]
                )
            if include_races and split == "train":
                encoded = encode(batch, all_types=True)
                vectors.append(encoded[task.entity_table][:seeds.batch_size])
                race_nodes = batch[RACE_TYPE]
                cutoffs = seeds.seed_time[race_nodes.batch]
                historical = race_nodes.time < cutoffs
                counts = relation_counts(batch, RACE_TYPE, edge_types)
                for race_id, cutoff, vector, context in zip(
                    race_nodes.n_id[historical].tolist(), cutoffs[historical].tolist(),
                    encoded[RACE_TYPE][historical], counts[historical],
                ):
                    if race_id not in races:
                        races[race_id] = vector.clone()
                        race_cutoffs[race_id] = cutoff
                        if edge_types:
                            race_relations[race_id] = context.clone()
            else:
                vectors.append(encode(batch))
        rows = torch.cat(row_ids)
        drivers = torch.cat(driver_ids)
        expected = torch.tensor(table.df[task.entity_col].tolist(), dtype=torch.long)
        if not torch.equal(rows, torch.arange(len(expected))) or not torch.equal(drivers, expected):
            raise RuntimeError(f"{split} embeddings do not match the official task rows")
        splits[split] = {
            "embeddings": torch.cat(vectors),
            "row_id": rows,
            "driver_id": drivers,
            "cutoff": table.df[task.time_col].astype(str).tolist(),
        }
        if edge_types:
            splits[split]["relations"] = torch.cat(driver_relations)
        if split != "test":
            splits[split]["labels"] = torch.tensor(
                table.df[task.target_col].tolist(), dtype=torch.float32, device=device
            )
    race_data = None
    if include_races:
        if not races:
            raise RuntimeError("No historical race nodes were sampled in training")
        race_data = {"embeddings": torch.stack(list(races.values())),
                     "race_id": torch.tensor(list(races)),
                     "cutoff_unix": torch.tensor(list(race_cutoffs.values()))}
        if edge_types:
            race_data["relations"] = torch.stack(list(race_relations.values()))
    return splits, race_data


def teacher_targets(db, task, train, races, device):
    from embed_cora import MODEL, REVISION, encode, load_teacher

    table = db.table_dict[task.entity_table]
    drivers = table.df.set_index(table.pkey_col)
    unique_ids, inverse = torch.unique(train["driver_id"], return_inverse=True)
    profiles = drivers.loc[unique_ids.tolist(), ["forename", "surname", "nationality"]]
    texts = [
        f"Formula One driver: {row.forename} {row.surname}. Nationality: {row.nationality}."
        for row in profiles.itertuples(index=False)
    ]
    tokenizer, teacher = load_teacher(device)
    targets = encode(texts, tokenizer, teacher)[inverse].to(device)
    groups = [targets]
    info = {"model": MODEL, "revision": REVISION, "unique_drivers": len(texts),
            "fields": list(profiles.columns), "scope": "static train driver profiles"}
    if races is not None:
        table = db.table_dict[RACE_TYPE]
        records = table.df.set_index(table.pkey_col).loc[races["race_id"].tolist()]
        descriptions = [
            f"Formula One race: {row.name}. Season: {row.year}. Round: {row.round}."
            for row in records.itertuples(index=False)
        ]
        groups.append(encode(descriptions, tokenizer, teacher).to(device))
        info["unique_races"] = len(descriptions)
        info["race_fields"] = ["name", "year", "round"]
    return groups, info


def fit_head(features, splits, task, epochs, seed):
    torch.manual_seed(seed)
    train = features["train"]
    head = torch.nn.Linear(train.size(1), 1).to(train.device)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.01)
    val_table = task.get_table("val")
    best_auc = float("-inf")
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            head(train).squeeze(-1), splits["train"]["labels"]
        )
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            val = head(features["val"]).squeeze(-1).sigmoid().cpu().numpy()
        auc = float(task.evaluate(val, val_table)["roc_auc"])
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best_state = {key: tensor.detach().clone() for key, tensor in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, {"best_epoch": best_epoch, "val_roc_auc": best_auc}


def run_frozen_experiment(args, backbone, encode, make_loader, task, db, edge_types, expected_config):
    source = torch.load(args.frozen_checkpoint, map_location="cpu", weights_only=True)
    for key, value in expected_config.items():
        if source["config"].get(key) != value:
            raise ValueError(f"Backbone checkpoint has incompatible {key}")
    backbone.load_state_dict(source["model_state_dict"])
    backbone.eval().requires_grad_(False)
    splits, races = export_embeddings(
        encode, make_loader, task, args.device,
        include_races=args.compare_types or args.compare_relations,
        edge_types=edge_types if args.compare_relations else (),
    )
    raw = {split: data["embeddings"] for split, data in splits.items()}
    variants = {"frozen_control": raw}
    modules = {}
    report = {
        "backbone_epoch": source["epoch"], "backbone_config": source["config"],
        "backbone_sha256": hashlib.sha256(Path(args.frozen_checkpoint).read_bytes()).hexdigest(),
        "seed": args.seed, "sampling_batch_size": args.batch_size, "head_epochs": args.epochs,
        "variants": {},
    }
    if not args.control_only:
        targets, teacher_info = teacher_targets(db, task, splits["train"], races, args.device)
        groups = [raw["train"]]
        if races is not None:
            groups.append(races["embeddings"])
        report["teacher"] = teacher_info
        report["alignment_rows"] = dict(zip(("drivers", RACE_TYPE), map(len, groups)))
        report["alignment_type_weights"] = "equal"
        report["alignment_loss"] = {}
        names = ["shared_purifier"] if not args.compare_relations or args.compare_types else []
        if races is not None:
            names.append("type_aware_purifier")
        contexts = [None] * len(groups)
        if args.compare_relations:
            names.append("relation_aware_purifier")
            contexts = [splits["train"]["relations"], races["relations"]]
            report["relation_context"] = {"edge_types": edge_types, "encoding": "log1p incoming edge counts"}
        for name in names:
            torch.manual_seed(args.seed)
            graph_dim, text_dim = groups[0].size(1), targets[0].size(1)
            shared = ProxyPurifier(graph_dim, text_dim).to(args.device)
            purifier = shared
            if name != "shared_purifier":
                relation_dim = len(edge_types) if name == "relation_aware_purifier" else 0
                purifier = TypeAwarePurifier(graph_dim, text_dim, relation_dim).to(args.device)
                purifier.purifier.load_state_dict(shared.state_dict())

            def transform(z, node_type, context=None):
                if name != "shared_purifier":
                    ids = torch.full((len(z),), node_type, dtype=torch.long, device=z.device)
                    return purifier(z, ids, context)
                return purifier(z)

            torch.manual_seed(args.seed)
            objective = KnowledgeCompressionLoss()
            optimizer = torch.optim.Adam(purifier.parameters(), lr=0.001)
            alignment = []
            for _ in range(args.alignment_epochs):
                optimizer.zero_grad(set_to_none=True)
                losses = [
                    objective(transform(z, node_type, context), target)
                    for node_type, (z, target, context) in enumerate(zip(groups, targets, contexts))
                ]
                loss = torch.stack(losses).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("Purifier alignment loss is non-finite")
                loss.backward()
                optimizer.step()
                alignment.append(loss.item())
            purifier.eval().requires_grad_(False)
            with torch.no_grad():
                variants[name] = {
                    split: transform(z, 0, splits[split].get("relations"))
                    for split, z in raw.items()
                }
            modules["purifier" if name == "shared_purifier" else name + "_module"] = purifier.state_dict()
            report["alignment_loss"][name] = alignment
        if races is None:
            report["alignment_loss"] = report["alignment_loss"]["shared_purifier"]

    args.output.mkdir(parents=True)
    torch.save({split: {key: value.cpu() if torch.is_tensor(value) else value
                        for key, value in data.items()} for split, data in splits.items()},
               args.output / "frozen_embeddings.pt")
    if races is not None:
        torch.save({key: tensor.cpu() for key, tensor in races.items()},
                   args.output / "frozen_race_embeddings.pt")
    for name, features in variants.items():
        head, scores = fit_head(features, splits, task, args.epochs, args.seed + 1)
        modules[name] = head.state_dict()
        with torch.no_grad():
            predictions = head(features["test"]).squeeze(-1).sigmoid().cpu().numpy()
        pred_path = args.output / f"{name}_test.csv"
        write_prediction_table(task, predictions, pred_path)
        test = evaluate_task(f'{expected_config["dataset"]}/{expected_config["task"]}', pred_path)
        scores["test_roc_auc"] = float(test["roc_auc"])
        report["variants"][name] = scores
        print(f"{name}: {scores}", flush=True)
    torch.save(modules, args.output / "heads_and_purifier.pt")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
