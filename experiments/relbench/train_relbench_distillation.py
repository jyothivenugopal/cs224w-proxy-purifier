"""Experiments B, C, and D and their frozen GraphSAGE control for RelBench driver-dnf.

Variants (all share one frozen backbone and one embedding export per run):

* ``frozen_control``: linear head on the raw GraphSAGE embedding.
* ``frozen_control_relations`` (with relations): the control plus the same
  log-count relation features the relation-aware purifier receives, so any
  gain from those extra inputs is not credited to purification.
* ``proxy_only`` / ``shared_purifier_no_kl`` (with ``--kcl-ablations``): the
  Cora ablations of the knowledge-compression loss (KCL): the linear proxy
  alone, and the full purifier trained with the instance term only.
* ``shared_purifier``: full purifier trained with the full KCL.
* ``type_aware_purifier`` / ``relation_aware_purifier``: the extensions.

Stage 1 (alignment) trains each purifier with KCL against teacher text
embeddings. Stage 2 fits a linear head on standardized frozen features,
choosing learning rate, weight decay and epoch by validation ROC-AUC.
"""

import hashlib
import json
from pathlib import Path

import torch

from knowledge_compression_loss import KnowledgeCompressionLoss
from proxy_purifier import ProxyPurifier


RACE_TYPE = "races"
HEAD_LEARNING_RATES = (1e-3, 1e-2, 1e-1)
HEAD_WEIGHT_DECAYS = (0.0, 1e-4, 1e-2)
CONVERGENCE_TOLERANCE = 0.01  # Relative loss drop allowed over the last 10% of epochs.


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


class StandardizedHead(torch.nn.Module):
    """Linear head on features z-scored with training-split statistics."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.linear = torch.nn.Linear(mean.numel(), 1)

    def forward(self, features):
        return self.linear((features - self.mean) / self.std)


def fit_head(features, splits, task, epochs, seed, *,
             learning_rates=HEAD_LEARNING_RATES, weight_decays=HEAD_WEIGHT_DECAYS):
    """Fit a linear head, selecting lr, weight decay and epoch on validation ROC-AUC.

    Raw GraphSAGE embeddings (64-d) and purifier outputs (text_dim) have very
    different scales, so one fixed learning rate can favour one of them.
    Standardizing and giving every variant the same small search removes that
    confound. The test split is never used for selection.
    """
    train = features["train"]
    mean = train.mean(dim=0)
    std = train.std(dim=0, correction=0).clamp_min(1e-6)
    val_table = task.get_table("val")
    best = {"val_roc_auc": float("-inf")}
    for lr in learning_rates:
        for weight_decay in weight_decays:
            torch.manual_seed(seed)
            head = StandardizedHead(mean, std).to(train.device)
            optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
            for epoch in range(1, epochs + 1):
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    head(train).squeeze(-1), splits["train"]["labels"]
                )
                if not torch.isfinite(loss):
                    break
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    val = head(features["val"]).squeeze(-1).sigmoid().cpu().numpy()
                auc = float(task.evaluate(val, val_table)["roc_auc"])
                if auc > best["val_roc_auc"]:
                    best = {"val_roc_auc": auc, "best_epoch": epoch, "lr": lr,
                            "weight_decay": weight_decay,
                            "state": {k: v.detach().clone() for k, v in head.state_dict().items()}}
    if "state" not in best:
        raise RuntimeError("No head configuration produced a finite validation score")
    head = StandardizedHead(mean, std).to(train.device)
    head.load_state_dict(best.pop("state"))
    head.eval()
    best["search"] = {"learning_rates": list(learning_rates),
                      "weight_decays": list(weight_decays), "standardized": True}
    return head, best


def alignment_summary(history, tolerance=CONVERGENCE_TOLERANCE):
    """Describe whether Stage 1 had stopped improving by its last epoch."""
    window = max(1, len(history) // 10)
    before, final = history[-window - 1] if len(history) > window else history[0], history[-1]
    drop = (before - final) / abs(before) if before else 0.0
    return {"initial": history[0], "final": final, "epochs": len(history),
            "relative_drop_last_10pct": drop, "converged": drop < tolerance}


def load_test_labels(task):
    """Return test labels when this RelBench version exposes them, else None.

    Labels are used only for bootstrap intervals after every choice has been
    made on validation.
    """
    try:
        table = task.get_table("test", mask_input_cols=False)
        return table.df[task.target_col].to_numpy()
    except (TypeError, KeyError, AttributeError, ValueError):
        return None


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
    if args.compare_relations:
        variants["frozen_control_relations"] = {
            split: torch.cat((z, splits[split]["relations"]), dim=-1) for split, z in raw.items()
        }
    if not args.control_only:
        targets, teacher_info = teacher_targets(db, task, splits["train"], races, args.device)
        groups = [raw["train"]]
        if races is not None:
            groups.append(races["embeddings"])
        report["teacher"] = teacher_info
        report["alignment_rows"] = dict(zip(("drivers", RACE_TYPE), map(len, groups)))
        report["alignment_type_weights"] = "equal"
        report["alignment_row_weighting"] = (
            "one driver row per training cutoff (drivers with more races count more); "
            "each historical race once; node types averaged with equal weight"
        )
        report["alignment_loss"] = {}
        report["alignment_summary"] = {}
        report["lambda_kl"] = {}
        names = ["shared_purifier"] if (
            not args.compare_relations or args.compare_types or args.kcl_ablations) else []
        if args.kcl_ablations:
            names = ["proxy_only", "shared_purifier_no_kl"] + names
        if races is not None and (args.compare_types or args.compare_relations):
            names.append("type_aware_purifier")
        contexts = [None] * len(groups)
        if args.compare_relations:
            names.append("relation_aware_purifier")
            contexts = [splits["train"]["relations"], races["relations"]]
            report["relation_context"] = {"edge_types": edge_types, "encoding": "log1p incoming edge counts"}
        for name in names:
            # Every variant starts from the same shared purifier initialization,
            # so differences come from the architecture or loss, not the init.
            torch.manual_seed(args.seed)
            graph_dim, text_dim = groups[0].size(1), targets[0].size(1)
            shared = ProxyPurifier(graph_dim, text_dim).to(args.device)
            purifier = shared
            if name == "proxy_only":
                purifier = torch.nn.Linear(graph_dim, text_dim).to(args.device)
                purifier.load_state_dict(shared.proxy.state_dict())
            elif name in ("type_aware_purifier", "relation_aware_purifier"):
                relation_dim = len(edge_types) if name == "relation_aware_purifier" else 0
                purifier = TypeAwarePurifier(graph_dim, text_dim, relation_dim).to(args.device)
                purifier.purifier.load_state_dict(shared.state_dict())
            typed = isinstance(purifier, TypeAwarePurifier)

            def transform(z, node_type, context=None):
                if typed:
                    ids = torch.full((len(z),), node_type, dtype=torch.long, device=z.device)
                    return purifier(z, ids, context)
                return purifier(z)

            # Cora's ablations: "proxy" and "purifier" use the instance term only;
            # the full model adds the distribution-level KL term.
            lambda_kl = 0.0 if name in ("proxy_only", "shared_purifier_no_kl") else args.lambda_kl
            torch.manual_seed(args.seed)
            objective = KnowledgeCompressionLoss(lambda_kl=lambda_kl)
            optimizer = torch.optim.Adam(purifier.parameters(), lr=args.alignment_lr)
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
            report["lambda_kl"][name] = lambda_kl
            summary = alignment_summary(alignment)
            report["alignment_summary"][name] = summary
            if not summary["converged"]:
                print(f"WARNING: {name} alignment loss still fell "
                      f"{summary['relative_drop_last_10pct']:.1%} over the last 10% of "
                      f"{args.alignment_epochs} epochs; consider more --alignment-epochs.",
                      flush=True)
        if names == ["shared_purifier"]:
            report["alignment_loss"] = report["alignment_loss"]["shared_purifier"]

    from relbench.submit import evaluate_task, write_prediction_table

    args.output.mkdir(parents=True)
    torch.save({split: {key: value.cpu() if torch.is_tensor(value) else value
                        for key, value in data.items()} for split, data in splits.items()},
               args.output / "frozen_embeddings.pt")
    if races is not None:
        torch.save({key: tensor.cpu() for key, tensor in races.items()},
                   args.output / "frozen_race_embeddings.pt")
    test_predictions = {}
    for name, features in variants.items():
        head, scores = fit_head(features, splits, task, args.epochs, args.seed + 1)
        modules[name] = head.state_dict()
        with torch.no_grad():
            predictions = head(features["test"]).squeeze(-1).sigmoid().cpu().numpy()
        test_predictions[name] = predictions
        pred_path = args.output / f"{name}_test.csv"
        write_prediction_table(task, predictions, pred_path)
        test = evaluate_task(f'{expected_config["dataset"]}/{expected_config["task"]}', pred_path)
        scores["test_roc_auc"] = float(test["roc_auc"])
        report["variants"][name] = scores
        print(f"{name}: {scores}", flush=True)
    torch.save(modules, args.output / "heads_and_purifier.pt")

    report["test_bootstrap"] = bootstrap_report(task, test_predictions, args)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


def bootstrap_report(task, test_predictions, args):
    """Paired bootstrap intervals for test ROC-AUC gaps, when labels are available."""
    if not args.bootstrap_resamples:
        return {"skipped": "disabled with --bootstrap-resamples 0"}
    labels = load_test_labels(task)
    if labels is None:
        return {"skipped": "this RelBench version does not expose test labels locally"}
    from .relbench_stats import paired_bootstrap_auc

    results = {}
    for reference in ("frozen_control", "shared_purifier"):
        if reference in test_predictions and len(test_predictions) > 1:
            results[reference] = paired_bootstrap_auc(
                labels, test_predictions, reference,
                n_resamples=args.bootstrap_resamples, seed=args.seed,
            )
    return results
