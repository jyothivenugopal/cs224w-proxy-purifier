"""Train a temporal GraphSAGE baseline on RelBench rel-f1/driver-dnf.

Requires RelBench 3, PyTorch, PyG, PyTorch Frame, and a compatible pyg-lib
installation for temporal neighbor sampling. Run with --help for options.
The model and sampler follow RelBench's examples/gnn_entity.py.
"""

import argparse
import copy
import json
from pathlib import Path

DATASET = "rel-f1"
TASK = "driver-dnf"
FANOUT = [16, 8]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=0,
                        help="Train this many epochs. Zero runs one smoke-test batch.")
    parser.add_argument("--output", type=Path, help="New directory for checkpoint and metrics.")
    parser.add_argument("--frozen-checkpoint", type=Path,
                        help="Experiment A checkpoint for the frozen control and shared purifier.")
    parser.add_argument("--control-only", action="store_true",
                        help="Run only the frozen control, without loading the text teacher.")
    parser.add_argument("--compare-types", action="store_true",
                        help="Compare shared and type-aware purifiers on driver and race rows.")
    parser.add_argument("--compare-relations", action="store_true",
                        help="Compare type-aware and type-and-relation-aware purifiers.")
    parser.add_argument("--kcl-ablations", action="store_true",
                        help="Add proxy-only and no-KL purifier variants (the Cora KCL ablations).")
    parser.add_argument("--alignment-epochs", type=int, default=200,
                        help="Stage 1 full-batch steps (Cora uses 200; PR #8 results used 30).")
    parser.add_argument("--alignment-lr", type=float, default=1e-3)
    parser.add_argument("--lambda-kl", type=float, default=1e-3,
                        help="KL weight for the full KCL variants.")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000,
                        help="Paired test bootstrap resamples; 0 disables it.")
    parser.add_argument("--task", choices=(TASK, "driver-top3"), default=TASK)
    args = parser.parse_args()
    if args.frozen_checkpoint and (not args.epochs or args.alignment_epochs < 1):
        parser.error("Frozen experiments require positive head and alignment epochs")
    if (args.compare_types or args.compare_relations or args.kcl_ablations) and (
            not args.frozen_checkpoint or args.control_only):
        parser.error("Type, relation and KCL comparisons require a frozen checkpoint "
                     "and teacher alignment")
    if args.alignment_lr <= 0 or args.lambda_kl < 0 or args.bootstrap_resamples < 0:
        parser.error("--alignment-lr must be positive; --lambda-kl and "
                     "--bootstrap-resamples must be nonnegative")
    if args.control_only and not args.frozen_checkpoint:
        parser.error("--control-only requires --frozen-checkpoint")
    if args.epochs < 0:
        parser.error("--epochs must be nonnegative")
    if args.epochs and not args.output:
        parser.error("--output is required for evaluation runs")
    if args.output and args.output.exists():
        parser.error("--output must name a new directory")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    import torch
    from relbench import load_dataset
    from relbench.modeling.graph import get_node_train_table_input, make_pkey_fkey_graph
    from relbench.modeling.nn import HeteroEncoder, HeteroGraphSAGE, HeteroTemporalEncoder
    from relbench.modeling.utils import get_stype_proposal
    from relbench.submit import evaluate_task, write_prediction_table
    from torch_frame import stype
    from torch_geometric.loader import NeighborLoader
    from torch_geometric.seed import seed_everything
    from torch_geometric.typing import WITH_PYG_LIB

    if not WITH_PYG_LIB:
        parser.error("Temporal NeighborLoader requires a compatible pyg-lib build.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Choose --device cpu or use a GPU runtime.")

    # In frozen runs this seed also drives neighbor sampling for the embedding
    # export, so a seed sweep covers sampling noise as well as fitting noise.
    seed_everything(args.seed)
    dataset = load_dataset(DATASET)
    task = dataset.load_task(args.task)
    db = dataset.get_db()
    column_types = get_stype_proposal(db)
    # Treat strings as categorical row attributes for this lightweight baseline.
    # This keeps the graph free of pretrained text encoders.
    for columns in column_types.values():
        for name, kind in columns.items():
            if kind == stype.text_embedded:
                columns[name] = stype.categorical
    graph, column_stats = make_pkey_fkey_graph(
        db, col_to_stype_dict=column_types, remove_columns=task.hidden_columns()
    )

    def make_loader(split, *, shuffle=False):
        inputs = get_node_train_table_input(task.get_table(split), task)
        return NeighborLoader(
            graph,
            num_neighbors=FANOUT,
            time_attr="time",
            input_nodes=inputs.nodes,
            input_time=inputs.time,
            transform=inputs.transform,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=0,
        )

    entity = task.entity_table
    print(f"{DATASET}/{args.task}: {len(graph.node_types)} node types, "
          f"{len(graph.edge_types)} edge types", flush=True)
    width = 64
    model = torch.nn.ModuleDict({
        "table": HeteroEncoder(
            channels=width,
            node_to_col_names_dict={
                name: graph[name].tf.col_names_dict for name in graph.node_types
            },
            node_to_col_stats=column_stats,
        ),
        "time": HeteroTemporalEncoder(
            node_types=[name for name in graph.node_types if "time" in graph[name]],
            channels=width,
        ),
        "sage": HeteroGraphSAGE(
            node_types=graph.node_types,
            edge_types=graph.edge_types,
            channels=width,
            aggr="sum",
            num_layers=len(FANOUT),
        ),
        "head": torch.nn.Linear(width, 1),
    }).to(args.device)

    def encode(batch, *, all_types=False):
        seeds = batch[entity]
        features = model["table"](batch.tf_dict)
        relative_times = model["time"](seeds.seed_time, batch.time_dict, batch.batch_dict)
        for node_type, relative_time in relative_times.items():
            features[node_type] = features[node_type] + relative_time
        encoded = model["sage"](features, batch.edge_index_dict)
        if all_types:
            return encoded
        return encoded[entity][:seeds.batch_size]

    if args.frozen_checkpoint:
        from .train_relbench_distillation import run_frozen_experiment

        run_frozen_experiment(args, model, encode, make_loader, task, db, graph.edge_types,
                              {"dataset": DATASET, "task": args.task, "channels": width,
                               "fanout": FANOUT})
        return

    train_loader = make_loader("train", shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    def forward(batch):
        return model["head"](encode(batch)).squeeze(-1)

    def train_batch(batch):
        batch = batch.to(args.device)
        optimizer.zero_grad(set_to_none=True)
        logits = forward(batch)
        labels = batch[entity].y.float().reshape(-1)
        if logits.shape != labels.shape or logits.numel() != batch[entity].batch_size:
            raise RuntimeError("Expected one logit and label per training example.")
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Training produced a non-finite loss.")
        loss.backward()
        optimizer.step()
        return loss.item(), logits.numel()

    @torch.no_grad()
    def predict(loader):
        model.eval()
        predictions = [
            forward(batch.to(args.device)).sigmoid().cpu() for batch in loader
        ]
        return torch.cat(predictions).numpy()

    if not args.epochs:
        loss, count = train_batch(next(iter(train_loader)))
        print(f"Optimizer steps: 1 | seed rows: {count} | logits: {count} | "
              f"training loss: {loss:.6f}")
        return

    val_table = task.get_table("val")
    val_loader = make_loader("val")
    best_auc = float("-inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_rows = 0.0, 0
        for batch in train_loader:
            loss, rows = train_batch(batch)
            total_loss += loss * rows
            total_rows += rows
        metrics = task.evaluate(predict(val_loader), val_table)
        auc = float(metrics["roc_auc"])
        mean_loss = total_loss / total_rows
        history.append({"epoch": epoch, "train_loss": mean_loss, "val_roc_auc": auc})
        print(f"Epoch {epoch}: train loss={mean_loss:.6f}, val ROC-AUC={auc:.6f}",
              flush=True)
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    args.output.mkdir(parents=True)
    config = {"dataset": DATASET, "task": args.task, "seed": args.seed,
              "epochs": args.epochs, "batch_size": args.batch_size,
              "fanout": FANOUT, "channels": width, "device": args.device}
    torch.save({"model_state_dict": best_state, "config": config,
                "epoch": best_epoch}, args.output / "checkpoint.pt")
    report = {"config": config, "best_epoch": best_epoch,
              "best_val_roc_auc": best_auc, "history": history}
    report_path = args.output / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    pred_path = args.output / "test_predictions.csv"
    write_prediction_table(task, predict(make_loader("test")), pred_path)
    test_metrics = evaluate_task(f"{DATASET}/{args.task}", pred_path)
    report["test"] = {key: float(value) for key, value in test_metrics.items()}
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Selected epoch {best_epoch}; test metrics: {report['test']}")


if __name__ == "__main__":
    main()
