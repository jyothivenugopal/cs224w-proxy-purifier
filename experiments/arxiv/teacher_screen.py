"""Teacher screen: how good is each text encoder on its own?

Every purifier result so far uses MiniLM, which scores 74.8% on Cora and
73.0% on WikiCS with a linear head, several points below the frozen graph
probe (79.6% and 78.8%). If no affordable teacher gets close to the graph,
"the teacher is too weak to add anything" is settled; if one does, it is the
teacher to align to next.

Phases:

``encode``  Encode a dataset's verified node texts with one teacher (pinned
            revision, 256-token limit, L2 normalization, the model's own
            pooling) and save the vectors with a manifest and timing.
``features`` The same head on each dataset's original node features (no text,
            no graph): the baseline the text has to beat. Writes
            ``node_features.json``.
``score``   Fit the November 27 teacher-only head on each saved teacher:
            linear classifier, rates 0.0005 / 0.002 / 0.01, up to 6,000
            epochs with patience 150 on the stopping mask, one rate per
            dataset/teacher by mean validation loss, seeds 101–105 (and
            every WikiCS split). Writes ``summary.json`` and ``RESULTS.md``.

Head initialization uses the November 27 seed offset (seed + 2000), so the
MiniLM row reproduces the earlier teacher-only control.
"""

import argparse
import hashlib
import json
import math
import platform
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

TEACHERS = {
    "minilm": {"model": "sentence-transformers/all-MiniLM-L6-v2",
               "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "pooling": "mean", "dim": 384},
    "mpnet": {"model": "sentence-transformers/all-mpnet-base-v2",
              "revision": "e8c3b32edf5434bc2275fc9bab85f82640a19130", "pooling": "mean", "dim": 768},
    "bge-base": {"model": "BAAI/bge-base-en-v1.5",
                 "revision": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a", "pooling": "cls", "dim": 768},
}
MAX_TOKENS = 256
HEAD = {"lrs": [0.0005, 0.002, 0.01], "epochs": 6000, "patience": 150, "weight_decay": 0.0005}
SEEDS = [101, 102, 103, 104, 105]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_tensor(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


# ----------------------------------------------------------------------------- encode

def load_encoder(name, device):
    from transformers import AutoModel, AutoTokenizer
    spec = TEACHERS[name]
    tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
    model = AutoModel.from_pretrained(spec["model"], revision=spec["revision"], use_safetensors=True,
                                      attn_implementation="eager").to(device).eval().requires_grad_(False)
    require(model.config._commit_hash == spec["revision"], f"{name}: revision mismatch")
    return tokenizer, model


def pool(hidden, mask, method):
    if method == "cls":
        return hidden[:, 0]
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(1) / weights.sum(1).clamp(min=1e-9)


@torch.inference_mode()
def encode_texts(texts, tokenizer, model, method, *, batch_size=32, progress_every=0):
    device = next(model.parameters()).device
    # Sort by length so batches pad less; restore the original order at the end.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = torch.empty(len(texts), model.config.hidden_size)
    for start in range(0, len(texts), batch_size):
        rows = order[start:start + batch_size]
        tokens = tokenizer([texts[i] for i in rows], padding=True, truncation=True,
                           max_length=MAX_TOKENS, return_tensors="pt").to(device)
        hidden = model(**tokens).last_hidden_state
        out[rows] = F.normalize(pool(hidden, tokens["attention_mask"], method).float(), dim=-1).cpu()
        if progress_every and (start // batch_size) % progress_every == 0:
            print(f"  encoded {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
    require(bool(torch.isfinite(out).all()), "Non-finite teacher vectors")
    return out


def encode_phase(args):
    from experiments.arxiv.study_data import load_study_dataset
    dataset = load_study_dataset(args.dataset, args.data_dir, text_root=args.text_root)
    directory = args.output / "teachers" / args.dataset / args.teacher
    require(not (directory / "teacher.pt").exists(), f"{directory} already has vectors")
    directory.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    tokenizer, model = load_encoder(args.teacher, device)
    started = time.perf_counter()
    vectors = encode_texts(dataset.texts, tokenizer, model, TEACHERS[args.teacher]["pooling"],
                           batch_size=args.batch_size, progress_every=args.progress_every)
    seconds = time.perf_counter() - started
    # Spot-check: re-encode three rows one at a time; padding must not change them.
    sample = sorted({0, len(dataset.texts) // 2, len(dataset.texts) - 1})
    single = encode_texts([dataset.texts[i] for i in sample], tokenizer, model,
                          TEACHERS[args.teacher]["pooling"], batch_size=1)
    torch.testing.assert_close(vectors[sample], single, rtol=1e-4, atol=1e-4)
    torch.save({"embeddings": vectors, "row_ids": dataset.row_ids, "teacher": args.teacher,
                **TEACHERS[args.teacher]}, directory / "teacher.pt")
    write_json(directory / "manifest.json", {
        "dataset": args.dataset, "teacher": args.teacher, **TEACHERS[args.teacher],
        "max_tokens": MAX_TOKENS, "normalization": "L2", "shape": list(vectors.shape),
        "embeddings_sha256": sha256_tensor(vectors),
        "texts_sha256": dataset.metadata.get("texts_sha256"),
        "input_recipe": dataset.metadata.get("teacher_input_recipe"),
        "encode_seconds": seconds, "texts_per_second": len(dataset.texts) / seconds,
        "device": str(device), "threads": args.threads, "batch_size": args.batch_size,
        "machine": platform.platform(), "processor": platform.processor() or platform.machine(),
        "torch": torch.__version__, "created_utc": datetime.now(timezone.utc).isoformat(),
    })
    print(f"{args.dataset}/{args.teacher}: {tuple(vectors.shape)} in {seconds:.0f}s "
          f"({len(dataset.texts) / seconds:.1f} texts/s)")


# ----------------------------------------------------------------------------- score

def fit_teacher_head(features, data, seed, *, device="cpu"):
    """Every head rate for one job; returns candidates with validation loss and test argmax."""
    from experiments.arxiv.study_runtime import setup
    from train_distillation import fit_head
    candidates = []
    for index, rate in enumerate(HEAD["lrs"]):
        setup({"seed": seed + 2000, "cpu_threads": 1}, device)
        head = nn.Linear(features.shape[1], int(data.num_classes)).to(features.device)
        history, best_epoch, _ = fit_head(head, features, data.y, data.train_mask, data.stopping_mask,
                                          epochs=HEAD["epochs"], patience=HEAD["patience"],
                                          learning_rate=rate, weight_decay=HEAD["weight_decay"])
        with torch.no_grad():
            logits = head(features)
            val_loss = F.cross_entropy(logits[data.val_mask], data.y[data.val_mask]).item()
        require(math.isfinite(val_loss), "Non-finite validation loss")
        candidates.append({"index": index, "learning_rate": rate, "validation_loss": val_loss,
                           "best_epoch": best_epoch, "stopped_at_limit": len(history) == HEAD["epochs"],
                           "test_prediction": logits[data.test_mask].argmax(-1).cpu().numpy()})
    return candidates


def metrics(pred, truth, num_classes):
    f1 = []
    for c in range(num_classes):
        tp = int(((pred == c) & (truth == c)).sum())
        denominator = int((pred == c).sum() + (truth == c).sum())
        f1.append(2 * tp / denominator if denominator else 0.0)
    return 100 * float((pred == truth).mean()), float(np.mean(f1))


def seed_summary(values):
    by_seed = defaultdict(list)
    for seed, value in values:
        by_seed[seed].append(value)
    means = [statistics.fmean(v) for _, v in sorted(by_seed.items())]
    return {"mean": statistics.fmean(means), "sd": statistics.stdev(means) if len(means) > 1 else 0.0,
            "seeds": len(means)}


def score_dataset(dataset, vectors, *, splits, seeds=SEEDS, device="cpu"):
    """Teacher-only accuracy for one dataset/teacher, selected by mean validation loss."""
    features = vectors.to(device)
    jobs = []
    for split in splits:
        data = dataset.split(split).to(device)
        data.num_classes = dataset.num_classes
        truth = data.y[data.test_mask].cpu().numpy()
        for seed in seeds:
            jobs.append((split, seed, truth, fit_teacher_head(features, data, seed, device=device)))
    means = [statistics.fmean(job[3][i]["validation_loss"] for job in jobs) for i in range(len(HEAD["lrs"]))]
    chosen = min(range(len(means)), key=lambda i: (means[i], i))
    acc, f1 = [], []
    for split, seed, truth, candidates in jobs:
        a, m = metrics(candidates[chosen]["test_prediction"], truth, dataset.num_classes)
        acc.append((seed, a))
        f1.append((seed, m))
    return {"selected_rate": HEAD["lrs"][chosen], "mean_validation_losses": means,
            "accuracy": seed_summary(acc), "macro_f1": seed_summary(f1),
            "heads_at_limit": sum(job[3][chosen]["stopped_at_limit"] for job in jobs), "jobs": len(jobs)}


def graph_reference(repo_root):
    """Frozen-probe accuracy per dataset/backbone from the alignment study, for context."""
    path = Path(repo_root) / "experiments/results/alignment-2026-11-30/summary.json"
    if not path.exists():
        return {}
    groups = json.loads(path.read_text())["groups"]
    return {group: block["arms"]["probe"]["accuracy"]["mean"] for group, block in groups.items()}


def render(results, reference):
    lines = ["# Teacher screen", "",
             "Teacher-only linear classifiers on frozen text vectors (no graph). Accuracy in percent, "
             "mean ± sample SD across seed means; WikiCS averages its 20 splits within each seed first.",
             "Frozen-probe accuracy (graph only, same splits and seeds) from the alignment study is shown for context.", ""]
    for dataset, teachers in results.items():
        refs = {g.split("/")[1]: v for g, v in reference.items() if g.startswith(dataset + "/")}
        ref_text = ", ".join(f"{arch.upper()} {value:.2f}" for arch, value in sorted(refs.items())) or "n/a"
        lines += [f"## {dataset}", "", f"Frozen graph probe: {ref_text}", "",
                  "| Teacher | Dim | Accuracy | Macro-F1 | Head rate | Heads at limit | Encode speed (texts/s) |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name, row in teachers.items():
            speed = row.get("texts_per_second")
            speed_text = f"{speed:.1f}" if speed else "—"
            lines.append(f"| {name} | {TEACHERS[name]['dim']} | {row['accuracy']['mean']:.2f} ± {row['accuracy']['sd']:.2f} | "
                         f"{row['macro_f1']['mean']:.4f} ± {row['macro_f1']['sd']:.4f} | {row['selected_rate']:g} | "
                         f"{row['heads_at_limit']}/{row['jobs']} | {speed_text} |")
        lines.append("")
    lines += ["Encode speeds come from whichever machine encoded each dataset (see each manifest); "
              "compare them within a dataset, not across machines.", ""]
    return "\n".join(lines)


def score_phase(args):
    from experiments.arxiv.study_data import load_study_dataset
    root = args.output / "teachers"
    results = {}
    for dataset_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        name = dataset_dir.name
        if args.datasets and name not in args.datasets:
            continue
        dataset = load_study_dataset(name, args.data_dir, text_root=args.text_root)
        splits = list(range(dataset.split_count))
        for teacher_dir in sorted(p for p in dataset_dir.iterdir() if (p / "teacher.pt").exists()):
            artifact = torch.load(teacher_dir / "teacher.pt", map_location="cpu", weights_only=True)
            require(artifact["row_ids"] == dataset.row_ids, f"{teacher_dir}: row order mismatch")
            manifest = json.loads((teacher_dir / "manifest.json").read_text())
            require(manifest["embeddings_sha256"] == sha256_tensor(artifact["embeddings"]),
                    f"{teacher_dir}: vectors changed after encoding")
            started = time.perf_counter()
            row = score_dataset(dataset, artifact["embeddings"], splits=splits, device=args.device)
            row["texts_per_second"] = manifest["texts_per_second"]
            results.setdefault(name, {})[teacher_dir.name] = row
            print(f"{name}/{teacher_dir.name}: {row['accuracy']['mean']:.2f} "
                  f"({time.perf_counter() - started:.0f}s)", flush=True)
    reference = graph_reference(Path(__file__).resolve().parents[2])
    write_json(args.output / "summary.json", {"head": HEAD, "seeds": SEEDS, "results": results,
                                              "graph_probe_reference": reference})
    (args.output / "RESULTS.md").write_text(render(results, reference))
    print((args.output / "RESULTS.md").read_text())


def features_phase(args):
    from experiments.arxiv.study_data import load_study_dataset
    path = args.output / "node_features.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for name in args.datasets or ("cora", "wikics", "arxiv"):
        if name in results:
            print(f"skip {name}: already scored")
            continue
        dataset = load_study_dataset(name, args.data_dir, text_root=args.text_root)
        started = time.perf_counter()
        row = score_dataset(dataset, dataset.data.x.float(), splits=list(range(dataset.split_count)),
                            device=args.device)
        row.update(feature_dim=int(dataset.data.x.shape[1]), seconds=time.perf_counter() - started)
        results[name] = row
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(path, results)
        print(f"{name}: node features only {row['accuracy']['mean']:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=("encode", "score", "features"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--text-root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", choices=("cora", "wikics", "arxiv"))
    parser.add_argument("--datasets", nargs="+", help="score: restrict to these datasets")
    parser.add_argument("--teacher", choices=sorted(TEACHERS))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=torch.get_num_threads())
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--progress-every", type=int, default=50, help="batches between progress lines")
    args = parser.parse_args()
    if args.phase == "encode":
        require(args.dataset and args.teacher, "encode needs --dataset and --teacher")
        encode_phase(args)
    elif args.phase == "features":
        features_phase(args)
    else:
        score_phase(args)


if __name__ == "__main__":
    main()
