"""Summarize saved ogbn-arxiv GraphSAGE predictions by training frequency.

Redraw the figure from its CSV: python writeup/report/arxiv_class_groups.py
Recompute the CSV and PDF: python writeup/report/arxiv_class_groups.py --ogb-zip /path/to/arxiv.zip
Pass --repo to read the committed results from another checkout.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import zipfile

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = Path("experiments/results/arxiv-trinity-2026-12-01")
N_CLASSES = 40
SEEDS = range(101, 106)
CSV = HERE / "arxiv-class-groups.csv"
PDF = HERE / "arxiv-class-groups.pdf"


def checksum(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{name}: SHA-256 mismatch")


def zip_vector(archive, name):
    return np.loadtxt(io.BytesIO(gzip.decompress(archive.read(name))), dtype="<i8", delimiter=",")


def calculate(ogb_zip, repo):
    results = repo / RESULTS
    receipt = json.loads((results / "verification.json").read_text())
    checks = receipt["data"]
    checksum(ogb_zip.read_bytes(), checks["archive_sha256"]["arxiv.zip"], "Official graph ZIP")
    with zipfile.ZipFile(ogb_zip) as z:
        labels = zip_vector(z, "arxiv/raw/node-label.csv.gz")
        train = np.sort(zip_vector(z, "arxiv/split/time/train.csv.gz"))
        test = np.sort(zip_vector(z, "arxiv/split/time/test.csv.gz"))
    for name, ids in (("train", train), ("test", test)):
        checksum(ids.tobytes(), checks["split_node_ids_int64le_sha256"][name], name)
    y = labels[test]
    checksum(y.tobytes(), checks["test_labels_int64le_sha256"], "Ordered test labels")
    train_n = np.bincount(labels[train], minlength=N_CLASSES)
    test_n = np.bincount(y, minlength=N_CLASSES)
    csv_bytes = (results / "per_seed.csv").read_bytes()
    checksum(csv_bytes, receipt["per_seed_csv_sha256"], "Selected results")
    saved = {(int(row["seed"]), row["arm"]): row for row in csv.DictReader(io.StringIO(csv_bytes.decode()))
             if row["backbone"] == "sage"}
    scores = {"probe": [], "full": []}
    hits = {"probe": [], "full": []}
    with tarfile.open(results / "alignment-evidence.tar.gz") as archive:
        selections = json.load(archive.extractfile("head_selection.json"))["selections"]
        for seed in SEEDS:
            job = f"arxiv-sage-split00-seed{seed}"
            blob = archive.extractfile(f"jobs/{job}/test_predictions.npz").read()
            checksum(blob, receipt["job_prediction_archives_sha256"][job], job)
            with np.load(io.BytesIO(blob), allow_pickle=False) as predictions:
                for arm in scores:
                    selection = selections[f"arxiv/sage/{arm}"]
                    choice = selection["selected_index"]
                    if choice != np.argmin(selection["mean_validation_losses"]):
                        raise ValueError(f"{arm}: classifier differs from validation selection")
                    pred = predictions[f"{arm}_{choice}"].astype(int)
                    if pred.shape != y.shape or not ((pred >= 0) & (pred < N_CLASSES)).all():
                        raise ValueError(f"{job} {arm}: invalid prediction shape or class")
                    correct = np.bincount(y[y == pred], minlength=N_CLASSES)
                    f1 = 2 * correct / (test_n + np.bincount(pred, minlength=N_CLASSES))
                    row = saved[seed, arm]
                    if int(row["test_correct"]) != correct.sum() or abs(f1.mean() - float(row["macro_f1"])) > 1e-12:
                        raise ValueError(f"{job} {arm}: scores differ from saved results")
                    scores[arm].append(f1)
                    hits[arm].append(correct)

    # Rank by training frequency, then by integer subject ID to resolve ties.
    order = np.lexsort((np.arange(N_CLASSES), train_n))
    groups = (("10 least common", order[:10]), ("Middle 20", order[10:30]), ("10 most common", order[30:]))
    output = []
    for group, classes in groups:
        row = dict(group=group, subjects=len(classes), test_papers=int(test_n[classes].sum()))
        row["test_share_pct"] = round(100 * row["test_papers"] / len(test), 6)
        for arm in scores:
            row[f"{arm}_mean_f1_0_to_100"] = round(100 * np.asarray(scores[arm])[:, classes].mean(), 6)
        output.append(row)

    average = {arm: np.mean(values, axis=0) for arm, values in scores.items()}
    delta = average["full"] - average["probe"]
    print("Subjects with lower / tied / higher mean F1:",
          np.count_nonzero(delta < -1e-10), np.count_nonzero(abs(delta) <= 1e-10), np.count_nonzero(delta > 1e-10))
    for arm, counts in hits.items():
        print(f"{arm} correct on the ten least common subjects, seeds 101–105:",
              np.asarray(counts)[:, order[:10]].sum(axis=1).tolist())
    return output


def plot(rows):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    figure, axes = plt.subplots(figsize=(6.45, 2.55))
    figure.subplots_adjust(left=0.34, right=0.978, top=0.80, bottom=0.22)
    positions = np.arange(len(rows))
    styles = (("probe", -0.16, "Frozen GraphSAGE", "#2f4c5a", "#2f4c5a", None),
              ("full", 0.16, "Full purifier", "#f2e4d4", "#70502e", "////"))
    for key, offset, label, fill, edge, hatch in styles:
        values = [float(row[f"{key}_mean_f1_0_to_100"]) for row in rows]
        bars = axes.barh(positions + offset, values, height=0.246, color=fill, edgecolor=edge,
                         hatch=hatch, linewidth=0.9, label=label, zorder=3)
        axes.bar_label(bars, labels=[f"{v:.1f}" for v in values], fontsize=8.4, padding=3)
    labels = [f"{row['group']}\n{int(row['test_papers']):,} papers ({float(row['test_share_pct']):.2f}%)" for row in rows]
    axes.set_yticks(positions, labels, fontsize=8.8)
    axes.set_ylim(len(rows) - 0.52, -0.52)
    axes.set_xticks(np.arange(0, 101, 20))
    axes.set_xlim(0, 100)
    axes.set_xlabel("Mean subject F1 (0–100)     Higher is better", fontsize=9)
    axes.set_axisbelow(True)
    axes.grid(axis="x", color="#d3d3d3", linewidth=0.6)
    axes.spines[["top", "left", "right"]].set_visible(False)
    axes.spines["bottom"].set_color("#909090")
    axes.tick_params(axis="y", length=0, pad=7)
    axes.tick_params(axis="x", length=3, color="#909090", labelsize=8.5)
    axes.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, borderaxespad=0,
                fontsize=8.7, columnspacing=1.3, handlelength=1.6)
    figure.text(0.04, 0.97, "Training frequency", ha="left", va="top", fontsize=9.0, weight="bold")
    figure.text(0.04, 0.90, "Test papers and share", ha="left", va="top", fontsize=8.4, color="#444444")
    figure.text(0.34, 0.97, "ogbn-arxiv  |  GraphSAGE  |  seeds 101–105", ha="left", va="top", fontsize=9.0, weight="bold")
    figure.savefig(PDF, metadata={"Title": "ogbn-arxiv GraphSAGE subject F1 by training frequency",
                                  "CreationDate": None, "ModDate": None})
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ogb-zip", type=Path, help="Official ogbn-arxiv ZIP; recompute the CSV before plotting.")
    parser.add_argument("--repo", type=Path, default=HERE.parents[1], help="Checkout containing the arXiv study.")
    args = parser.parse_args()
    if args.ogb_zip:
        rows = calculate(args.ogb_zip, args.repo)
        with CSV.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with CSV.open(newline="") as stream:
        plot(list(csv.DictReader(stream)))
