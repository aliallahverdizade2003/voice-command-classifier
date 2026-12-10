"""Generate publication-ready figures from the saved CNN study results."""
import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from dataset import LABELS


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot_audit(output_dir, summary):
    rows = read_rows(output_dir / "dataset_audit.csv")
    valid = [r for r in rows if r["audit_state"] == "eligible"]
    labels = [label.split("_", 1)[1].replace("_", " ").title() for label in LABELS]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    axes[0].barh(labels, [summary["eligible_by_class"][c] for c in LABELS], color="#32658b")
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Recordings", title="Class support")
    axes[1].hist([float(r["duration_seconds"]) for r in valid], bins=25, color="#307a75")
    axes[1].axvline(3., color="#b65445", linestyle="--", label="CNN input: 3 s")
    axes[1].set(xlabel="Duration (s)", ylabel="Recordings", title="Clip duration")
    axes[1].legend()
    axes[2].hist([float(r["rms_dbfs"]) for r in valid], bins=23, color="#725493")
    axes[2].set(xlabel="RMS level (dBFS)", ylabel="Recordings", title="Recording level")
    fig.savefig(output_dir / "dataset_audit.png", dpi=150)
    plt.close(fig)


def confusion_plot(path, rows, title, maximum):
    matrix = np.asarray([[row[label] for label in LABELS] for row in rows])
    labels = [label.split("_", 1)[1].replace("_", " ").title() for label in LABELS[:-1]]
    fig, axis = plt.subplots(figsize=(11.5, 9.5), layout="constrained")
    graph = axis.imshow(matrix, vmin=0, vmax=maximum, cmap="viridis")
    axis.set_xticks(np.arange(len(LABELS)), [*labels, "Rejected"], rotation=55, ha="right")
    axis.set_yticks(np.arange(len(LABELS)), [*labels, "No command"])
    axis.set(title=title, xlabel="Predicted label", ylabel="Expected label")
    for x, y in np.ndindex(matrix.shape):
        value = matrix[x, y]
        rgb = graph.cmap(graph.norm(value))[:3]
        foreground = "#132030" if np.dot(rgb, [.2126, .7152, .0722]) > .52 else "white"
        axis.text(y, x, str(value), ha="center", va="center", fontsize=9, color=foreground)
    fig.colorbar(graph, ax=axis, label="Recordings", shrink=.92)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def study_plots(output_dir, metrics):
    data = read_rows(output_dir / "training_history.csv")
    names = list(dict.fromkeys(["baseline", metrics["winner"]]))
    fig, axes = plt.subplots(len(names), 2, figsize=(12, 4.1 * len(names)), squeeze=False, layout="constrained")
    for i, name in enumerate(names):
        rows = [r for r in data if r["experiment"] == name]
        epochs = [int(r["epoch"]) for r in rows]
        for j, field in enumerate(("loss", "accuracy")):
            axis = axes[i, j]
            for split, style in (("train", "-"), ("validation", "--")):
                axis.plot(epochs, [float(r[f"{split}_{field}"]) for r in rows], style, label=split)
            if field == "accuracy":
                axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.set(title=f"{name} | {field.title()}", xlabel="Epoch")
            axis.legend()
    fig.savefig(output_dir / "training_curves.png", dpi=145)
    plt.close(fig)

    maximum = max(max(row[label] for label in LABELS)
                  for name in ("baseline", "selected", "selected_calibrated")
                  for row in metrics[name]["confusion_matrix"])
    titles = dict(baseline="Original CNN", selected=metrics["winner"], selected_calibrated=f"{metrics['winner']} with rejection")
    for name in titles:
        suffix = "" if name == "selected" else "_" + name
        rows = metrics[name]["confusion_matrix"]
        confusion_plot(output_dir / f"confusion_matrix{suffix}.png", rows,
                       f"{titles[name]} | Session-held-out test | N={metrics[name]['count']}", maximum)

    comparison = metrics["comparison"]
    fig, axis = plt.subplots(figsize=(9, 6), layout="constrained")
    axis.barh([r["experiment"] for r in comparison], [r["test_accuracy"] for r in comparison], color="#32658b")
    axis.invert_yaxis()
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.set(xlim=(0, 1), xlabel="Accuracy", title="CNN variants | Same held-out test")
    fig.savefig(output_dir / "experiment_comparison.png", dpi=150)
    plt.close(fig)

    base = metrics["baseline"]["per_class"][:-1]
    best = metrics["selected"]["per_class"][:-1]
    labels = [r["class_name"].split("_", 1)[1].replace("_", " ").title() for r in best]
    fig, axis = plt.subplots(figsize=(10, 7), layout="constrained")
    y = np.arange(len(labels))
    axis.barh(y - .18, [r["recall"] for r in base], height=.35, label="Baseline")
    axis.barh(y + .18, [r["recall"] for r in best], height=.35, label="Selected")
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.set(xlim=(0, 1), xlabel="Recall", title="Per-command performance")
    axis.legend()
    fig.savefig(output_dir / "per_class_performance.png", dpi=150)
    plt.close(fig)
