"""Fine-tune the command classifier on matched recordings of confusable pairs."""
import argparse
from collections import Counter
import csv
from dataclasses import replace
import json
from pathlib import Path
import shutil

import torch

from dataset import ArchiveData, LABELS, NEGATIVE, sha, waveform, write_csv, write_json
from evaluation import apply_threshold, load_model, scores, select_threshold
from plots import confusion_plot
from retrain import DATASET, OUTPUT, ROOT, decode
from training import logits_for, make_loader, model_device, train_experiment


PAIRS = (
    ("09_color_doppler", "10_power_doppler"),
    ("03_decrease_depth", "02_increase_depth"),
    ("05_decrease_gain", "04_increase_gain"),
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_split(baseline, dataset):
    evaluation = baseline / "evaluation"
    manifest = dataset / "manifest.csv"
    manifest_hash = sha(manifest.read_bytes())
    summary = json.loads((evaluation / "dataset_audit.json").read_text(encoding="utf-8"))
    if manifest_hash != summary["manifest_sha256"]:
        raise ValueError("The fixed evaluation split belongs to a different dataset.")
    lookup = {row["relative_path"]: row for row in read_csv(manifest)}
    rows = read_csv(evaluation / "dataset_split.csv")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("A recording appears more than once in the fixed split.")
    parts = {name: [row for row in rows if row["split"] == name]
             for name in ("train", "validation", "test", "negative_check")}
    owners = {}
    for row in rows:
        source = lookup[row["sample_id"]]
        group = row["session_id"]
        if (row["split"] not in parts or row["label"] != source["label"]
                or row["series"] != source["series"]):
            raise ValueError(f"Invalid fixed split entry: {row['sample_id']}")
        if group and owners.setdefault(group, row["split"]) != row["split"]:
            raise ValueError(f"Recording group crosses splits: {group}")
    return parts, lookup, ArchiveData(manifest_hash, {}, [], summary)


def load_audio(data, rows, dataset, lookup, ffmpeg):
    for row in rows:
        relative = row["sample_id"]
        path = dataset / relative
        if sha(path.read_bytes()) != lookup[relative]["sha256"]:
            raise ValueError(f"Source checksum mismatch: {relative}")
        data.audio[relative] = waveform(decode(path, ffmpeg))


def emphasize_pairs(rows):
    by_session = {(r["session_id"], r["label"]) for r in rows if r["series"] == "real"}
    counterparts = {label: other for a, b in PAIRS for label, other in ((a, b), (b, a))}
    priority = {a for a, _ in PAIRS}
    matched = [r for r in rows if r["series"] == "real" and r["label"] in counterparts
               and (r["session_id"], counterparts[r["label"]]) in by_session]
    repeats = matched + [r for r in matched if r["label"] in priority]
    return rows + repeats, dict(Counter(r["label"] for r in matched))


def pair_results(metrics):
    matrix = {row["expected"]: row for row in metrics["confusion_matrix"]}
    return [
        {"first": a, "second": b, "first_as_second": matrix[a][b],
         "second_as_first": matrix[b][a], "first_rejected": matrix[a][NEGATIVE],
         "second_rejected": matrix[b][NEGATIVE], "first_correct": matrix[a][a],
         "second_correct": matrix[b][b]}
        for a, b in PAIRS
    ]


def evaluate(model, config, data, rows, device, policy):
    logits, targets = logits_for(model, make_loader(data, rows, config), device)
    prediction, confidence, candidate = apply_threshold(logits, policy["temperature"], policy["threshold"])
    return scores(targets.numpy(), prediction), [
        {"sample_id": row["sample_id"], "expected": row["label"],
         "candidate": LABELS[int(candidate[i])], "confidence": float(confidence[i]),
         "prediction": LABELS[int(prediction[i])]}
        for i, row in enumerate(rows)
    ]


def run(dataset, baseline, output):
    if (output / "evaluation/metrics.json").exists():
        raise FileExistsError("Choose a new --output for a new experiment.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg must be available on PATH.")
    device = model_device()
    torch.set_num_threads(2 if device.type == "cuda" else 4)
    parts, lookup, data = read_split(baseline, dataset)
    weighted_train, matched = emphasize_pairs(parts["train"])
    if len(matched) != 2 * len(PAIRS):
        raise ValueError("Each focus class needs a matched recording from a training session.")
    print("Matched real training clips per focus class:", matched, flush=True)
    print(f"Decoding {len(parts['train'])} training and {len(parts['validation'])} validation files.", flush=True)
    load_audio(data, parts["train"] + parts["validation"], dataset, lookup, ffmpeg)
    base_path = baseline / "model/best_model.pth"
    _, base_config = load_model(base_path, device)
    config = replace(base_config, name="paired_commands", learning_rate=.0003, epochs=10, early_stop=5)
    trial = train_experiment(config, data, {**parts, "train": weighted_train}, output / "training",
                             warm_start=base_path)
    checkpoint = Path(trial["best_checkpoint"])
    model, config = load_model(checkpoint, device)
    logits, targets = logits_for(model, make_loader(data, parts["validation"], config), device)
    calibration = select_threshold(logits, targets)
    report = output / "evaluation"
    write_json(report / "selection.json", {
        "checkpoint_sha256": sha(checkpoint.read_bytes()),
        "baseline_sha256": sha(base_path.read_bytes()), "dataset_manifest_sha256": data.manifest_hash,
        "split_sha256": sha((baseline / "evaluation/dataset_split.csv").read_bytes()),
        "selection": "Validation accuracy, macro F1 and loss. Threshold selected on validation.",
        "matched_real_training": matched, "train_unique": len(parts["train"]),
        "train_draws_per_epoch": len(weighted_train), "calibration": calibration,
    })

    print("Checkpoint and threshold fixed. Scoring the held-out recordings.", flush=True)
    load_audio(data, parts["test"] + parts["negative_check"], dataset, lookup, ffmpeg)
    current, predictions = evaluate(model, config, data, parts["test"], device, calibration)
    negative, negative_predictions = evaluate(model, config, data, parts["negative_check"], device, calibration)
    base = json.loads((baseline / "evaluation/metrics.json").read_text(encoding="utf-8"))
    base_metrics = base["test_calibrated"]
    write_csv(report / "predictions.csv", predictions)
    write_csv(report / "negative_predictions.csv", negative_predictions)
    write_csv(report / "classification_report.csv", current["per_class"])
    matrix = current["confusion_matrix"]
    confusion_plot(report / "confusion_matrix.png", matrix, "Targeted fine-tuning | held-out real commands",
                   max(max(r[k] for k in LABELS) for r in matrix))
    write_json(checkpoint.with_name("summary.json"), {
        **trial, "best_checkpoint": checkpoint.relative_to(output).as_posix()
    })
    write_json(report / "metrics.json", {
        "comparison": {
            "baseline": {"test": base_metrics, "pairs": pair_results(base_metrics),
                         "negative_check": base["negative_check"]},
            "targeted": {"test": current, "pairs": pair_results(current), "negative_check": negative},
        },
        "best_validation": trial["best"], "epochs_executed": trial["epochs_executed"],
        "note": "The original session split is reused. Its errors motivated this study; no new speakers were recorded.",
    })
    print(f"Baseline {base_metrics['correct']}/{base_metrics['count']}; "
          f"targeted {current['correct']}/{current['count']}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--baseline", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/paired_commands_v1")
    args = parser.parse_args()
    run(args.dataset.resolve(), args.baseline.resolve(), args.output.resolve())
