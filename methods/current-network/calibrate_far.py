"""Secondary comparison at a validation error budget matched to V3.1."""
import argparse
import csv
import json
from pathlib import Path

import torch

from dataset import LABELS, NEGATIVE, RATE, sha, write_csv, write_json
from evaluate_far import plot, statistics
from far_field import DEST, FarPredictor
from finetune_pairs import read_split
from retrain import DATASET, OUTPUT
from train_far import contrast, validation_examples
from train_temporal import populate


def counts(rows, threshold):
    wrong = false = correct = 0
    for target, label, confidence in rows:
        if confidence < threshold or label == NEGATIVE:
            continue
        if target == NEGATIVE:
            false += 1
        elif target != label:
            wrong += 1
        else:
            correct += 1
    return dict(correct=correct, wrong=wrong, false_accepts=false)


def select(model):
    parts, lookup, data = read_split(OUTPUT, DATASET)
    populate(data, parts["validation"], DATASET, lookup, "ffmpeg")
    base, new = [], []
    for pcm, target in validation_examples(data, parts["validation"]):
        if contrast(pcm) >= model.cutoff:
            continue
        for predictor, rows in ((model.base, base), (model, new)):
            prediction = predictor.predict(pcm, RATE, microphone=True)
            rows.append((LABELS[target], prediction["candidate"] or NEGATIVE, prediction["confidence"] or 0.))
    limit = counts(base, model.base.noisy.threshold)
    for pct in range(70, 100):
        threshold = pct / 100
        result = counts(new, threshold)
        if result["wrong"] <= limit["wrong"] and result["false_accepts"] <= limit["false_accepts"]:
            return dict(threshold=threshold, baseline=limit, validation=result)
    raise ValueError("No validation threshold meets both error limits.")


def run(root):
    torch.set_num_threads(1)
    model = FarPredictor(root / "model")
    selected = select(model)
    path = root / "evaluation/predictions.csv"
    with path.open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    for row in rows:
        row["cm"] = int(row["cm"]) if row["cm"] else None
        row["near_db"] = int(row["near_db"]) if row["near_db"] else None
        if row["route"] == "far" and float(row["confidence"] or 0.) < selected["threshold"]:
            row["v32"] = NEGATIVE
    selected.update(predictions_sha256=sha(path.read_bytes()), summary=statistics(rows))
    write_json(root / "evaluation/conservative.json", selected)
    write_csv(root / "evaluation/conservative.csv", selected["summary"])
    original = json.loads((root / "evaluation/metrics.json").read_text(encoding="utf-8"))
    plot(root / "evaluation/comparison.png", original["summary"], selected)
    print(selected["threshold"], selected["baseline"], selected["validation"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEST)
    run(parser.parse_args().root)
