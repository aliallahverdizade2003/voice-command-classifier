"""Select an alternative V3 rejection threshold on the original validation groups."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import torch

from dataset import sha, write_json
from evaluation import load_model
from finetune_pairs import read_split
from finetune_temporal import infer
from network import mel_transform
from retrain import DATASET, OUTPUT, ROOT
from train_robust import NEG_INDEX, split_sources, validation_set
from train_temporal import populate


def choose_threshold(outputs):
    trials = []
    for percent in range(30, 96):
        threshold = percent / 100
        score = 0
        record = {"threshold": threshold}
        for name, confidence, candidate, labels in outputs:
            pred = candidate.masked_fill(confidence < threshold, NEG_INDEX)
            correct = int((pred == labels).sum())
            wrong = int(((pred != labels) & (pred != NEG_INDEX)).sum())
            score += (2 if name == "clean" else 1) * (correct - 2 * wrong)
            record[name + "_correct"] = correct
            record[name + "_wrong"] = wrong
        record["score"] = score
        trials.append(record)
    eligible = [r for r in trials if r["negative_wrong"] <= 3]
    if not eligible:
        raise ValueError("No threshold met the validation false-accept limit.")
    return max(eligible, key=lambda r: (r["score"], r["threshold"])), trials


@torch.no_grad()
def run(source, output):
    if output.exists():
        raise FileExistsError("Choose a fresh --output directory.")
    torch.set_num_threads(3)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required.")
    parts, lookup, data = read_split(OUTPUT, DATASET)
    _, _, reserved = split_sources(parts)
    training = json.loads((source / "training/selection.json").read_text(encoding="utf-8"))
    if training["reserved_negative_ids"] != [row["sample_id"] for row in reserved]:
        raise ValueError("Validation negatives differ from training selection.")
    populate(data, parts["validation"] + reserved, DATASET, lookup, ffmpeg)
    checkpoint = source / "model/best_model.pth"
    net, config = load_model(checkpoint, "cpu")
    settings = json.loads(checkpoint.with_name("best_config.json").read_text(encoding="utf-8"))
    groups = validation_set(data, parts["validation"], reserved, mel_transform(config))
    outputs = []
    for name, x, labels in groups:
        logits = infer(net, x, settings["mel_offsets"]).mean(0)
        confidence, candidate = (logits / settings["calibration"]["temperature"]).softmax(1).max(1)
        outputs.append((name, confidence, candidate, labels))
    best, trials = choose_threshold(outputs)
    original = next(row for row in trials if row["threshold"] == settings["calibration"]["threshold"])
    if original["score"] != training["selected"]["score"]:
        raise ValueError("Validation results changed since checkpoint selection.")
    print("Validation:", original, best, flush=True)
    settings["calibration"]["threshold"] = best["threshold"]
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "calibrated"
        write_json(staging / "model/best_config.json", settings)
        shutil.copyfile(checkpoint, staging / "model/best_model.pth")
        write_json(staging / "calibration.json", dict(
            checkpoint_sha256=sha(checkpoint.read_bytes()), max_false_accepts=3,
            criterion=training["criterion"], original=original, selected=best, trials=trials))
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/temporal_commands_v3")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output)
