"""Compare compact temporal command models on the fixed session-disjoint split."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np
from scipy import signal
import torch

from classifiers import TEMPORAL_ARCH
from dataset import LABELS, NEGATIVE, RATE, sha, waveform, write_csv, write_json
from evaluation import apply_threshold, load_model, scores, select_threshold
from finetune_pairs import pair_results, read_split
from network import Experiment
from plots import confusion_plot
from retrain import DATASET, OUTPUT, ROOT, decode
from training import logits_for, make_loader, model_device, train_experiment


NEW_OUTPUT = ROOT / "outputs/temporal_commands_v1"
PAIRED_OUTPUT = ROOT / "outputs/paired_commands_v1"


def populate(data, rows, dataset, lookup, ffmpeg):
    def read(row):
        relative = row["sample_id"]
        path = dataset / relative
        if sha(path.read_bytes()) != lookup[relative]["sha256"]:
            raise ValueError(f"Source checksum mismatch: {relative}")
        return relative, waveform(decode(path, ffmpeg))

    with ThreadPoolExecutor(max_workers=6) as pool:
        data.audio.update(pool.map(read, rows))


def stress_recordings(data, rows):
    """Fixed simulation of bandwidth, gain and background variations."""
    audio = {}
    for index, row in enumerate(rows):
        name = row["sample_id"]
        rng = np.random.default_rng(20261215 + index)
        x = data.audio[name]
        cutoff = rng.uniform(1700, 4200)
        filtered = signal.sosfilt(signal.butter(2, cutoff, fs=RATE, output="sos"), x)
        filtered *= 10 ** (rng.uniform(-13, 4) / 20)
        time = np.arange(len(x)) / RATE
        noise = signal.lfilter([1], [1, -.93], rng.standard_normal(len(x)))
        noise *= np.sqrt(np.mean(filtered ** 2)) / max(1e-10, np.sqrt(np.mean(noise ** 2)))
        noise *= 10 ** (-rng.uniform(14, 25) / 20)
        drift = .015 * np.sin(2 * np.pi * rng.uniform(24, 55) * time) * np.exp(-2 * time)
        audio[name] = np.clip(filtered + noise + drift, -1, 1).astype(np.float32)
    return replace(data, audio=audio)


def infer(model, config, data, rows, device):
    return logits_for(model, make_loader(data, rows, config), device)


def evaluate(outputs, rows, policy):
    logits, targets = outputs
    predicted, confidence, candidate = apply_threshold(logits, policy["temperature"], policy["threshold"])
    return scores(targets.numpy(), predicted), [
        {"sample_id": row["sample_id"], "expected": row["label"],
         "candidate": LABELS[int(candidate[i])], "confidence": float(confidence[i]),
         "prediction": LABELS[int(predicted[i])]}
        for i, row in enumerate(rows)
    ]


def summary(metrics):
    matrix = {row["expected"]: row for row in metrics["confusion_matrix"]}
    three_pairs = pair_results(metrics)
    expected_color = matrix["09_color_doppler"]
    expected_power = matrix["10_power_doppler"]
    return {
        "count": metrics["count"], "correct": metrics["correct"], "accuracy": metrics["accuracy"],
        "wrong": metrics["wrong_accepted_commands"], "rejected": metrics["rejected_commands"],
        "false_acceptance_rate": metrics["false_acceptance_rate"],
        "pair_confusions": sum(p["first_as_second"] + p["second_as_first"] for p in three_pairs),
        "doppler_as_auto_gain": expected_color["07_toggle_auto_gain"] + expected_power["07_toggle_auto_gain"],
        "pairs": three_pairs,
    }


def run(dataset, baseline, output):
    if (output / "evaluation/metrics.json").exists():
        raise FileExistsError("Choose a new --output for a new experiment.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg must be available on PATH.")
    device = model_device()
    torch.set_num_threads(2 if device.type == "cuda" else 4)
    parts, lookup, data = read_split(baseline, dataset)
    print(f"Decoding {len(parts['train'])} training and {len(parts['validation'])} validation files.", flush=True)
    populate(data, parts["train"] + parts["validation"], dataset, lookup, ffmpeg)
    validation_rows = parts["validation"]
    validation_stress = stress_recordings(data, validation_rows)
    common = Experiment(
        "temporal_log_mel", feature="log_mel", n_mels=48, hop=160, crop="energy",
        channels=(32, 48, 64, 96), kernel=5, head_hidden=80, time_bins=3, dropout=.23,
        batch_size=40, learning_rate=.0018, weight_decay=.0007, optimizer="adamw",
        scheduler=True, smoothing=.02, early_stop=8, clip_gradient=2., epochs=27,
        augmentation="channel_and_spec",
    )
    candidates = []
    for config in (common, replace(common, name="temporal_fixed_pcen", feature="fixed_pcen")):
        trial = train_experiment(config, data, parts, output / "training", architecture=TEMPORAL_ARCH)
        checkpoint = Path(trial["best_checkpoint"])
        model, config = load_model(checkpoint, device)
        clean = infer(model, config, data, validation_rows, device)
        stress = infer(model, config, validation_stress, validation_rows, device)
        calibration = select_threshold(torch.cat((clean[0], stress[0])), torch.cat((clean[1], stress[1])))
        val_clean = summary(evaluate(clean, validation_rows, calibration)[0])
        val_stress = summary(evaluate(stress, validation_rows, calibration)[0])
        val_rank = (val_clean["correct"] + val_stress["correct"],
                    -val_clean["wrong"] - val_stress["wrong"], val_clean["correct"])
        candidates.append({"name": config.name, "rank": val_rank, "checkpoint": str(checkpoint),
                           "config": trial["config"], "validation_clean": val_clean, "validation_stress": val_stress,
                           "calibration": calibration, "best_epoch": trial["best"]["epoch"],
                           "epochs_executed": trial["epochs_executed"], "parameters": trial["parameter_count"]})
        write_json(checkpoint.with_name("summary.json"), {
            **trial, "best_checkpoint": checkpoint.relative_to(output).as_posix()
        })
        print(f"{config.name} validation: {val_clean['correct']}/{val_clean['count']} clean, "
              f"{val_stress['correct']}/{val_stress['count']} simulated channel.", flush=True)

    winner = max(candidates, key=lambda row: row["rank"])
    checkpoint = Path(winner["checkpoint"])
    model_dir = output / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(checkpoint, model_dir / "best_model.pth")
    write_json(model_dir / "best_config.json", {
        "architecture_and_training": winner["config"], "best_epoch": winner["best_epoch"],
        "calibration": winner["calibration"],
        "selected_by": "Combined clean and simulated-channel validation accuracy, then wrong accepts.",
    })
    report = output / "evaluation"
    write_json(report / "selection.json", {
        "winner": winner["name"], "checkpoint_sha256": sha(checkpoint.read_bytes()),
        "dataset_manifest_sha256": data.manifest_hash,
        "split_sha256": sha((baseline / "evaluation/dataset_split.csv").read_bytes()),
        "candidates": [{**trial, "checkpoint": Path(trial["checkpoint"]).relative_to(output).as_posix()}
                       for trial in candidates],
    })
    print("Selection fixed. Opening held-out files.", flush=True)
    test_rows, negatives = parts["test"], parts["negative_check"]
    populate(data, test_rows + negatives, dataset, lookup, ffmpeg)
    stressed = stress_recordings(data, test_rows)
    comparisons = {}
    for name, weights, settings in (
        ("current_cnn", baseline / "model/best_model.pth", baseline / "model/best_config.json"),
        ("paired_cnn", PAIRED_OUTPUT / "training/experiments/paired_commands/best.pth",
         PAIRED_OUTPUT / "evaluation/app_comparison_config.json"),
        ("temporal", checkpoint, model_dir / "best_config.json"),
    ):
        model, config = load_model(weights, device)
        policy = json.loads(settings.read_text(encoding="utf-8"))["calibration"]
        test, predictions = evaluate(infer(model, config, data, test_rows, device), test_rows, policy)
        stress, stress_predictions = evaluate(infer(model, config, stressed, test_rows, device), test_rows, policy)
        negative, negative_predictions = evaluate(infer(model, config, data, negatives, device), negatives, policy)
        comparisons[name] = {"test": summary(test), "simulated_channel": summary(stress),
                             "negative_check": summary(negative), "parameters": sum(p.numel() for p in model.parameters()),
                             "threshold": policy["threshold"]}
        for split, rows in (("test", predictions), ("simulated_channel", stress_predictions),
                            ("negative_check", negative_predictions)):
            write_csv(report / f"{name}_{split}.csv", rows)
        if name == "temporal":
            write_csv(report / "classification_report.csv", test["per_class"])
            matrix = test["confusion_matrix"]
            confusion_plot(report / "confusion_matrix.png", matrix, "Temporal model | held-out real commands",
                           max(max(r[k] for k in LABELS) for r in matrix))
        print(f"{name}: {test['correct']}/{test['count']} clean, {stress['correct']}/{stress['count']} "
              f"simulated channel, {negative['correct']}/{negative['count']} negatives rejected.", flush=True)

    write_json(report / "metrics.json", {
        "selected_model": winner["name"], "comparison": comparisons,
        "note": "The original session split is reused. Channel degradation is simulated; no live speakers are added.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--baseline", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=NEW_OUTPUT)
    args = parser.parse_args()
    run(args.dataset.resolve(), args.baseline.resolve(), args.output.resolve())
