"""Train the existing command network on the complete, session-labelled local dataset."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
import io
from importlib.metadata import version
import json
import platform
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import wave

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

from dataset import (ArchiveData, COMMANDS, LABELS, NEGATIVE, RATE, partition, pcm_info,
                     sha, trimmed_fingerprint, waveform, write_csv, write_json)
from evaluation import apply_threshold, load_model, scores, select_threshold
from network import Experiment
from plots import confusion_plot, plot_audit
from similarity import review_similar_waveforms
from training import logits_for, make_loader, model_device, train_experiment


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "datasets/Ultrasound_Voice_Dataset"
OUTPUT = ROOT / "outputs/current_network_v2"


def decode(path, ffmpeg):
    try:
        if path.suffix.lower() == ".wav":
            return pcm_info(path.read_bytes())[0]
    except (ValueError, wave.Error, EOFError):
        pass
    return subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
         "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ).stdout


def load_dataset(root, report):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg must be available on PATH.")
    manifest = (root / "manifest.csv").read_bytes()
    source = list(csv.DictReader(io.StringIO(manifest.decode("utf-8-sig"))))
    paths = {row["relative_path"] for row in source}
    files = {path.relative_to(root).as_posix() for path in root.glob("*/*")
             if path.suffix.lower() in {".mp3", ".wav"} and path.is_file()}
    if paths != files or len(source) != len(paths):
        raise ValueError("The manifest must list each audio file exactly once.")

    def inspect(row):
        rel = PurePosixPath(row["relative_path"])
        if (len(rel.parts) != 2 or rel.parts[0] != row["label"] or row["label"] not in LABELS
                or row["series"] not in {"initial", "real"}):
            raise ValueError(f"Invalid manifest item: {rel}")
        if row["series"] == "real" and row["label"] != NEGATIVE and not row["session_id"]:
            raise ValueError(f"Missing recording session: {rel}")
        path = root.joinpath(*rel.parts)
        if sha(path.read_bytes()) != row["sha256"]:
            raise ValueError(f"Source checksum mismatch: {rel}")
        pcm = decode(path, ffmpeg)
        if not pcm:
            raise ValueError(f"Empty audio: {rel}")
        x = waveform(pcm)
        rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
        item = {**row, "sample_id": rel.as_posix(), "source_sha256": row["sha256"],
                "pcm_sha256": sha(pcm), "trim_sha256": trimmed_fingerprint(pcm),
                "duration_seconds": len(x) / RATE, "rms_dbfs": float(20 * np.log10(max(rms, 1e-10))),
                "audit_state": "eligible", "reason": ""}
        if np.max(np.abs(x)) < .005:
            item.update(audit_state="excluded", reason="Below the app's minimum peak amplitude")
        return item, x

    audit, audio = [], {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, (row, x) in enumerate(pool.map(inspect, source), 1):
            audit.append(row)
            if row["audit_state"] == "eligible":
                audio[row["sample_id"]] = x
            if i % 400 == 0:
                print(f"Decoded {i}/{len(source)} recordings", flush=True)
    data = ArchiveData(sha(manifest), audio, [r for r in audit if r["sample_id"] in audio], {})
    near = review_similar_waveforms(data, report)
    return data, audit, near


def split_dataset(data, audit, near, report):
    by_id = {r["sample_id"]: r for r in data.rows}
    parent = {sample_id: sample_id for sample_id in by_id}

    def leader(sample_id):
        while parent[sample_id] != sample_id:
            parent[sample_id] = parent[parent[sample_id]]
            sample_id = parent[sample_id]
        return sample_id

    def join(first, second):
        a, b = sorted((leader(first), leader(second)))
        parent[b] = a

    fingerprints = {}
    for row in data.rows:
        sample_id = row["sample_id"]
        for key in ("pcm_sha256", "trim_sha256"):
            join(sample_id, fingerprints.setdefault((key, row[key]), sample_id))
    for pair in near["flagged_pairs"]:
        join(pair["first"], pair["second"])

    # Keep one representative for each matching waveform, prioritizing the real series.
    representatives = {}
    for row in sorted(data.rows, key=lambda r: (r["series"] != "real", r["sample_id"])):
        key = leader(row["sample_id"]), row["label"]
        if key in representatives:
            row.update(audit_state="excluded", reason=f"Waveform repeat of {representatives[key]['sample_id']}")
        else:
            representatives[key] = row
    if len({root for root, _ in representatives}) != len(representatives):
        conflicting = {root for root, count in Counter(root for root, _ in representatives).items() if count > 1}
        for (root, _), row in representatives.items():
            if root in conflicting:
                row.update(audit_state="excluded", reason="Matching waveform has conflicting labels")

    real_commands = [r for r in data.rows if r["audit_state"] == "eligible"
                     and r["series"] == "real" and r["label"] in COMMANDS]
    # Link complete sessions when a duplicate links two otherwise distinct sessions.
    session_owner = {}
    for row in data.rows:
        if row["session_id"]:
            sample_id = row["sample_id"]
            join(sample_id, session_owner.setdefault(row["session_id"], sample_id))
    for row in real_commands:
        row["original_session"] = row["session_id"]
        row["session_id"] = leader(row["sample_id"])
    grouped = replace(data, rows=real_commands,
                      summary={"eligible_by_class": Counter(row["label"] for row in real_commands)})
    parts = partition(grouped, allow_repartition=True)
    held_out = {r["sample_id"] for split in ("validation", "test") for r in parts[split]}
    held_groups = {leader(sample_id) for sample_id in held_out}
    for row in data.rows:
        if row["audit_state"] != "eligible":
            continue
        if row["series"] == "initial":
            if leader(row["sample_id"]) in held_groups:
                row.update(audit_state="excluded", reason="Waveform matches a held-out session")
            else:
                parts["train"].append(row)
        elif row["label"] == NEGATIVE:
            parts.setdefault("negative_check", []).append(row)
    for name in parts:
        parts[name] = [by_id[r["sample_id"]] for r in parts[name]]
    assert set(r["label"] for r in parts["train"]) == set(LABELS)
    assert set(r["label"] for r in parts["validation"]) == set(COMMANDS)
    assert set(r["label"] for r in parts["test"]) == set(COMMANDS)
    splits = {name: {"count": len(rows), "by_label": dict(Counter(r["label"] for r in rows)),
                     "by_series": dict(Counter(r["series"] for r in rows)),
                     "session_groups": len({r.get("session_id") for r in rows if r.get("session_id")})}
              for name, rows in parts.items()}
    for row in audit:
        row.setdefault("original_session", row["session_id"])
    write_csv(report / "dataset_audit.csv", audit)
    fields = ("sample_id", "label", "series", "original_session", "session_id")
    write_csv(report / "dataset_split.csv", [
        {"split": name, **{key: r[key] for key in fields}} for name, rows in parts.items() for r in rows
    ])
    summary = {"manifest_sha256": data.manifest_hash, "source_files": len(audit),
               "audit_counts": dict(Counter(r["audit_state"] for r in audit)),
               "exclusions": dict(Counter(
                   r["reason"].split(" of ")[0] for r in audit if r["audit_state"] == "excluded"
               )), "splits": splits,
               "eligible_by_class": dict(Counter(r["label"] for r in audit if r["audit_state"] == "eligible"))}
    write_json(report / "dataset_audit.json", summary)
    plot_audit(report, {**summary, "eligible_by_class": Counter(summary["eligible_by_class"])})
    return parts, summary


def run(root, output):
    torch.set_num_threads(2 if torch.cuda.is_available() else 4)
    report = output / "evaluation"
    model_dir = output / "model"
    training_dir = output / "training"
    model_dir.mkdir(parents=True, exist_ok=True)
    if (report / "metrics.json").exists():
        raise FileExistsError("This evaluation already exists. Choose a new --output for another study.")

    write_json(training_dir / "environment.json", {
        "python": platform.python_version(),
        "platform": platform.system(),
        "packages": {name: version(name) for name in
                     ("torch", "torchaudio", "numpy", "scipy", "scikit-learn", "matplotlib")},
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch_threads": torch.get_num_threads(),
    })
    data, audit, near = load_dataset(root, report)
    parts, summary = split_dataset(data, audit, near, report)
    print(json.dumps(summary["splits"], indent=2), flush=True)
    # Reuse the architecture and spectrogram augmentation selected in the previous study.
    config = Experiment(
        "full_dataset", n_mels=48, hop=320, crop="energy", channels=(24, 40, 64),
        controller_log=True, head_hidden=96, batch_size=32, learning_rate=.0015, weight_decay=.001,
        optimizer="adamw", scheduler=True, smoothing=.015, early_stop=7, clip_gradient=2.,
        epochs=28, augmentation="spec", temporal_gru_hidden=40,
    )
    trial = train_experiment(config, data, parts, training_dir)
    model, config = load_model(trial["best_checkpoint"])
    device = model_device()

    def infer(rows):
        return logits_for(model, make_loader(data, rows, config), device)

    val, labels = infer(parts["validation"])
    calibration = select_threshold(val, labels)
    checkpoint = Path(trial["best_checkpoint"])
    write_json(model_dir / "best_config.json", {"architecture_and_training": trial["config"],
               "best_epoch": trial["best"]["epoch"], "calibration": calibration,
               "selected_by": "Validation accuracy, macro F1, then loss."})
    shutil.copyfile(checkpoint, model_dir / "best_model.pth")
    logits, targets = infer(parts["test"])
    predicted, confidence, candidates = apply_threshold(logits, calibration["temperature"], calibration["threshold"])
    raw = scores(targets.numpy(), candidates)
    calibrated = scores(targets.numpy(), predicted)
    write_csv(report / "predictions.csv", [
        {"sample_id": row["sample_id"], "expected": row["label"], "candidate": LABELS[int(candidates[i])],
         "confidence": float(confidence[i]), "prediction": LABELS[int(predicted[i])]}
        for i, row in enumerate(parts["test"])
    ])
    write_csv(report / "classification_report.csv", calibrated["per_class"])
    confusion_plot(report / "confusion_matrix.png", calibrated["confusion_matrix"],
                   "Held-out real commands | calibrated model",
                   max(max(r[k] for k in LABELS) for r in calibrated["confusion_matrix"]))
    negative = None
    if parts.get("negative_check"):
        neg_logits, neg_targets = infer(parts["negative_check"])
        neg_pred, _, _ = apply_threshold(neg_logits, calibration["temperature"], calibration["threshold"])
        negative = scores(neg_targets.numpy(), neg_pred)
    metrics = {"dataset": summary, "validation": trial["best"], "test_raw": raw,
               "test_calibrated": calibrated, "negative_check": negative,
               "calibration": calibration, "checkpoint_sha256": sha(checkpoint.read_bytes()),
               "epochs_executed": trial["epochs_executed"], "device": str(device)}
    write_json(training_dir / "summary.json", {**trial, "best_checkpoint": "model/best_model.pth"})
    write_json(report / "metrics.json", metrics)
    print(f"Held-out real commands: {calibrated['correct']}/{calibrated['count']} "
          f"({calibrated['accuracy']:.2%}), macro F1 {calibrated['macro_f1']:.2%}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.dataset, args.output)
