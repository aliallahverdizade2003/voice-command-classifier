"""Freeze validation decisions, score the holdout, and predict new files."""
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, f1_score
import torch
from torch.nn import functional as F

from dataset import LABELS, NEGATIVE, RATE, sha, waveform, write_csv, write_json
from network import Experiment, fixed_waveform, mel_transform
from classifiers import LEGACY_ARCH, create_model
from training import logits_for, make_loader, model_device, validation_rank


NEG_INDEX = LABELS.index(NEGATIVE)
CANDIDATE_COVERAGE = .90


def load_model(path, device=None):
    device = device or model_device()
    checkpoint = torch.load(path, weights_only=True, map_location=device)
    if checkpoint.get("class_names") != list(LABELS):
        raise ValueError("The checkpoint class order differs from this dataset.")
    config = Experiment(**checkpoint["config"])
    model = create_model(config, checkpoint.get("architecture", LEGACY_ARCH)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval(), config


def scores(truth, predicted):
    labels = list(range(len(LABELS)))
    matrix = confusion_matrix(truth, predicted, labels=labels)
    support = matrix.sum(1)
    observed = np.flatnonzero(support)
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, labels=labels, average=None, zero_division=0,
    )
    per_class = [
        {"class_name": name, "support": int(support[i]),
         "correct": int(matrix[i, i]),
         "accuracy_one_vs_rest": float((matrix.sum() - support[i] - matrix[:, i].sum() + 2 * matrix[i, i]) / len(truth))
         if support[i] else None,
         "precision": float(precision[i]) if support[i] else None,
         "recall": float(recall[i]) if support[i] else None,
         "f1": float(f1[i]) if support[i] else None}
        for i, name in enumerate(LABELS)
    ]
    accepted = predicted != NEG_INDEX
    command = truth != NEG_INDEX
    right = predicted == truth
    return {
        "count": len(truth), "correct": int(right.sum()), "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(recall[observed].mean()), "macro_precision": float(precision[observed].mean()),
        "macro_recall": float(recall[observed].mean()), "macro_f1": float(f1[observed].mean()),
        "weighted_f1": float(f1_score(truth, predicted, average="weighted", zero_division=0)),
        "positive": int(command.sum()), "negative": int((~command).sum()),
        "rejected_commands": int((command & ~accepted).sum()),
        "wrong_accepted_commands": int((command & accepted & ~right).sum()),
        "coverage": float(accepted.mean()),
        "accuracy_at_coverage": float(right[accepted].mean()) if accepted.any() else None,
        "false_acceptance_rate": float(accepted[~command].mean()) if (~command).any() else None,
        "per_class": per_class,
        "confusion_matrix": [{"expected": name, **{c: int(matrix[i, j]) for j, c in enumerate(LABELS)}}
                             for i, name in enumerate(LABELS)],
    }


def apply_threshold(logits, temperature, threshold):
    values, labels = (logits / temperature).softmax(1).max(dim=1)
    decision = labels.clone()
    decision[values < threshold] = NEG_INDEX
    return decision.numpy(), values.numpy(), labels.numpy()


def select_threshold(logits, targets):
    """Fit temperature and a rejection rule on validation only."""
    truth = targets.numpy()

    def nll(log_temperature):
        return float(F.cross_entropy(logits / np.exp(log_temperature), targets))

    res = minimize_scalar(nll, bounds=(-2.3, 2.3), method="bounded")
    temperature = float(np.exp(res.x)) if res.success else 1.
    outcomes = []
    for threshold in (0., .3, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9, .93, .95, .97, .99):
        predictions, _, _ = apply_threshold(logits, temperature, threshold)
        accepted = predictions != NEG_INDEX
        if accepted.any():
            outcomes.append({"threshold": threshold, "coverage": float(accepted.mean()),
                             "accuracy_at_coverage": float((predictions[accepted] == truth[accepted]).mean()),
                             "wrong_accepted": int((accepted & (predictions != truth)).sum())})
    eligible = [r for r in outcomes if r["coverage"] >= CANDIDATE_COVERAGE]
    chosen = max(eligible, key=lambda r: (r["accuracy_at_coverage"], r["coverage"], -r["threshold"]),
                 default={"threshold": 0.})
    return {"temperature": temperature, **chosen, "validation_minimum_coverage": CANDIDATE_COVERAGE,
            "grid": outcomes}


def _checkpoint_hash(experiment):
    return sha(Path(experiment["best_checkpoint"]).read_bytes())


def complete_study(data, splits, results, output_dir):
    """Commit selections before opening any held-out audio for scoring."""
    winner = max(results, key=validation_rank)
    winners_name = winner["config"]["name"]
    device = model_device()
    test_hash = sha(json.dumps(splits["test"], sort_keys=True).encode())
    identity = {"winner": winners_name, "test_split_sha256": test_hash,
                "checkpoints": {e["config"]["name"]: _checkpoint_hash(e) for e in results}}
    lock = output_dir / "test_lock.json"
    if lock.is_file():
        prior = json.loads(lock.read_text())
        if any(prior["frozen"].get(key) != value for key, value in identity.items()):
            raise RuntimeError("Held-out evaluation is frozen. A new experiment needs a new independent test.")
        if prior["state"] == "complete":
            return json.loads((output_dir / "metrics.json").read_text())
    model, config = load_model(winner["best_checkpoint"], device)
    val_logits, val_targets = logits_for(model, make_loader(data, splits["validation"], config), device)
    calibration = select_threshold(val_logits, val_targets)
    frozen = {**identity, "temperature": calibration["temperature"], "threshold": calibration["threshold"]}
    if lock.is_file() and prior["frozen"] != frozen:
        raise RuntimeError("Calibration changed after held-out evaluation began.")
    write_json(lock, {"frozen": frozen, "state": "running"})
    write_json(output_dir / "best_config.json", {"architecture_and_training": winner["config"],
               "best_epoch": winner["best"]["epoch"], "calibration": calibration,
               "selected_by": "Validation macro F1, balanced accuracy, accuracy, parameter count."})
    shutil.copyfile(winner["best_checkpoint"], output_dir / "best_model.pth")
    baseline = next(e for e in results if e["config"]["name"] == "baseline")
    shutil.copyfile(baseline["best_checkpoint"], output_dir / "baseline_model.pth")
    per_experiment = []
    full = {}
    for trial in results:
        name = trial["config"]["name"]
        record_dir = output_dir / "experiments" / name
        saved_test = record_dir / "test_metrics.json"
        if saved_test.is_file():
            observed = json.loads(saved_test.read_text())
        else:
            model, current = load_model(trial["best_checkpoint"], device)
            logits, targets = logits_for(model, make_loader(data, splits["test"], current), device)
            raw_model = logits.argmax(1).numpy()
            raw_result = scores(targets.numpy(), raw_model)
            observed = {"raw": raw_result}
            if name == winners_name:
                pred, confidence, raw = apply_threshold(logits, calibration["temperature"], calibration["threshold"])
                observed["calibrated"] = scores(targets.numpy(), pred)
                write_csv(output_dir / "predictions.csv", [
                    {"sample_id": row["sample_id"], "expected": row["label"],
                     "candidate": LABELS[int(raw[i])], "confidence": float(confidence[i]),
                     "prediction": LABELS[int(pred[i])],
                     "uncertain": pred[i] == NEG_INDEX}
                    for i, row in enumerate(splits["test"])
                ])
            write_json(saved_test, observed)
        full[name] = observed
        m = observed["raw"]
        per_experiment.append({
            "experiment": name, "feature": trial["config"]["feature"], "augmentation": trial["config"]["augmentation"],
            "crop": trial["config"]["crop"], "parameters": trial["parameter_count"],
            "best_epoch": trial["best"]["epoch"],
            "validation_accuracy": trial["best"]["validation_accuracy"],
            "validation_macro_f1": trial["best"]["validation_macro_f1"],
            "test_accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
            "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
            "wrong_command": m["wrong_accepted_commands"], "rejected_commands": m["rejected_commands"],
            "training_seconds": trial["training_seconds"],
        })
        print(f"Frozen test | {name}: {m['correct']}/{m['count']} ({m['accuracy']:.2%})", flush=True)

    write_csv(output_dir / "experiment_results.csv", per_experiment)
    base_metrics = full["baseline"]["raw"]
    final_metrics = full[winners_name]["raw"]
    write_csv(output_dir / "classification_report.csv", final_metrics["per_class"])
    summary = {"protocol": "Session-disjoint CNN split of the historical archive, explicitly authorized.",
               "source_manifest_sha256": data.manifest_hash, "winner": winners_name,
               "validation": winner["best"], "baseline": base_metrics, "selected": final_metrics,
               "selected_calibrated": full[winners_name]["calibrated"],
               "split": {name: len(rows) for name, rows in splits.items()},
               "all_test_results": full, "comparison": per_experiment}
    write_json(output_dir / "metrics.json", summary)
    write_json(lock, {"frozen": frozen, "state": "complete"})
    return summary


@torch.inference_mode()
def predict_audio(file, output_dir=None):
    """Predict an audio file and report uncertainty using the frozen validation policy."""
    root = Path(output_dir or "outputs/current_network_v1")
    checkpoint = root / "best_model.pth"
    settings = json.loads((root / "best_config.json").read_text())
    policy = settings["calibration"]
    device = model_device()
    model, config = load_model(checkpoint, device)
    decoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(file), "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
        capture_output=True, check=True,
    ).stdout
    if not decoded:
        raise ValueError("The input file contains no audio.")
    x = waveform(decoded)
    if np.max(np.abs(x)) < .005:
        return {"command": None, "confidence": None, "uncertain": True, "reason": "near-silent audio"}
    sample = fixed_waveform(torch.from_numpy(x), config.crop)
    mel = mel_transform(config)(sample)[None].to(device)
    if "mel_offsets" in settings:
        from temporal_views import view_logits
        logits = view_logits(model, mel, settings["mel_offsets"]).mean(0)
    else:
        logits = model(mel)
    result, confidence, candidate = apply_threshold(logits.cpu(), policy["temperature"], policy["threshold"])
    rejected = int(result[0]) == NEG_INDEX
    return {"command": None if rejected else LABELS[int(result[0])],
            "candidate": LABELS[int(candidate[0])], "confidence": float(confidence[0]), "uncertain": rejected}
