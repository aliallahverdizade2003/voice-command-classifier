"""Entry point used by the notebook and local runs."""
import argparse
import csv
from dataclasses import replace
from importlib.metadata import version
import platform
from pathlib import Path

import torch

from dataset import audit_archive, locate_archive, prepare_study, write_csv, write_json
from evaluation import complete_study, predict_audio
from plots import plot_audit, study_plots
from similarity import review_similar_waveforms
from network import Experiment
from training import PROFILES, combination, train_experiment, validation_rank


def run(dataset_zip=None, study_dir=None, output_dir=None, allow_repartition=False, audit_only=False, force=False):
    archive = Path(dataset_zip).resolve() if dataset_zip else locate_archive()
    destination = Path(output_dir or "outputs/current_network_v1").resolve()
    study = Path(study_dir or archive.parent / "current_network_v1").resolve()
    torch.set_num_threads(2 if torch.cuda.is_available() else 1)
    write_json(destination / "environment.json", {
        "python": platform.python_version(),
        "torch": version("torch"), "torchaudio": version("torchaudio"),
        "numpy": version("numpy"), "scipy": version("scipy"),
        "scikit-learn": version("scikit-learn"),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch_threads": torch.get_num_threads(),
    })
    data = audit_archive(archive, destination)
    near_duplicates = review_similar_waveforms(data, destination)
    plot_audit(destination, data.summary)
    print(f"Audited {data.summary['audited_wav']} WAVs. Device: "
          f"{'CUDA' if torch.cuda.is_available() else 'CPU'}", flush=True)
    if audit_only:
        return data.summary
    if force and (destination / "test_lock.json").exists():
        raise RuntimeError("The test protocol is already frozen. Use saved checkpoints for replay.")
    parts = prepare_study(data, study, destination, allow_repartition=allow_repartition)
    owner = {r["sample_id"]: name for name, records in parts.items() for r in records}
    if any(owner[pair["first"]] != owner[pair["second"]] for pair in near_duplicates["flagged_pairs"]):
        raise ValueError("A near-duplicate candidate crosses a split boundary. Inspect before training.")
    results = [train_experiment(profile, data, parts, destination, force=force) for profile in PROFILES]
    combined, chosen = combination(results)
    write_json(destination / "combined_selection.json", chosen)
    results.append(train_experiment(combined, data, parts, destination, force=force))
    previous = max(results, key=validation_rank)
    polish = replace(Experiment(**previous["config"]), name="validation_selected_finetune",
                     learning_rate=.00065, smoothing=.015, epochs=10, early_stop=4)
    write_json(destination / "finetune_selection.json", {
        "source": previous["config"]["name"], "criterion": "Validation only",
        "initial_validation_macro_f1": previous["best"]["validation_macro_f1"],
    })
    results.append(train_experiment(polish, data, parts, destination, force=force,
                                    warm_start=previous["best_checkpoint"]))

    history = []
    for trial in results:
        name = trial["config"]["name"]
        with (destination / "experiments" / name / "history.csv").open(newline="", encoding="utf-8") as file:
            history.extend(csv.DictReader(file))
    write_csv(destination / "training_history.csv", history)
    final = complete_study(data, parts, results, destination)
    study_plots(destination, final)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-zip")
    parser.add_argument("--study-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--allow-repartition-historical-test", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run(args.dataset_zip, args.study_dir, args.output_dir, args.allow_repartition_historical_test,
        args.audit_only, args.force)
