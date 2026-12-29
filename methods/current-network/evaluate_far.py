"""Compare V3.2 against the recorded V3.1 decision on every identical field trial."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import tempfile

import torch

from dataset import NEGATIVE, RATE, sha, write_csv, write_json
from evaluate_field import DISTANCES, NEAR_SNRS, trials
from far_field import DEST, FarPredictor
from field_audio import load_bank
from finetune_pairs import read_split
from retrain import DATASET, OUTPUT
from train_field import DEST as V31
from train_temporal import populate

REFERENCE = V31 / "evaluation/predictions.csv"


def compare(model, inputs, reference):
    results = []
    for (meta, pcm), old in zip(inputs, reference, strict=True):
        if sha(pcm) != old["pcm_sha256"] or any(
                ("" if value is None else str(value)) != old[key] for key, value in meta.items()):
            raise ValueError(f"V3.1 benchmark mismatch: {meta}")
        decision = model.predict(pcm, RATE, microphone=True)
        if decision["route"] != "far" and (decision["command"] or NEGATIVE) != old["v31"]:
            raise ValueError(f"Unchanged branch disagrees with V3.1: {meta}")
        results.append(dict(**meta, pcm_sha256=old["pcm_sha256"], route=decision["route"],
                            v31=old["v31"], v32=decision["command"] or NEGATIVE,
                            candidate=decision["candidate"], confidence=decision["confidence"],
                            reason=decision["reason"]))
        if len(results) % 500 == 0:
            print(f"Compared {len(results)} matched clips", flush=True)
    return results


def statistics(results):
    groups = defaultdict(list)
    for row in results:
        cm, snr = row["cm"], row["near_db"]
        if cm is None:
            groups[row["profile"], None, None].append(row)
            continue
        profiles = ["combined", row["profile"]]
        if row["source"] == "527438":
            profiles.append("emergency")
        for profile in profiles:
            for level in (snr, None):
                for distance in (cm, None):
                    groups[profile, level, distance].append(row)
            if cm >= 60 and snr == 12:
                groups[profile, 12, "60-100"].append(row)
    summary = []
    for (profile, snr, cm), rows in groups.items():
        stats = dict(profile=profile, near_db=snr, cm=cm, n=len(rows),
                     far_route=sum(r["route"] == "far" for r in rows))
        for key in ("v31", "v32"):
            hits = sum(r[key] == r["expected"] for r in rows)
            false = sum(r[key] != NEGATIVE and r["expected"] == NEGATIVE for r in rows)
            wrong = sum(r[key] not in (NEGATIVE, r["expected"]) for r in rows) - false
            stats[key + "_correct"] = hits
            stats[key + "_accuracy"] = hits / len(rows)
            stats[key + "_wrong"] = wrong
            stats[key + "_rejected"] = len(rows) - hits - wrong - false
            stats[key + "_false_accepts"] = false
        stats["gained"] = sum(r["v31"] != r["expected"] == r["v32"] for r in rows)
        stats["lost"] = sum(r["v31"] == r["expected"] != r["v32"] for r in rows)
        summary.append(stats)
    return summary


def plot(path, summary, conservative=None):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, layout="constrained")
    for axis, key, title in zip(axes, ("combined", "hospital", "crowd"),
                                 ("All four backgrounds", "Hospital", "Crowd")):
        selected = [r for r in summary if r["profile"] == key and r["near_db"] == 12 and r["cm"] in DISTANCES]
        axis.axvspan(60, 100, color="#e2f5ee", zorder=0)
        for version, label, color in (("v31", "V3.1", "#526480"), ("v32", "V3.2 at 0.70", "#00836c")):
            axis.plot([r["cm"] for r in selected], [r[version+"_accuracy"] for r in selected],
                      color=color, marker="o", linewidth=2.3, label=label)
        if conservative:
            points = [r for r in conservative["summary"]
                      if r["profile"] == key and r["near_db"] == 12 and r["cm"] in DISTANCES]
            axis.plot([r["cm"] for r in points], [r["v32_accuracy"] for r in points],
                      color="#bb5e1c", marker="s", linestyle="--", linewidth=1.8,
                      label=f'V3.2 at {conservative["threshold"]:.2f}')
        axis.set(xticks=DISTANCES, ylim=(0, 1), xlabel="Simulated distance (cm)", title=title)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Correct commands")
    axes[0].legend(frameon=False, loc="lower left", fontsize=8)
    fig.suptitle("High interference   |   Direct SNR of 12 dB at 20 cm   |   Target range shaded")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(root, output):
    if output.exists():
        raise FileExistsError("Choose a fresh --output directory.")
    torch.set_num_threads(1)
    model = FarPredictor(root / "model")
    parts, lookup, data = read_split(OUTPUT, DATASET)
    populate(data, parts["test"], DATASET, lookup, "ffmpeg")
    inputs = trials(data, parts["test"], load_bank("test"))
    with REFERENCE.open(encoding="utf-8-sig", newline="") as src:
        results = compare(model, inputs, csv.DictReader(src))
    summary = statistics(results)
    for row in summary:
        if row["cm"] == "60-100" or (row["cm"] is None and row["near_db"] is None):
            print(row, flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "evaluation"
        write_csv(staging / "predictions.csv", results)
        write_csv(staging / "summary.csv", summary)
        write_json(staging / "metrics.json", dict(
            reference_sha256=sha(REFERENCE.read_bytes()), trials=len(results), distances_cm=DISTANCES,
            near_snr=NEAR_SNRS, cutoff_db=model.cutoff, summary=summary))
        plot(staging / "comparison.png", summary)
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEST)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output or args.root / "evaluation")
