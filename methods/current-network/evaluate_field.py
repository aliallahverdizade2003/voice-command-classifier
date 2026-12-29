"""Evaluate V2, V3 and routed V3.1 on identical mono recordings and distances."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from dataset import LABELS, NEGATIVE, RATE, sha, write_csv, write_json
from field_audio import DISTANCES, load_bank, noise_clip, reference_speech, render, room
from finetune_pairs import read_split
from noise_benchmark import Predictor, TEMPORAL_OUTPUT, cases, evaluate, pcm16, rms, summarize
from retrain import DATASET, OUTPUT
from temporal_views import view_logits
from train_field import DEST, V3, FieldPredictor, contrast, prepared
from train_temporal import populate

TEST_SEED = 31001
NEAR_SNRS = (20, 12)
VERSIONS = ("v2", "v3", "v31")


def trials(data, commands, bank):
    rng = np.random.default_rng(TEST_SEED)
    for row in commands:
        x = data.audio[row["sample_id"]]
        yield dict(profile="clean", sample_id=row["sample_id"], expected=row["label"],
                   source="", start="", near_db=None, cm=None), pcm16(x)
        speech = reference_speech(x)
        scene = room(rng)
        for kind, sources in bank.items():
            for source in sources:
                name, start, noise = noise_clip(rng, [source], len(x) + RATE // 10)
                for snr in NEAR_SNRS:
                    for cm in DISTANCES:
                        meta = dict(profile=kind, sample_id=row["sample_id"], expected=row["label"],
                                    source=name, start=start, near_db=snr, cm=cm)
                        yield meta, render(speech, scene, cm, noise, snr)
    for kind, sources in bank.items():
        for name, audio in sources:
            for start in range(0, len(audio) - 3*RATE + 1, 3*RATE):
                x = audio[start:start + 3*RATE]
                if rms(x) > 1e-5:
                    x = x * (10**(-32/20) / rms(x))
                yield dict(profile=kind + "_only", sample_id=f"{name}_{start}", expected=NEGATIVE,
                           source=name, start=start, near_db=None, cm=None), pcm16(x)


@torch.inference_mode()
def score_batch(model, segments):
    mel = model.mel(segments)
    logits = view_logits(model.net, mel, model.offsets).mean(0)
    confidence, top = (logits / model.temperature).softmax(1).max(1)
    result = []
    for segment, value, index in zip(segments, confidence, top):
        label = LABELS[int(index)]
        if value < model.threshold or segment.abs().max() < .005:
            label = NEGATIVE
        result.append(label)
    return result


def compare(inputs, field, v3):
    results = []
    buffer = []

    def flush():
        segments = torch.stack([prepared(pcm) for _, pcm in buffer])
        clean = score_batch(field.clean, segments)
        old = score_batch(v3, segments)
        noisy = score_batch(field.noisy, segments)
        for i, (meta, pcm) in enumerate(buffer):
            level = contrast(pcm)
            use_clean = level >= field.cutoff
            row = dict(**meta, pcm_sha256=sha(pcm), contrast_db=level,
                       route="clean" if use_clean else "noisy",
                       v2=clean[i], v3=old[i], v31=clean[i] if use_clean else noisy[i],
                       noisy_branch=noisy[i])
            # Exercise the normal single-clip prediction path alongside batch scoring.
            if i == 0:
                for key, model in zip(VERSIONS, (field.clean, v3, field)):
                    direct = model.predict(pcm, RATE, microphone=True)["command"] or NEGATIVE
                    if direct != row[key]:
                        raise ValueError(f"Single-clip and batch results disagree: {meta}")
            results.append(row)
        buffer.clear()

    for item in inputs:
        buffer.append(item)
        if len(buffer) == 48:
            flush()
    if buffer:
        flush()
    return results


def statistics(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["profile"], row["near_db"], row["cm"])
        groups[key].append(row)
        if row["cm"]:
            groups["combined", None, row["cm"]].append(row)
            groups[row["profile"], None, None].append(row)
            groups["combined", None, None].append(row)
    report = []
    for (profile, near_db, cm), group in groups.items():
        metrics = dict(profile=profile, near_db=near_db, cm=cm, n=len(group),
                       clean_route=sum(r["route"] == "clean" for r in group))
        for key in (*VERSIONS, "noisy_branch"):
            correct = sum(r[key] == r["expected"] for r in group)
            wrong = sum(r[key] not in (NEGATIVE, r["expected"]) and r["expected"] != NEGATIVE for r in group)
            false = sum(r["expected"] == NEGATIVE and r[key] != NEGATIVE for r in group)
            metrics[key + "_correct"] = correct
            metrics[key + "_accuracy"] = correct / len(group)
            metrics[key + "_wrong"] = wrong
            metrics[key + "_rejected"] = len(group) - correct - wrong - false
            metrics[key + "_false_accepts"] = false
        report.append(metrics)
    return report


def plot(path, report):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, layout="constrained", figsize=(10, 7), sharex=True, sharey=True)
    for col, profile in enumerate(("hospital", "crowd")):
        for i, snr in enumerate(NEAR_SNRS):
            axis = axes[i, col]
            rows = [r for r in report if r["profile"] == profile and r["near_db"] == snr]
            for key, name, color in zip(VERSIONS, ("V2", "V3", "V3.1"), ("#546e88", "#cc7139", "#00766c")):
                axis.plot([r["cm"] for r in rows], [r[key+"_accuracy"] for r in rows],
                          marker="o", color=color, label=name, linewidth=2)
            axis.set(xticks=DISTANCES, ylim=(0, 1), title=f"{profile.title()}   /   {snr} dB at 20 cm")
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.grid(axis="y", alpha=.2)
            if not col:
                axis.set_ylabel("Correct commands")
            if i:
                axis.set_xlabel("Simulated distance (cm)")
    axes[0, 0].legend(loc="upper right", ncol=3, fontsize=8)
    fig.suptitle("Single microphone   |   112 commands × 2 field recordings per point")
    fig.savefig(path, dpi=155)
    plt.close(fig)


def run(root, output):
    if output.exists():
        raise FileExistsError("Choose a fresh --output directory.")
    torch.set_num_threads(2)
    field = FieldPredictor(root / "model")
    v3 = Predictor(V3)
    v2 = Predictor(TEMPORAL_OUTPUT)
    if (v2.checkpoint_hash, v2.settings_hash) != (field.clean.checkpoint_hash, field.clean.settings_hash):
        raise ValueError("Frozen weights or settings differ from V2")
    parts, lookup, data = read_split(OUTPUT, DATASET)
    commands, negatives = parts["test"], parts["negative_check"]
    populate(data, commands + negatives, DATASET, lookup, "ffmpeg")
    results = compare(trials(data, commands, load_bank("test")), field, v3)
    report = statistics(results)
    for row in report:
        if row["near_db"] is None:
            print(row["profile"], row["cm"], row["n"], [row[k+"_correct"] for k in VERSIONS], flush=True)
    torch.set_num_threads(1)
    old_hash, old_predictions = evaluate(field, cases(data, commands, negatives))
    old_summary, _ = summarize(old_predictions)
    for model_dir in (TEMPORAL_OUTPUT, V3):
        path = model_dir.parent / "noise_benchmark/metrics.json"
        if json.loads(path.read_text(encoding="utf-8"))["inputs_sha256"] != old_hash:
            raise ValueError("The historical benchmark inputs changed.")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "evaluation"
        write_csv(staging / "predictions.csv", results)
        write_csv(staging / "summary.csv", report)
        write_csv(staging / "historical_predictions.csv", old_predictions)
        write_csv(staging / "historical_summary.csv", old_summary)
        write_json(staging / "metrics.json", dict(
            seed=TEST_SEED, distances_cm=DISTANCES, direct_snr_at_20cm=NEAR_SNRS,
            model_sha256={k: m.checkpoint_hash for k, m in zip(VERSIONS, (v2, v3, field.noisy))},
            settings_sha256={k: m.settings_hash for k, m in zip(VERSIONS, (v2, v3, field.noisy))},
            contrast_db=field.cutoff,
            historical_inputs_sha256=old_hash, field_trials=len(results), summary=report))
        plot(staging / "comparison.png", report)
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEST)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output or args.root / "evaluation")
