"""Replay a fixed, single-microphone noise benchmark with a temporal model."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from scipy import signal
import torch

from classifiers import TEMPORAL_ARCH
from dataset import LABELS, NEGATIVE, RATE, sha, write_csv, write_json
from evaluation import scores
from finetune_pairs import pair_results, read_split
from retrain import DATASET, OUTPUT, ROOT
from train_temporal import populate

sys.path.insert(0, str(ROOT / "app"))
from local_app import Predictor, TEMPORAL_OUTPUT

SEEDS = (2026, 2027, 2028)
SNR_DB = (20, 10, 5, 0, -5)
PROFILES = ("mix4", "single", "colored")


def rms(x):
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))


def active_rms(x):
    """20 ms frames within 20 dB of the strongest frame, before adding noise."""
    frame = RATE // 50
    frames = np.pad(x, (0, -len(x) % frame)).reshape(-1, frame)
    energy = np.mean(np.square(frames), axis=1)
    if energy.max() == 0:
        raise ValueError("A silent source cannot define an SNR.")
    return float(np.sqrt(energy[energy > .01 * energy.max()].mean()))


def background(rng, bank, length, profile):
    if profile == "colored":
        noise = signal.lfilter([1.], [1., -.93], rng.standard_normal(length))
    else:
        count = {"single": 1, "mix4": 4}[profile]
        noise = np.zeros(length)
        for index in rng.choice(len(bank), count, replace=False):
            source = bank[index]
            shifted = np.roll(source, rng.integers(len(source)))
            noise += np.resize(shifted, length)
    level = rms(noise)
    if not level:
        raise ValueError("Silent noise segment.")
    return noise / level


def pcm16(x):
    # Attenuate the whole mixture only when necessary. Preserve the target ratio.
    if np.max(np.abs(x)) > 1:
        x = x / np.max(np.abs(x)) * .99
    return np.rint(x * 32768).clip(-32768, 32767).astype("<i2").tobytes()


def cases(data, commands, negatives):
    """Keep the same interferers across SNR levels and across model runs."""
    bank = []
    for row in negatives:
        x = data.audio[row["sample_id"]].astype(np.float64)
        bank.append(x / active_rms(x))
        yield "negative", None, None, row, pcm16(x)
    for row in commands:
        x = data.audio[row["sample_id"]].astype(np.float64)
        yield "clean", None, None, row, pcm16(x)
        yield "gain_-14dB", None, None, row, pcm16(x * 10 ** (-14 / 20))
    for profile in PROFILES:
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            for row in commands:
                x = data.audio[row["sample_id"]].astype(np.float64)
                noise = background(rng, bank, len(x), profile) * active_rms(x)
                for snr in SNR_DB:
                    yield profile, snr, seed, row, pcm16(x + noise * 10 ** (-snr / 20))
            # Assess false activation separately, on three seconds of just the interferer.
            for row in negatives:
                noise = background(rng, bank, 3 * RATE, profile)
                level = rms(data.audio[row["sample_id"]])
                yield profile + "_only", None, seed, row, pcm16(noise * level)


def evaluate(model, inputs):
    digest = hashlib.sha256()
    rows = []
    for profile, snr, seed, item, pcm in inputs:
        key = (profile, snr, seed, item["sample_id"], item["label"])
        digest.update(json.dumps(key).encode())
        digest.update(hashlib.sha256(pcm).digest())
        pred = model.predict(pcm, RATE, microphone=True)
        rows.append(dict(profile=profile, snr_db=snr, seed=seed, sample_id=item["sample_id"],
                         expected=item["label"], prediction=pred["command"] or NEGATIVE,
                         candidate=pred["candidate"], confidence=pred["confidence"],
                         reason=pred["reason"]))
        if len(rows) % 500 == 0:
            print(f"Scored {len(rows)} clips", flush=True)
    return digest.hexdigest(), rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["profile"], row["snr_db"]].append(row)
    summary, matrices = [], []
    for (profile, snr), group in groups.items():
        truth = np.array([LABELS.index(row["expected"]) for row in group])
        predicted = np.array([LABELS.index(row["prediction"]) for row in group])
        metrics = scores(truth, predicted)
        pair_swaps = sum(p["first_as_second"] + p["second_as_first"] for p in pair_results(metrics))
        summary.append(dict(profile=profile, snr_db=snr, trials=len(group),
                            correct=metrics["correct"], accuracy=metrics["accuracy"],
                            wrong_commands=metrics["wrong_accepted_commands"],
                            rejected_commands=metrics["rejected_commands"], pair_swaps=pair_swaps,
                            false_accepts=sum(row["expected"] == NEGATIVE and row["prediction"] != NEGATIVE
                                              for row in group),
                            false_accept_rate=metrics["false_acceptance_rate"]))
        for row in metrics["confusion_matrix"]:
            matrices.append(dict(profile=profile, snr_db=snr, **row))
    return summary, matrices


def add_deltas(summary, digest, previous):
    if digest != previous["inputs_sha256"]:
        raise ValueError("The reference used different audio or labels.")
    for row, base in zip(summary, previous["conditions"], strict=True):
        if (row["profile"], row["snr_db"]) != (base["profile"], base["snr_db"]):
            raise ValueError("Reference conditions differ.")
        for key in ("correct", "wrong_commands", "rejected_commands", "false_accepts"):
            row["delta_" + key] = row[key] - base[key]


def comparison_plot(path, previous, current):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey="row", layout="constrained")
    titles = ("Four recordings", "Single recording", "Colored noise")
    for column, (profile, title) in enumerate(zip(PROFILES, titles)):
        axes[0, column].set_title(title)
        for result, color in ((previous, "#516786"), (current, "#008365")):
            rows = [r for r in result["conditions"] if r["profile"] == profile]
            snrs = [r["snr_db"] for r in rows]
            for axis, key in zip(axes[:, column], ("correct", "wrong_commands")):
                axis.plot(snrs, [r[key] / r["trials"] for r in rows], marker="o",
                          color=color, label=result["model"], linewidth=2)
                axis.yaxis.set_major_formatter(PercentFormatter(1))
                axis.set_xticks(snrs)
                axis.grid(axis="y", alpha=.2)
        axes[1, column].set_xlabel("SNR (dB)")
    axes[0, 0].set_ylabel("Correct commands")
    axes[0, 0].set_ylim(0, 1)
    axes[1, 0].set_ylabel("Wrong commands accepted")
    axes[1, 0].set_ylim(bottom=0)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Single microphone  |  112 commands × 3 mixes per condition")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(model_dir, output, reference=None):
    if output.exists():
        raise FileExistsError(f"Choose a fresh --output directory: {output}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required for the negative MP3 recordings.")
    torch.set_num_threads(1)
    model = Predictor(model_dir)
    if model.architecture != TEMPORAL_ARCH:
        raise ValueError("Expected a temporal command model.")
    parts, lookup, data = read_split(OUTPUT, DATASET)
    commands, negatives = parts["test"], parts["negative_check"]
    populate(data, commands + negatives, DATASET, lookup, ffmpeg)
    digest, rows = evaluate(model, cases(data, commands, negatives))
    summary, matrices = summarize(rows)
    previous = None
    if reference:
        previous = json.loads((reference / "metrics.json").read_text(encoding="utf-8"))
        add_deltas(summary, digest, previous)
    result = dict(inputs_sha256=digest, model=model.config.name, checkpoint_sha256=model.checkpoint_hash,
                  reference_sha256=previous["checkpoint_sha256"] if reference else None,
                  temperature=model.temperature, threshold=model.threshold, mel_offsets=model.offsets,
                  seeds=SEEDS, sample_rate=RATE, microphone=True, command_files=len(commands),
                  negative_files=len(negatives), conditions=summary)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "evaluation"
        write_json(staging / "metrics.json", result)
        write_csv(staging / "summary.csv", summary)
        write_csv(staging / "predictions.csv", rows)
        write_csv(staging / "confusion.csv", matrices)
        if reference:
            comparison_plot(staging / "comparison.png", previous, result)
        staging.rename(output)
    for row in summary:
        print(row["profile"], row["snr_db"], f'{row["correct"]}/{row["trials"]}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=TEMPORAL_OUTPUT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Prior benchmark directory for paired deltas")
    args = parser.parse_args()
    run(args.model, args.output, args.reference)
