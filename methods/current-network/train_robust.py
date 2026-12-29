"""Fine-tune the temporal V2 checkpoint with single-channel waveform interference."""
import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

from dataset import LABELS, NEGATIVE, SEED, sha, waveform, write_csv, write_json
from evaluation import load_model, select_threshold
from finetune_pairs import read_split
from finetune_temporal import THRESHOLD, augment, infer, objective, targets
from network import fixed_waveform, mel_transform
from noise_benchmark import TEMPORAL_OUTPUT, active_rms, background, pcm16
from retrain import DATASET, OUTPUT, ROOT
from train_temporal import populate
from training import seed_all

SOURCE = TEMPORAL_OUTPUT / "best_model.pth"
OFFSETS = (0, -5, 5)
NEG_INDEX = LABELS.index(NEGATIVE)


def split_sources(parts):
    # These 16 initial negatives were available to V2. Never borrow negative_check.
    negatives = sorted((r for r in parts["train"] if r["label"] == NEGATIVE),
                       key=lambda r: sha(r["sample_id"].encode()))
    holdout = negatives[:16]
    train = [r for r in parts["train"] if r not in holdout]
    return train, negatives[16:], holdout


def noise_bank(data, rows):
    bank = []
    for row in rows:
        x = data.audio[row["sample_id"]]
        bank.append(x / active_rms(x))
    return bank


def segment(x):
    return fixed_waveform(torch.from_numpy(waveform(pcm16(x))), "energy")


def corrupt(x, bank, rng, epoch):
    """Sample gain, sparse reflections and background before the app's energy crop."""
    if rng.random() < .25:
        return segment(x)
    if rng.random() < .4:
        reflected = x.copy()
        for delay in rng.integers(160, 1600, size=3):
            reflected[delay:] += rng.uniform(-.28, .28) * x[:-delay]
        x = reflected
    profile = rng.choice(["mix4", "single", "colored"], p=[.55, .25, .20])
    noise = background(rng, bank, len(x), profile)
    snr = rng.uniform(max(0, 10 - epoch), 24)
    mixture = x + noise * active_rms(x) * 10 ** (-snr / 20)
    return segment(mixture * 10 ** (rng.uniform(-14, 3) / 20))


def validation_set(data, rows, reserved, mel):
    bank = noise_bank(data, reserved)
    rng = np.random.default_rng(SEED + 1)
    groups = []
    for profile, snr in (("clean", None), ("mix4", 10), ("single", 5), ("colored", 10)):
        clips = []
        for row in rows:
            x = data.audio[row["sample_id"]]
            if snr is not None:
                x = x + background(rng, bank, len(x), profile) * active_rms(x) * 10 ** (-snr / 20)
            clips.append(segment(x))
        groups.append((profile, torch.stack(clips), targets(rows)))
    negative = [segment(data.audio[row["sample_id"]]) for row in reserved]
    for _ in range(48):
        noise = background(rng, bank, 48000, "mix4")
        negative.append(segment(noise * 10 ** (rng.uniform(-35, -20) / 20)))
    groups.append(("negative", torch.stack(negative), torch.full((len(negative),), NEG_INDEX)))
    return [(name, mel(audio), labels) for name, audio, labels in groups]


@torch.no_grad()
def validate(net, groups, epoch):
    net.eval()
    logits = [infer(net, x, OFFSETS).mean(0) for _, x, _ in groups]
    truth = torch.cat([y for _, _, y in groups])
    temperature = select_threshold(torch.cat(logits), truth)["temperature"]
    record = dict(epoch=epoch, temperature=temperature)
    score = 0
    for (name, _, y), output in zip(groups, logits):
        confidence, pred = (output / temperature).softmax(1).max(1)
        pred[confidence < THRESHOLD] = NEG_INDEX
        correct = int((pred == y).sum())
        wrong = int(((pred != y) & (pred != NEG_INDEX)).sum())
        record[name + "_correct"] = correct
        record[name + "_wrong"] = wrong
        score += (2 if name == "clean" else 1) * (correct - 2 * wrong)
    record["score"] = score
    return record


def train(net, config, data, rows, bank, validation, mel):
    rng = np.random.default_rng(SEED)
    audio = [data.audio[row["sample_id"]] for row in rows]
    labels = targets(rows)
    indices = list(range(len(rows)))
    indices.extend(i for i, row in enumerate(rows) if row["series"] == "real")
    indices.extend([i for i, row in enumerate(rows) if row["label"] == NEGATIVE] * 3)
    # Anchor noisy predictions to confident correct clean predictions from the frozen V2.
    with torch.no_grad():
        clean = torch.stack([segment(x) for x in audio])
        teacher = torch.cat([net(mel(batch)) for batch in clean.split(config.batch_size)]).softmax(1)
        good = (teacher.argmax(1) == labels) & (teacher.amax(1) >= .7)
    opt = torch.optim.AdamW(net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, config.epochs, eta_min=.00004)
    ema = deepcopy(net).eval()
    history = []
    best = None
    for epoch in range(1, config.epochs + 1):
        net.train()
        order = rng.permutation(indices)
        total = 0.
        for start in range(0, len(order), config.batch_size):
            ids = order[start:start + config.batch_size]
            inputs = torch.stack([corrupt(audio[i], bank, rng, epoch) for i in ids])
            features = mel(inputs)
            if rng.random() < .35:
                features = augment(features)
            logits = net(features)
            consistency = F.kl_div(logits.log_softmax(1), teacher[ids], reduction="none").sum(1)
            loss = objective(logits, labels[ids]) + .2 * (consistency * good[ids]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), config.clip_gradient, error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(ids)
            with torch.no_grad():
                for dst, src in zip(ema.state_dict().values(), net.state_dict().values()):
                    if dst.is_floating_point():
                        dst.lerp_(src, .06)
                    else:
                        dst.copy_(src)
        schedule.step()
        record = validate(ema, validation, epoch)
        record["train_loss"] = total / len(order)
        history.append(record)
        print(record, flush=True)
        if best is None or record["score"] > best["score"]:
            best = record
            weights = deepcopy(ema.state_dict())
    return history, best, weights


def run(output):
    if output.exists():
        raise FileExistsError("Choose a fresh --output directory.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required.")
    torch.set_num_threads(3)
    seed_all()
    parts, lookup, data = read_split(OUTPUT, DATASET)
    train_rows, noise_rows, reserved = split_sources(parts)
    print("Loading training and validation audio", flush=True)
    populate(data, parts["train"] + parts["validation"], DATASET, lookup, ffmpeg)
    net, old_config = load_model(SOURCE, "cpu")
    config = replace(old_config, name="temporal_robust_v3", epochs=16, learning_rate=.00055,
                     augmentation="waveform_interference", balance="double_real_quadruple_negative")
    mel = mel_transform(config)
    validation = validation_set(data, parts["validation"], reserved, mel)
    history, best, weights = train(net, config, data, train_rows, noise_bank(data, noise_rows), validation, mel)
    provenance = dict(seed=SEED, source_checkpoint_sha256=sha(SOURCE.read_bytes()),
                      manifest_sha256=data.manifest_hash, train_count=len(train_rows),
                      reserved_negative_ids=[row["sample_id"] for row in reserved],
                      validation_counts={name: len(y) for name, _, y in validation},
                      criterion="Sum(correct - 2 * wrong accepts), double weight on clean.",
                      selected=best)
    state = torch.load(SOURCE, map_location="cpu", weights_only=True)
    state.update(model_state_dict=weights, config=asdict(config), epoch=best["epoch"],
                 signature=sha(json.dumps(provenance, sort_keys=True).encode()))
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "v3"
        model = staging / "model"
        model.mkdir(parents=True)
        torch.save(state, model / "best_model.pth")
        write_json(model / "best_config.json", dict(
            architecture_and_training=asdict(config), best_epoch=best["epoch"], mel_offsets=OFFSETS,
            calibration=dict(threshold=THRESHOLD, temperature=best["temperature"])))
        write_json(staging / "training/selection.json", provenance)
        write_csv(staging / "training/history.csv", history)
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/temporal_commands_v3")
    run(parser.parse_args().output)
