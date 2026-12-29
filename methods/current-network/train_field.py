"""Temporal V3.1: specialize a noisy path and retain frozen V2 for clean recordings."""
import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from dataset import NEGATIVE, RATE, SEED, sha, waveform, write_csv, write_json
from evaluation import load_model
from field_audio import DISTANCES, FIELD, load_bank, noise_clip, reference_speech, render, room
from finetune_pairs import read_split
from finetune_temporal import augment, infer, objective, targets
from field_runtime import FieldPredictor, contrast
from local_app import clean_microphone
from network import fixed_waveform, mel_transform
from noise_benchmark import TEMPORAL_OUTPUT, pcm16
from retrain import DATASET, OUTPUT, ROOT
from train_robust import NEG_INDEX, OFFSETS, split_sources
from train_temporal import populate
from training import seed_all

V3 = ROOT / "outputs/temporal_commands_v3/model"
DEST = ROOT / "outputs/temporal_commands_v3_1"
CONTRAST_DB = 18.


def prepared(pcm):
    x = clean_microphone(torch.from_numpy(waveform(pcm)))
    return fixed_waveform(x, "energy")


def draw(rng, bank, x, cm, snr, kind):
    _, _, noise = noise_clip(rng, bank[kind], len(x) + RATE // 10)
    return render(reference_speech(x, rng.uniform(-30, -17)), room(rng), cm, noise, snr)


def training_set(data, rows, mel):
    bank = load_bank("train")
    rng = np.random.default_rng(SEED)
    features, labels = [], []
    for repeat in range(3):
        subset = [r for r in rows if repeat < 2 or r["series"] == "real"]
        for start in range(0, len(subset), 48):
            batch = subset[start:start+48]
            waves = []
            for row in batch:
                x = data.audio[row["sample_id"]]
                kind = rng.choice(["hospital", "crowd"])
                pcm = draw(rng, bank, x, rng.uniform(20, 100), rng.uniform(9, 26), kind)
                waves.append(prepared(pcm))
            features.append(mel(torch.stack(waves)))
            labels.append(targets(batch))
    for _ in range(8):
        waves = []
        for _ in range(48):
            group = bank[rng.choice(["hospital", "crowd"])]
            _, _, clip = noise_clip(rng, group, int(rng.uniform(1, 3)*RATE))
            waves.append(prepared(pcm16(clip * 10**(rng.uniform(-48, -22)/20))))
        features.append(mel(torch.stack(waves)))
        labels.append(torch.full((48,), NEG_INDEX))
    return torch.cat(features), torch.cat(labels)


def validation(data, rows, mel):
    bank = load_bank("validation")
    rng = np.random.default_rng(311)
    clean = [pcm16(data.audio[r["sample_id"]]) for r in rows]
    if min(map(contrast, clean)) < CONTRAST_DB:
        raise ValueError("A clean validation command would leave the V2 path.")
    clips = []
    for kind in bank:
        for i, row in enumerate(rows):
            x = data.audio[row["sample_id"]]
            clips.append(draw(rng, bank, x, DISTANCES[i % len(DISTANCES)], 17, kind))
    for _ in range(96):
        _, _, noise = noise_clip(rng, bank[rng.choice(["hospital", "crowd"])], 3 * RATE)
        clips.append(pcm16(noise * 10**(rng.uniform(-45, -25)/20)))
    y = torch.cat([targets(rows), targets(rows), torch.full((96,), NEG_INDEX)])
    selected = [i for i, pcm in enumerate(clips) if contrast(pcm) < CONTRAST_DB]
    return mel(torch.stack([prepared(clips[i]) for i in selected])), y[selected]


@torch.no_grad()
def evaluate(net, inputs, y, epoch):
    logits = infer(net.eval(), inputs, OFFSETS).mean(0)
    results = []
    for temperature in (.70, .85, 1., 1.15, 1.3):
        confidence, pred = (logits / temperature).softmax(1).max(1)
        pred[confidence < .70] = NEG_INDEX
        hits = int(((pred == y) & (y != NEG_INDEX)).sum())
        wrong = int(((pred != y) & (pred != NEG_INDEX) & (y != NEG_INDEX)).sum())
        false = int(((pred != NEG_INDEX) & (y == NEG_INDEX)).sum())
        results.append(dict(epoch=epoch, temperature=temperature, correct=hits, wrong=wrong,
                            false_accepts=false, score=hits - 2*wrong - 3*false))
    return max(results, key=lambda r: (r["score"], -r["wrong"], -r["false_accepts"]))


def fit(data, parts, output):
    seed_all()
    torch.set_num_threads(3)
    train_rows, _, _ = split_sources(parts)
    net, old_config = load_model(V3 / "best_model.pth", "cpu")
    config = replace(old_config, name="temporal_field_v3_1", epochs=14, learning_rate=.00065,
                     augmentation="field_rir", balance="two_general_one_real_plus_background")
    mel = mel_transform(config)
    valid, truth = validation(data, parts["validation"], mel)
    print("Rendering training rooms and noise", flush=True)
    inputs, labels = training_set(data, train_rows, mel)
    print("Training", len(labels), "clips", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, config.epochs, eta_min=.00005)
    ema = deepcopy(net).eval()
    history = []
    best = None
    for epoch in range(1, config.epochs + 1):
        net.train()
        total = 0.
        for ids in torch.randperm(len(labels)).split(config.batch_size):
            features = inputs[ids]
            if torch.rand(()) < .45:
                features = augment(features)
            loss = objective(net(features), labels[ids])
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
        record = evaluate(ema, valid, truth, epoch)
        record["train_loss"] = total / len(labels)
        history.append(record)
        print(record, flush=True)
        if best is None or record["score"] > best["score"]:
            best = record
            weights = deepcopy(ema.state_dict())
    provenance = dict(seed=SEED, source_sha256=sha((V3 / "best_model.pth").read_bytes()),
                      field_sha256=sha((FIELD / "sources.csv").read_bytes()), manifest_sha256=data.manifest_hash,
                      train_unique=len(train_rows), rendered=len(labels), selected=best,
                      validation_commands=int((truth != NEG_INDEX).sum()),
                      validation_negatives=int((truth == NEG_INDEX).sum()))
    state = torch.load(V3 / "best_model.pth", map_location="cpu", weights_only=True)
    state.update(model_state_dict=weights, epoch=best["epoch"], config=asdict(config),
                 signature=sha(json.dumps(provenance, sort_keys=True).encode()))
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "v31"
        model = staging / "model"
        write_json(model / "routing.json", dict(contrast_db=CONTRAST_DB))
        shutil.copytree(TEMPORAL_OUTPUT, model / "clean")
        write_json(model / "noisy/best_config.json", dict(
            architecture_and_training=asdict(config), best_epoch=best["epoch"], mel_offsets=OFFSETS,
            calibration=dict(threshold=.70, temperature=best["temperature"])))
        torch.save(state, model / "noisy/best_model.pth")
        write_json(staging / "training/selection.json", provenance)
        write_csv(staging / "training/history.csv", history)
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a fresh --output directory.")
    parts, lookup, data = read_split(OUTPUT, DATASET)
    populate(data, parts["train"] + parts["validation"], DATASET, lookup, "ffmpeg")
    fit(data, parts, args.output)
