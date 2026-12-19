"""Fine-tune only temporal v1 and select the v2 checkpoint on session-disjoint validation."""
import argparse
import copy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import shutil

import numpy as np
from scipy import signal
import torch
from torch.nn import functional as F

from dataset import LABELS, NEGATIVE, RATE, SEED, sha, write_csv, write_json
from evaluation import load_model, select_threshold
from finetune_pairs import read_split
from network import fixed_waveform, mel_transform
from retrain import DATASET, OUTPUT, ROOT
from temporal_views import OFFSETS, view_logits
from train_temporal import NEW_OUTPUT, evaluate, populate, stress_recordings, summary
from training import seed_all


SOURCE = NEW_OUTPUT / "model/best_model.pth"
DESTINATION = ROOT / "outputs/temporal_commands_v2"
THRESHOLD = .70
CHECKPOINTS = (3, 6, 10, 14)
CHANNELS = ("clean", "simulated_channel", "narrowband")
PARTNERS = {2: 3, 3: 2, 4: 5, 5: 4, 9: 10, 10: 9}


def encode(data, rows, mel):
    audio = torch.stack([fixed_waveform(torch.from_numpy(data.audio[row["sample_id"]]), "energy")
                         for row in rows])
    return torch.cat([mel(batch) for batch in audio.split(32)])


def targets(rows):
    return torch.tensor([LABELS.index(row["label"]) for row in rows])


def augment(x):
    """Train in mel power units, preserving some undistorted examples."""
    batch, bands, frames = x.shape

    def rand(lo=0., hi=1.):
        return torch.empty(batch, 1, 1).uniform_(lo, hi)

    hz = 700 * (10 ** (torch.arange(1, bands+1) / (bands+1) * math.log10(1+8000/700)) - 1)
    hz = hz[None, :, None]
    response = F.interpolate(torch.empty(batch, 1, 6).uniform_(-5, 5), bands,
                             mode="linear", align_corners=True).transpose(1, 2)
    gain = 10 ** ((rand(-14, 4) + response) / 10)
    power = 1 / (1 + (hz / rand(2000, 6500)) ** rand(3, 10))
    channel = x * gain * torch.where(rand() < .7, power, 1.)
    noise = (1 + hz/400) ** (-rand(0, 2)) * (1 + hz/700)
    level = channel.mean((1, 2), keepdim=True) * 10 ** (rand(-34, -13) / 10)
    noisy = channel + noise / noise.mean(1, keepdim=True) * level * torch.empty_like(x).exponential_()
    channel = torch.where(rand() < .32, noisy, channel)
    z = torch.where(rand() < .8, channel, x)

    # Joint variation of timing, speaking rate and frequency scale.
    t = torch.linspace(-1, 1, frames)[None, None, :] * rand(.90, 1.10) + rand(-.12, .12)
    f = (torch.linspace(-1, 1, bands)[None, :, None] + 1) * rand(.95, 1.05) - 1
    grid = torch.stack(torch.broadcast_tensors(t, f), -1)
    warped = F.grid_sample(z[:, None], grid, align_corners=True).squeeze(1)
    z = torch.where(rand() < .65, warped, z)
    mask_f = (torch.arange(bands)[None, :, None] - rand(0, bands)).abs() < rand(0, 2.2)
    mask_t = (torch.arange(frames)[None, None, :] - rand(0, frames)).abs() < rand(0, 9)
    return z.masked_fill((mask_f | mask_t) & (rand() < .55), 0)


def objective(logits, y):
    """Add a margin loss only between the two members of each confusable pair."""
    base = F.cross_entropy(logits, y, label_smoothing=.01)
    partner = y.new_tensor([PARTNERS.get(i, -1) for i in range(len(LABELS))])[y]
    pair = partner >= 0
    if not pair.any():
        return base
    rows = logits[pair]
    delta = rows.gather(1, y[pair, None]) - rows.gather(1, partner[pair, None])
    return base + .35 * F.softplus(1 - delta).mean()


def train(net, config, data, rows, mel):
    x, y = encode(data, rows, mel), targets(rows)
    extra = torch.tensor([i for i, row in enumerate(rows)
                          if row["series"] == "real" or row["label"] == NEGATIVE])
    indices = torch.cat((torch.arange(len(x)), extra))
    opt = torch.optim.AdamW(net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, config.epochs, eta_min=.00004)
    ema = copy.deepcopy(net).eval()
    snapshots = {0: copy.deepcopy(net.state_dict())}
    net.train()
    for epoch in range(1, config.epochs + 1):
        for ii in indices[torch.randperm(len(indices))].split(config.batch_size):
            opt.zero_grad(set_to_none=True)
            loss = objective(net(augment(x[ii])), y[ii])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), config.clip_gradient)
            opt.step()
            with torch.no_grad():
                for p, q in zip(ema.state_dict().values(), net.state_dict().values()):
                    if p.is_floating_point():
                        p.lerp_(q, .04)
                    else:
                        p.copy_(q)
        schedule.step()
        if epoch in CHECKPOINTS:
            snapshots[epoch] = copy.deepcopy(ema.state_dict())
            print(f"Saved moving average for epoch {epoch}", flush=True)
    return snapshots


def narrowband(data, rows):
    """A second stress simulation with low gain, a band limit and a crude noise gate."""
    audio = {}
    for i, row in enumerate(rows):
        name = row["sample_id"]
        rng = np.random.default_rng(1160 + i)
        source = data.audio[name]
        filtered = signal.sosfilt(signal.butter(4, rng.uniform(2400, 4100), fs=RATE, output="sos"), source)
        filtered = signal.sosfilt(signal.butter(2, 100, fs=RATE, btype="highpass", output="sos"), filtered)
        padded = np.pad(filtered, (0, (-len(filtered)) % 320)).reshape(-1, 320)
        power = (padded**2).mean(axis=1)
        padded[power < power.max() * .0006] = 0
        audio[name] = (padded.ravel()[:len(source)] * 10**(rng.uniform(-14, -4) / 20)).astype(np.float32)
    return replace(data, audio=audio)


def conditions(data, rows):
    return zip(CHANNELS, (data, stress_recordings(data, rows), narrowband(data, rows)))


@torch.no_grad()
def infer(model, x, offsets):
    return torch.cat([view_logits(model, batch, offsets) for batch in x.split(16)], dim=1)


def candidate(logits, truth):
    # Fit temperature on validation. Keep the existing app's acceptance threshold.
    temperature = select_threshold(logits, truth)["temperature"]
    conf, decision = (logits / temperature).softmax(1).max(1)
    decision[conf < THRESHOLD] = LABELS.index(NEGATIVE)
    right = decision == truth
    wrong = ~right & (decision != LABELS.index(NEGATIVE))
    return dict(correct=right.view(len(CHANNELS), -1).sum(1).tolist(),
                wrong=wrong.view(len(CHANNELS), -1).sum(1).tolist(),
                temperature=temperature, nll=F.cross_entropy(logits / temperature, truth).item(),
                score=int(right.sum() - 2*wrong.sum()))


def select(model, snapshots, data, rows, mel):
    model.eval()
    x = torch.cat([encode(d, rows, mel) for _, d in conditions(data, rows)])
    y = targets(rows).repeat(len(CHANNELS))
    results = []
    best = None
    for epoch, state in snapshots.items():
        for fraction in ((.5, 1.) if epoch else (0.,)):
            blended = {k: torch.lerp(snapshots[0][k], p, fraction) if p.is_floating_point() else p
                       for k, p in state.items()}
            model.load_state_dict(blended)
            views = infer(model, x, OFFSETS)
            for count in (1, 3, 5, 9):
                trial = dict(epoch=epoch, fraction=fraction, offsets=OFFSETS[:count],
                             **candidate(views[:count].mean(0), y))
                results.append(trial)
                rank = (trial["score"], -trial["nll"], -count)
                if best is None or rank > best[0]:
                    best = rank, trial, blended
    return best[1], best[2], results


def run(dataset, baseline, output):
    if (output / "model").exists():
        raise FileExistsError("Use a new --output directory.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg must be available on PATH.")
    torch.set_num_threads(2)
    seed_all()
    parts, lookup, data = read_split(baseline, dataset)
    print("Decoding training and validation audio", flush=True)
    populate(data, parts["train"] + parts["validation"], dataset, lookup, ffmpeg)
    net, old_config = load_model(SOURCE, "cpu")
    config = replace(old_config, name="temporal_microphone_v2", epochs=14, early_stop=0, batch_size=48,
                     learning_rate=.00045, weight_decay=.001, smoothing=.01, augmentation="mel_channel_warp",
                     balance="double_real_and_negative")
    mel = mel_transform(config)
    snapshots = train(net, config, data, parts["train"], mel)
    winner, weights, trials = select(net, snapshots, data, parts["validation"], mel)
    print("Selected on validation", winner, flush=True)
    model_dir, report = output / "model", output / "evaluation"
    model_dir.mkdir(parents=True)
    split = sha((baseline / "evaluation/dataset_split.csv").read_bytes())
    signature = sha((sha(SOURCE.read_bytes()) + split + json.dumps(winner, sort_keys=True)).encode())
    checkpoint = torch.load(SOURCE, map_location="cpu", weights_only=True)
    checkpoint.update(model_state_dict=weights, epoch=winner["epoch"], config=asdict(config), signature=signature)
    path = model_dir / "best_model.pth"
    torch.save(checkpoint, path)
    policy = dict(temperature=winner["temperature"], threshold=THRESHOLD)
    write_json(model_dir / "best_config.json", dict(
        architecture_and_training=asdict(config), best_epoch=winner["epoch"], calibration=policy,
        mel_offsets=winner["offsets"], fine_tuned_fraction=winner["fraction"]))
    write_json(report / "selection.json", dict(
        seed=SEED, split_sha256=split, dataset_manifest_sha256=data.manifest_hash,
        source_checkpoint_sha256=sha(SOURCE.read_bytes()), checkpoint_sha256=sha(path.read_bytes()),
        order=CHANNELS, criterion="Correct minus twice wrong accepts, then lowest NLL and fewest views.",
        winner=winner, candidates=trials))

    print("Selection saved. Replaying the historical tests.", flush=True)
    rows, negatives = parts["test"], parts["negative_check"]
    populate(data, rows + negatives, dataset, lookup, ffmpeg)
    old_policy = json.loads(SOURCE.with_name("best_config.json").read_text(encoding="utf-8"))["calibration"]
    tests = [(key, d, rows) for key, d in conditions(data, rows)] + [("negative_check", data, negatives)]
    results = {}
    for name, state, calibration, offsets in (("v1", snapshots[0], old_policy, (0,)),
                                               ("v2", weights, policy, winner["offsets"])):
        net.load_state_dict(state)
        results[name] = {}
        for key, signals, items in tests:
            logits = infer(net, encode(signals, items, mel), offsets).mean(0)
            metrics, predictions = evaluate((logits, targets(items)), items, calibration)
            results[name][key] = summary(metrics)
            if name == "v2":
                write_csv(report / f"{key}.csv", predictions)
                if key == "clean":
                    write_csv(report / "per_class.csv", metrics["per_class"])
            print(name, key, metrics["correct"], "/", len(items), flush=True)
    write_json(report / "metrics.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--baseline", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    args = parser.parse_args()
    run(args.dataset.resolve(), args.baseline.resolve(), args.output.resolve())
