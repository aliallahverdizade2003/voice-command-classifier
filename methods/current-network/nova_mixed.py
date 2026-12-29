"""Fit V4.1 on original + Piper + SAPI + train-split commands. No test-set selection."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

from hey_nova import MIXED, WINDOW, TemporalWake, mel_transform
from nova_original import ROOT, OUT, SEED, partition

BANK = ROOT / "datasets/hey_nova_41/audio"
if not BANK.is_dir():
    BANK = Path(tempfile.gettempdir()) / "NovaV4"
COMMANDS = ROOT / "datasets/Ultrasound_Voice_Dataset"
EPOCHS = 24


def audio(path):
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if rate != 16000:
        x = resample_poly(x, 16000, rate)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError(path)
    return x


def trim(x):
    x = x / max(float(abs(x).max()), 1e-6)
    voiced = np.flatnonzero(abs(x) > .018)
    return x[max(0, voiced[0]-400):voiced[-1]+400] if len(voiced) else x


def commands(split):
    with (ROOT / "outputs/current_network_v2/evaluation/dataset_split.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    if split == "train":
        rows = np.random.default_rng(SEED).choice(rows, 280, replace=False)
    return [COMMANDS / r["sample_id"] for r in rows]


def bank():
    paths = sorted(p for prefix in ("David", "Zira", "Piper")
                   for p in BANK.glob(prefix+"-*.wav") if "demo" not in p.name)
    if len(paths) != 776:
        raise ValueError("Generate the 600 Piper and 176 David/Zira fixtures first.")
    synthetic = [[], []]
    for path in paths:
        synthetic[int(int(path.stem.split("-")[1]) < 3)].append(trim(audio(path)))
    with ThreadPoolExecutor(max_workers=4) as pool:
        other = [trim(x) for x in pool.map(audio, commands("train"))]
    return synthetic, other


def transform(rng, x, positive, commands_bank):
    scale = rng.uniform(.83, 1.18)
    samples = np.interp(np.arange(0, len(x), scale), np.arange(len(x)), x)
    start = int(rng.integers(0, max(1, len(samples)-WINDOW+1)))
    samples = samples[start:start+WINDOW]
    offset = int(rng.integers(0, min(3200, WINDOW - len(samples)) + 1))
    gain = rng.uniform(.07, .90)
    result = np.zeros(WINDOW, dtype=np.float32)
    end = offset+len(samples)
    result[offset:end] = samples * gain
    if positive and rng.random() < .32:
        # Simulate the beginning of the next word arriving before the wake decision.
        tail = commands_bank[rng.integers(len(commands_bank))]
        n = min(len(tail), WINDOW-end, int(rng.integers(400, 2900)))
        result[end:end+n] = tail[:n]*gain
    if not positive and rng.random() < .27:
        result[int(rng.integers(4500, 17000)):] = 0
    if rng.random() < .52:
        result[:end] += rng.standard_normal(end, dtype=np.float32)*rng.uniform(.0001,.003)
    return result


def fit(tag, split, synthetic, other):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    original = [[], []]
    for p, group in partition().items():
        if split and group == "held":
            continue
        if p.name == "hey_nova_Peter Baker_18.mp3":
            continue
        original[int(p.parent.name == "positive")].append(trim(audio(p)))
    print(tag, "original", list(map(len, original)), "synthetic", list(map(len,synthetic)),
          "command negatives", len(other), flush=True)
    net = TemporalWake()
    mel = mel_transform(MIXED)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0025, weight_decay=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00012)
    # Anchor every batch with original positives and difficult near misses.
    groups = [original[1]]*5 + [synthetic[1]]*7 + [original[0]]*5 + [synthetic[0]]*9 + [other]*6
    y = torch.tensor([1]*12 + [0]*20)
    history = []
    for epoch in range(EPOCHS):
        correct, loss_sum = 0, 0.
        for _ in range(24):
            x = np.stack([transform(rng, g[rng.integers(len(g))], i<12, other)
                          for i,g in enumerate(groups)])
            features = mel(torch.from_numpy(x))
            if rng.random() < .5:
                band = int(rng.integers(0,37))
                features[:,band:band+3] = 0
            optimizer.zero_grad(set_to_none=True)
            logits = net(features)
            loss = torch.nn.functional.cross_entropy(logits,y,label_smoothing=.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.)
            optimizer.step()
            correct += int((logits.detach().argmax(1)==y).sum())
            loss_sum += loss.item()
        schedule.step()
        history.append(dict(epoch=epoch+1, loss=loss_sum/24, train_accuracy=correct/768))
        print(tag, epoch+1, round(correct/768, 4), flush=True)
        (OUT / (tag+".json")).write_text(json.dumps(history, indent=2)+"\n")
    torch.save(dict(architecture=MIXED.name, state_dict=net.state_dict()), OUT / (tag+".pth"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    synthetic, other = bank()
    fit("mixed", False, synthetic, other)
    fit("mixed_split", True, synthetic, other)
