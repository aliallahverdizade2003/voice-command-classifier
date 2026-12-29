"""Provisional wake checkpoint. Train-split commands, Piper and David/Zira TTS."""
import csv
from pathlib import Path
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

from hey_nova import CONFIG, WINDOW, HeyNova, mel_transform

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(tempfile.gettempdir()) / "NovaV4"
DATA = ROOT / "datasets/Ultrasound_Voice_Dataset"


def clip(path):
    if path.parent == FIXTURES:
        rate, x = wavfile.read(path)
    else:
        from retrain import decode
        rate, x = 16000, np.frombuffer(decode(path, "ffmpeg"), dtype="<i2")
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if rate != 16000:
        x = resample_poly(x, 16000, rate)
    x /= max(abs(x).max(), 1)
    indices = np.flatnonzero(abs(x) > .02)
    return x[indices[0]:indices[-1]+1] if len(indices) else x


def augment(rng, x):
    ratio = rng.uniform(.78, 1.24)
    samples = np.interp(np.arange(0, len(x), ratio), np.arange(len(x)), x)
    start = rng.integers(0, max(1, len(samples)-WINDOW+1))
    samples = samples[start:start+WINDOW]
    offset = rng.integers(0, min(5000, WINDOW - len(samples)) + 1)
    a = rng.normal(0, rng.choice([0, .0002, .001, .003]), WINDOW)
    a[offset:offset+len(samples)] += samples * rng.uniform(.08, .95)
    return a.astype(np.float32)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    positives, negatives = [], []
    for path in sorted(FIXTURES.glob("*.wav")):
        if "demo" in path.name:
            continue
        speaker, index, *_ = path.stem.split("-")
        if speaker in ("David", "Zira", "Piper"):
            group = positives if int(index) < 3 else negatives
            group.extend([clip(path)] * (1 if speaker == "Piper" else 3))
    with (ROOT / "outputs/current_network_v2/evaluation/dataset_split.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    other = [clip(DATA / rows[i]["sample_id"]) for i in rng.choice(len(rows), 200, replace=False)]
    print(len(positives), len(negatives), len(other), flush=True)
    model = HeyNova()
    mel = mel_transform(CONFIG)
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    y = torch.tensor([1]*7 + [0]*13)
    for epoch in range(20):
        correct = 0
        if epoch == 15:
            optimizer.param_groups[0]["lr"] = .0004
        for _ in range(24):
            batch = [augment(rng, group[rng.integers(len(group))])
                     for group in [positives]*7 + [negatives]*8 + [other]*5]
            logits = model(mel(torch.from_numpy(np.stack(batch))))
            loss = torch.nn.functional.cross_entropy(logits, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
            correct += (logits.detach().argmax(1) == y).sum().item()
        print(epoch+1, correct/480, flush=True)
        target = ROOT / "app/nova_demo.pth"
        if epoch == 19:
            torch.save(model.state_dict(), target.with_suffix(".tmp"))
            target.with_suffix(".tmp").replace(target)


if __name__ == "__main__":
    main()
