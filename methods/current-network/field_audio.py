"""Single-channel field recordings and deterministic image-source room simulation."""
import csv
from itertools import product
import subprocess

import numpy as np
from scipy.signal import fftconvolve

from dataset import RATE, sha, waveform
from noise_benchmark import active_rms, pcm16, rms
from retrain import ROOT, decode

FIELD = ROOT / "datasets/field_noise_v31"
DISTANCES = (20, 40, 60, 80, 100)
# Mirror sources in a rectangular room, up to six reflections.
IMAGES = np.array([idx for idx in product(range(-6, 7), repeat=3) if sum(map(abs, idx)) <= 6])
ORDERS = np.abs(IMAGES).sum(axis=1)


def sources():
    with (FIELD / "sources.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    owners = {}
    for row in rows:
        for key in ("author", "sha256"):
            if owners.setdefault(row[key], row["split"]) != row["split"]:
                raise ValueError(f"Noise source crosses splits: {row['file']}")
    return rows


def load_bank(split):
    bank = {"crowd": [], "hospital": []}
    for row in sources():
        if row["split"] != split:
            continue
        path = FIELD / "audio" / row["file"]
        if sha(path.read_bytes()) != row["sha256"]:
            raise ValueError(f"Noise checksum mismatch: {path.name}")
        samples = waveform(decode(path, "ffmpeg"))
        if len(samples) < 5 * RATE or rms(samples) < 1e-6:
            raise ValueError(f"Invalid background: {path.name}")
        bank[row["kind"]].append((path.stem, samples))
    if not all(bank.values()):
        raise ValueError(f"Missing field recordings for {split}")
    return bank


def room(rng):
    size = rng.uniform([4., 4., 2.6], [10., 8., 3.8])
    mic = rng.uniform([1.2, 1.2, 1.1], [size[0]-1.2, size[1]-1.2, 1.6])
    angle = rng.uniform(-np.pi, np.pi)
    direction = np.array([np.cos(angle), np.sin(angle), rng.uniform(-.25, .25)])
    return size, mic, direction / np.linalg.norm(direction), rng.uniform(.55, .82)


def impulse(scene, cm):
    size, mic, direction, reflection = scene
    source = mic + cm / 100 * direction
    odd = IMAGES % 2
    positions = (IMAGES + odd) * size + (1 - 2*odd) * source
    distances = np.linalg.norm(positions - mic, axis=1)
    delays = np.rint(distances * RATE / 343.).astype(int)
    # Normalize direct sound at 20 cm. Keep the recorded diffuse background fixed.
    gains = .2 * reflection**ORDERS / distances
    return np.bincount(delays, weights=gains).astype(np.float32)


def noise_clip(rng, clips, length):
    name, raw = clips[rng.integers(len(clips))]
    for _ in range(20):
        start = int(rng.integers(len(raw) - length + 1))
        clip = raw[start:start + length]
        clip = clip - clip.mean()
        level = rms(clip)
        if level > 1e-5:
            return name, start, clip / level
    raise ValueError(f"No usable background segment in {name}")


def render(x, scene, cm, noise, near_snr):
    # Keep a short reverberation tail, with background throughout the clip.
    voice = fftconvolve(x, impulse(scene, cm))[:len(noise)]
    voice = np.pad(voice, (0, len(noise)-len(voice)))
    return pcm16(voice + noise * active_rms(x) * 10 ** (-near_snr / 20))


def reference_speech(x, db=-23):
    return x * (10 ** (db / 20) / active_rms(x))


def fetch_missing():
    for row in sources():
        path = FIELD / "audio" / row["file"]
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            if sha(path.read_bytes()) != row["sha256"]:
                raise ValueError(f"Existing audio differs: {path}")
            continue
        raw = subprocess.check_output(["curl", "-fsSL", "--retry", "2", "--max-time", "180", row["url"]])
        if sha(raw) != row["sha256"]:
            raise ValueError(f"Download differs: {path.name}")
        with path.open("xb") as file:
            file.write(raw)


if __name__ == "__main__":
    fetch_missing()
