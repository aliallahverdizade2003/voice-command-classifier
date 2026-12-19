"""Signal-only diagnostics and an opt-in level control for short, isolated commands."""
from dataclasses import dataclass
import math

import numpy as np
from scipy import signal
from scipy.fft import dct
import torch
import torchaudio

from dataset import RATE


FRAME = RATE // 50                 # 20 ms
CONTEXT = 15 * FRAME               # keep 300 ms on either side
MIN_PEAK = .005
TARGET_RMS = 10 ** (-20 / 20)
HIGH_PASS = signal.butter(2, 70, fs=RATE, btype="highpass", output="sos")


def decibels(amplitude):
    return round(20 * math.log10(amplitude), 2) if amplitude > 0 else None


@dataclass
class Activity:
    start: int
    end: int
    seconds: float
    rms: float
    gain: float
    status: str


def activity(x):
    """Estimate the active span by energy, without assigning a class or deleting internal gaps."""
    n = len(x)
    if n < FRAME or np.max(np.abs(x)) < MIN_PEAK:
        return Activity(0, n, 0, 0, 1, "quiet")
    frames = x[:n // FRAME * FRAME].reshape(-1, FRAME)
    energy = np.mean(frames**2, axis=1)
    levels = np.sqrt(energy)
    top = levels.max()
    # Protect silence, brief impulses, and recordings with no clear level contrast.
    if top < max(.003, np.percentile(levels, 20) * math.sqrt(10)):
        return Activity(0, n, 0, 0, 1, "low_contrast")
    active = np.flatnonzero(levels >= max(.001, .04 * top))
    if active.size < 5:
        return Activity(0, n, 0, 0, 1, "too_short")
    first = int(active[0]) * FRAME
    end = (int(active[-1])+1) * FRAME
    rms = float(np.sqrt(energy[active].mean()))
    left, right = max(0, first-CONTEXT), min(n, end+CONTEXT)
    gain = min(TARGET_RMS / rms, .9 / float(np.max(np.abs(x))), 10.0)
    return Activity(left, right, active.size / 50, rms, gain, "active")


def condition(x):
    """Inspect one mono float waveform and return it unchanged when gain would be unsafe."""
    if len(x) < FRAME or np.max(np.abs(x)) < MIN_PEAK:
        return x, activity(x)
    candidate = signal.sosfiltfilt(HIGH_PASS, x)
    span = activity(candidate)
    if span.status != "active":
        return x, span
    return candidate[span.start:span.end] * span.gain, span


def diagnostics(pcm):
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768
    _, span = condition(x)
    high = None
    if len(x) >= 512 and np.max(np.abs(x)) >= MIN_PEAK:
        frequency, power = signal.welch(x, RATE, nperseg=512)
        fraction = float(power[frequency >= 4000].sum()) / max(float(power.sum()), 1e-20)
        high = decibels(math.sqrt(fraction))
    return dict(status=span.status, active_s=span.seconds, active_db=decibels(span.rms),
                start_s=round(span.start / RATE, 3), end_s=round(span.end / RATE, 3),
                gain_db=decibels(span.gain), high_db=high, zero_fraction=round(float(np.mean(x == 0)), 4))


# Short, local-only template comparisons in the batch lab. These features are never saved.
_MEL = torchaudio.transforms.MelSpectrogram(sample_rate=RATE, n_fft=512, win_length=400,
                                           hop_length=160, n_mels=40)


@torch.inference_mode()
def cepstra(pcm):
    """Return bounded MFCC frames for a closed-set repeatability check."""
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    if len(x) < FRAME or len(x) > RATE*6 or np.max(np.abs(x)) < MIN_PEAK:
        return None
    mel = _MEL(torch.from_numpy(x)).numpy().T
    energy = mel.sum(axis=1)
    active = np.flatnonzero(energy >= energy.max() * .001)
    if len(active) < 10:
        return None
    band_log = np.log(np.maximum(mel[active[0]:active[-1]+1], energy.max()*1e-7))
    return dct(band_log, norm="ortho", axis=1)[:, 1:14].round(5).tolist()
