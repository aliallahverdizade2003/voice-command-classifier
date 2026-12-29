"""Shared V3.1 routing, without training or plotting dependencies."""
import json
from pathlib import Path
import sys

import numpy as np

from dataset import RATE, waveform

APP = Path(__file__).resolve().parents[2] / "app"
if APP.is_dir() and str(APP) not in sys.path:
    sys.path.insert(0, str(APP))
from local_app import Predictor


def contrast(pcm):
    x = waveform(pcm)
    if len(x) < 320:
        return 0.
    frames = x[:len(x)//320*320].reshape(-1, 320)
    levels = (np.mean(frames**2, axis=1) + 1e-10)**.5
    low, high = np.percentile(levels, [15, 90])
    return float(20 * np.log10(high / low))


class FieldPredictor:
    def __init__(self, path):
        routing = json.loads((path / "routing.json").read_text(encoding="utf-8"))
        self.cutoff = routing["contrast_db"]
        self.clean = Predictor(path / "clean")
        self.noisy = Predictor(path / "noisy")

    def predict(self, pcm, rate, *, microphone=True):
        if rate != RATE:
            raise ValueError("Expected 16 kHz mono PCM.")
        model = self.clean if contrast(pcm) >= self.cutoff else self.noisy
        return dict(route="clean" if model is self.clean else "noisy",
                    **model.predict(pcm, rate, microphone=microphone))
