"""V3.2 enhancement, per-band PCEN, temporal attention and single-clip inference."""
import json
from pathlib import Path
import threading

import torch
from torch import nn
from torch.nn import functional as F
import torchaudio

from dataset import LABELS, RATE, sha
from network import Experiment, FixedPCEN, mel_transform
from field_runtime import Predictor, FieldPredictor, contrast
from classifiers import TemporalCommandModel


ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "outputs/temporal_commands_v3_2"
ARCH = "EnhancedTemporalAttention"
# Below this contrast, V3.2 runs the far-field expert instead of V3.1.
LOW_CONTRAST_DB = 13.


class EnhancedMel(nn.Module):
    """Estimate a stationary noise floor per FFT bin and apply a soft power mask."""
    def __init__(self, config):
        super().__init__()
        self.mel = mel_transform(config)

    def forward(self, wave):
        power = self.mel.spectrogram(wave.reshape(-1, wave.size(-1)))
        local = F.avg_pool2d(power, (3, 5), stride=1, padding=(1, 2), count_include_pad=False)
        # Exclude zero padding from the lower-quartile noise estimate.
        valid = power.sum(1, keepdim=True) > 1e-8
        rank = ((valid.sum(-1, keepdim=True) - 1).clamp_min(0) // 4)
        ordered = local.masked_fill(~valid, torch.inf).sort(dim=-1).values
        floor = ordered.gather(-1, rank.expand(-1, power.size(1), -1))
        floor = torch.where(torch.isfinite(floor), floor, 0.)
        gain = (1 - 1.3 * floor / (local + 1e-9)).clamp(.10, 1.)
        result = self.mel.mel_scale(power * gain)
        return result.reshape(*wave.shape[:-1], *result.shape[-2:])


class LearnablePCEN(FixedPCEN):
    """Start at the V3.1 normalization. Learn alpha, delta and r per mel band."""
    def __init__(self, bands):
        super().__init__()
        self.params = nn.Parameter(torch.zeros(3, bands, 1))

    def forward(self, mel):
        x = mel.clamp_min(1e-5)
        initial = torch.cat((x[..., :1] / .025, x[..., 1:]), dim=-1)
        avg = torchaudio.functional.lfilter(initial, self.a, self.b, clamp=False)
        a, d, r = self.params.tanh().unbind()
        alpha, delta, exponent = .8 + .19*a, 2 + 1.5*d, .5 + .3*r
        normalized = x / (avg + 1e-5).pow(alpha)
        return (normalized + delta).pow(exponent) - delta.pow(exponent)


class AttentiveTemporal(TemporalCommandModel):
    def __init__(self, config):
        super().__init__(config)
        self.frontend = LearnablePCEN(config.n_mels)
        self.attention = nn.Sequential(nn.Conv1d(config.channels[-1], 16, 1), nn.Tanh(),
                                       nn.Conv1d(16, 1, 1))
        nn.init.zeros_(self.attention[-1].weight)
        nn.init.zeros_(self.attention[-1].bias)

    def forward(self, mel):
        sequence = self.blocks(self.stem(self.frontend(mel)))
        # A uniform attention distribution reproduces the original pooling exactly.
        weights = self.attention(sequence).softmax(-1) * sequence.size(-1)
        weighted = sequence * (.5 + .5 * weights)
        ordered = F.adaptive_avg_pool1d(weighted, self.time_bins).flatten(1)
        return self.head(torch.cat((ordered, weighted.amax(-1)), dim=1))


class FarExpert(Predictor):
    """Use the app's microphone preprocessing, timing views, silence and rejection policy."""
    def __init__(self, directory):
        settings = json.loads((directory / "best_config.json").read_text(encoding="utf-8"))
        path = directory / "best_model.pth"
        if sha(path.read_bytes()) != settings["checkpoint_sha256"]:
            raise ValueError("Far-field checkpoint differs from calibration.")
        state = torch.load(path, weights_only=True, map_location="cpu")
        if (state["architecture"] != ARCH or tuple(state["class_names"]) != LABELS
                or state["sample_rate"] != RATE or state["duration"] != 3):
            raise ValueError("Incompatible V3.2 checkpoint.")
        self.config = Experiment(**state["config"])
        self.net = AttentiveTemporal(self.config)
        self.net.load_state_dict(state["model_state_dict"])
        self.net.eval()
        self.mel = EnhancedMel(self.config)
        self.offsets = tuple(settings["mel_offsets"])
        self.temperature = settings["calibration"]["temperature"]
        self.threshold = settings["calibration"]["threshold"]
        self._lock = threading.Lock()


class FarPredictor:
    def __init__(self, path=DEST / "model", *, far_threshold=None):
        path = Path(path)
        self.base = FieldPredictor(path / "base")
        self.far = FarExpert(path / "far")
        if far_threshold is not None:
            if not 0 <= far_threshold <= 1:
                raise ValueError("The far-field threshold must be a probability.")
            self.far.threshold = far_threshold
        self.cutoff = json.loads((path / "routing.json").read_text(encoding="utf-8"))["contrast_db"]

    def predict(self, pcm, rate=RATE, *, microphone=True):
        if not pcm or len(pcm) % 2 or rate != RATE:
            raise ValueError("Expected 16 kHz mono signed 16-bit PCM.")
        if contrast(pcm) >= self.cutoff:
            return self.base.predict(pcm, rate, microphone=microphone)
        return dict(route="far", **self.far.predict(pcm, rate, microphone=microphone))
