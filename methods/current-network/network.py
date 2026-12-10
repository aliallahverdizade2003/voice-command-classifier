"""Feature extraction and the original Adaptive PCEN + GRU + CNN family."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torchaudio

from dataset import LABELS, RATE


@dataclass(frozen=True)
class Experiment:
    name: str
    feature: str = "adaptive_pcen"
    n_mels: int = 40
    hop: int = 160
    n_fft: int = 512
    window: int = 400
    crop: str = "start"
    channels: tuple = (16, 32, 64)
    kernel: int = 3
    gru_hidden: int = 32
    gru_layers: int = 1
    bidirectional: bool = True
    controller_log: bool = False
    pooled_max: bool = False
    head_hidden: int = 0
    dropout: float = .3
    batch_size: int = 8
    learning_rate: float = .001
    weight_decay: float = 0.
    optimizer: str = "adam"
    scheduler: bool = False
    smoothing: float = 0.
    early_stop: int = 0
    clip_gradient: float = 0.
    epochs: int = 15
    augmentation: str = "none"
    balance: str = "none"
    focal_gamma: float = 0.
    frequency_bins: int = 1
    time_bins: int = 1
    temporal_gru_hidden: int = 0


def mel_transform(config):
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=RATE, n_fft=config.n_fft, win_length=config.window,
        hop_length=config.hop, n_mels=config.n_mels,
    )


def fixed_waveform(x, mode="start", length=3 * RATE):
    if len(x) <= length:
        left = (length - len(x)) // 2
        return F.pad(x, (left, length - len(x) - left))
    if mode == "energy":
        # Pick an energetic contiguous window. No label information is used.
        power = np.square(x.numpy(), dtype=np.float64)
        integrated = np.concatenate(([0.], np.cumsum(power)))
        start = int(np.argmax(integrated[length:] - integrated[:-length]))
    else:
        start = 0
    return x[start:start + length]


class AdaptivePCEN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.bands = config.n_mels
        self.controller_log = config.controller_log
        self.controller_gru = nn.GRU(
            input_size=self.bands * 2, hidden_size=config.gru_hidden, num_layers=config.gru_layers,
            batch_first=True, bidirectional=config.bidirectional,
        )
        self.controller_fc = nn.Sequential(
            nn.Linear(config.gru_hidden * (2 if config.bidirectional else 1), 32), nn.ReLU(),
            nn.Linear(32, self.bands * 2), nn.Sigmoid(),
        )
        self.register_buffer("a", torch.tensor([1., -.975]), persistent=False)
        self.register_buffer("b", torch.tensor([.025, 0.]), persistent=False)

    def smooth(self, x):
        # Original recurrence: M[0] = x[0], M[t] = .975 M[t-1] + .025 x[t].
        initialized = torch.cat((x[..., :1] / .025, x[..., 1:]), dim=-1)
        return torchaudio.functional.lfilter(initialized, self.a, self.b, clamp=False)

    def forward(self, x):
        x = x.clamp_min(1e-5)
        average = self.smooth(x)
        controller_x = x.log1p() if self.controller_log else x
        previous = F.pad(controller_x[:, :, :-1], (1, 0))
        logits, _ = self.controller_gru(torch.cat((controller_x, previous), dim=1).transpose(1, 2))
        alpha, gamma = self.controller_fc(logits).transpose(1, 2).split(self.bands, dim=1)
        alpha = alpha.clamp(.01, .99)
        gamma = .2 + .7 * gamma
        return (x / (1e-5 + average).pow(alpha).clamp_min(1e-5)).clamp_min(1e-5).pow(gamma)


class FixedPCEN(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("a", torch.tensor([1., -.975]), persistent=False)
        self.register_buffer("b", torch.tensor([.025, 0.]), persistent=False)

    def forward(self, x):
        x = x.clamp_min(1e-5)
        filter_input = torch.cat((x[..., :1] / .025, x[..., 1:]), dim=-1)
        avg = torchaudio.functional.lfilter(filter_input, self.a, self.b, clamp=False)
        return (x / (1e-5 + avg).pow(.8) + 2).sqrt() - 2 ** .5


class LogMel(nn.Module):
    def forward(self, x):
        x = x.clamp_min(1e-7).log()
        return (x - x.mean(dim=(1, 2), keepdim=True)) / x.std(dim=(1, 2), keepdim=True).clamp_min(.1)


class UltrasoundAdaptivePCENModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.feature == "adaptive_pcen":
            self.frontend = AdaptivePCEN(config)
        elif config.feature == "fixed_pcen":
            self.frontend = FixedPCEN()
        elif config.feature == "log_mel":
            self.frontend = LogMel()
        else:
            raise ValueError(f"Unknown feature mode: {config.feature}")

        blocks = []
        incoming = 1
        for channels in config.channels:
            blocks.extend((
                nn.Conv2d(incoming, channels, config.kernel, padding=config.kernel // 2),
                nn.BatchNorm2d(channels), nn.ReLU(), nn.MaxPool2d(2),
            ))
            incoming = channels
        self.cnn = nn.Sequential(*blocks)
        self.pooled_max = config.pooled_max
        self.pool_grid = (config.frequency_bins, config.time_bins)
        width = incoming * (2 if self.pooled_max else 1) * config.frequency_bins * config.time_bins
        self.temporal_reader = None
        if config.temporal_gru_hidden:
            self.temporal_reader = nn.GRU(
                input_size=incoming * 3, hidden_size=config.temporal_gru_hidden,
                batch_first=True, bidirectional=True)
            width = 4 * config.temporal_gru_hidden
        self.dropout = nn.Dropout(config.dropout)
        if config.head_hidden:
            self.head = nn.Sequential(nn.Linear(width, config.head_hidden), nn.ReLU(),
                                      nn.Dropout(config.dropout), nn.Linear(config.head_hidden, len(LABELS)))
        else:
            self.head = nn.Linear(width, len(LABELS))

    def forward(self, mel):
        features = self.cnn(self.frontend(mel).unsqueeze(1))
        if self.temporal_reader is not None:
            time_major = F.adaptive_avg_pool2d(features, (3, features.size(-1))).flatten(1, 2).transpose(1, 2)
            sequence, _ = self.temporal_reader(time_major)
            pooled = torch.cat((sequence.mean(1), sequence.amax(1)), dim=1)
            return self.head(self.dropout(pooled))
        if self.pool_grid == (1, 1):
            pooled = features.mean(dim=(-2, -1))
            max_features = features.amax(dim=(-2, -1)) if self.pooled_max else None
        else:
            pooled = F.adaptive_avg_pool2d(features, self.pool_grid).flatten(1)
            max_features = F.adaptive_max_pool2d(features, self.pool_grid).flatten(1) if self.pooled_max else None
        if max_features is not None:
            pooled = torch.cat((pooled, max_features), dim=1)
        return self.head(self.dropout(pooled))
