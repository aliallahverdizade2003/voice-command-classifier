"""Compact temporal residual network for spoken commands."""
import torch
from torch import nn
from torch.nn import functional as F

from dataset import LABELS
from network import FixedPCEN, LogMel, UltrasoundAdaptivePCENModel


LEGACY_ARCH = "AdaptivePCEN_GRU_CNN_family"
TEMPORAL_ARCH = "TemporalSeparableResidualCNN"


def temporal_conv(incoming, outgoing, kernel, stride):
    return nn.Sequential(
        nn.Conv1d(incoming, incoming, kernel, stride=stride, padding=kernel // 2,
                  groups=incoming, bias=False),
        nn.Conv1d(incoming, outgoing, 1, bias=False),
        nn.BatchNorm1d(outgoing),
    )


class ResidualTemporalBlock(nn.Module):
    def __init__(self, incoming, outgoing, kernel):
        super().__init__()
        stride = 1 if incoming == outgoing else 2
        self.residual = nn.Identity() if stride == 1 else nn.Sequential(
            nn.Conv1d(incoming, outgoing, 1, stride=stride, bias=False),
            nn.BatchNorm1d(outgoing),
        )
        self.layers = nn.Sequential(
            temporal_conv(incoming, outgoing, kernel, stride),
            nn.ReLU(),
            temporal_conv(outgoing, outgoing, kernel, 1),
        )

    def forward(self, x):
        return F.relu(self.layers(x) + self.residual(x))


class TemporalCommandModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        frontends = {"fixed_pcen": FixedPCEN, "log_mel": LogMel}
        self.frontend = frontends[config.feature]()
        initial = config.channels[0]
        self.stem = nn.Sequential(
            nn.Conv1d(config.n_mels, initial, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(initial),
            nn.ReLU(),
        )
        incoming = initial
        blocks = []
        for outgoing in config.channels:
            blocks.append(ResidualTemporalBlock(incoming, outgoing, config.kernel))
            incoming = outgoing
        self.blocks = nn.Sequential(*blocks)
        self.time_bins = config.time_bins
        self.head = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(incoming * (self.time_bins + 1), config.head_hidden),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.head_hidden, len(LABELS)),
        )

    def forward(self, mel):
        sequence = self.blocks(self.stem(self.frontend(mel)))
        ordered = F.adaptive_avg_pool1d(sequence, self.time_bins).flatten(1)
        return self.head(torch.cat((ordered, sequence.amax(dim=-1)), dim=1))


def create_model(config, architecture):
    if architecture == LEGACY_ARCH:
        return UltrasoundAdaptivePCENModel(config)
    if architecture == TEMPORAL_ARCH:
        return TemporalCommandModel(config)
    raise ValueError(f"Unknown command model architecture: {architecture}")
