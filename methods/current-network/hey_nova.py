"""16 kHz, 1.5 s binary classifier compatible with Hey_Nova.ipynb."""
import numpy as np
import torch
from torch import nn

from network import AdaptivePCEN, Experiment, mel_transform

CONFIG = Experiment(name="hey_nova")
WINDOW = 24000


class HeyNova(nn.Module):
    def __init__(self):
        super().__init__()
        self.apcen = AdaptivePCEN(CONFIG)
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 2)
        self.dropout = nn.Dropout(.3)

    def forward(self, mel):
        x = self.apcen(mel).unsqueeze(1)
        x = self.pool(self.bn1(self.conv1(x)).relu())
        x = self.pool(self.bn2(self.conv2(x)).relu())
        x = self.pool(self.bn3(self.conv3(x)).relu())
        return self.fc(self.dropout(self.global_pool(x).flatten(1)))


class WakeDetector:
    def __init__(self, path):
        self.model = HeyNova()
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model.eval()
        self.mel = mel_transform(CONFIG)

    @torch.inference_mode()
    def score(self, samples):
        x = torch.zeros(WINDOW)
        data = torch.from_numpy(np.asarray(samples[:WINDOW], dtype=np.float32))
        x[:len(data)] = data
        p = self.model(self.mel(x)[None]).softmax(1)[0, 1].item()
        if not np.isfinite(p):
            raise ValueError("Invalid wake score")
        return p
