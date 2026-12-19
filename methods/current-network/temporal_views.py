"""Small timing offsets at inference for the fixed-PCEN temporal network only."""
import torch
from torch.nn import functional as F


OFFSETS = (0, -5, 5, -12, 12, -2, 2, -9, 9)


def shifted(mel, frames):
    """Shift a mel spectrogram without wrapping the end of the command to the start."""
    if frames > 0:
        return F.pad(mel[..., :-frames], (frames, 0))
    if frames < 0:
        return F.pad(mel[..., -frames:], (0, -frames))
    return mel


def view_logits(model, mel, offsets):
    """Return one vector of class logits per view and per clip."""
    batch = torch.cat([shifted(mel, offset) for offset in offsets])
    return model(batch).reshape(len(offsets), len(mel), -1)
