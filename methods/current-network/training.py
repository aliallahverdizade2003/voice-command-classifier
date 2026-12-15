"""Reproducible CNN ablations and validation-based checkpoint selection."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from dataset import LABELS, SEED, write_csv, write_json
from network import Experiment, fixed_waveform, mel_transform
from classifiers import LEGACY_ARCH, create_model


BASELINE = Experiment("baseline")
TUNED = Experiment("optimizer", optimizer="adamw", learning_rate=.0015, weight_decay=.001,
                   batch_size=16, early_stop=5, clip_gradient=2., smoothing=.03,
                   scheduler=True, epochs=20)
NOISE = replace(BASELINE, name="noise", augmentation="noise")
SPEC = replace(BASELINE, name="specaugment", augmentation="spec")
FEATURE = replace(BASELINE, name="feature_log_mel", feature="log_mel", crop="energy")
ARCH = replace(BASELINE, name="architecture", channels=(24, 48, 80), gru_hidden=40,
               controller_log=True, pooled_max=True, head_hidden=64, dropout=.35)
EXTRA = (
    replace(BASELINE, name="feature_fixed_pcen", feature="fixed_pcen", crop="energy"),
    replace(BASELINE, name="feature_energy_crop", crop="energy"),
    replace(BASELINE, name="audio_variation", crop="energy", augmentation="audio"),
    replace(BASELINE, name="feature_log_mel_64", feature="log_mel", n_mels=64, hop=240,
            n_fft=512, window=400, crop="energy"),
    replace(ARCH, name="architecture_log_mel", feature="log_mel", crop="energy", n_mels=64, hop=240),
    replace(TUNED, name="log_mel_robust", feature="log_mel", crop="energy",
            n_mels=64, hop=240, augmentation="noise_and_spec"),
    replace(TUNED, name="log_mel_spatiotemporal", feature="log_mel", crop="energy", n_mels=64,
            hop=240, channels=(24, 48, 80), head_hidden=96, frequency_bins=4, time_bins=3,
            pooled_max=True, dropout=.3),
    replace(TUNED, name="log_mel_spatiotemporal_aug", feature="log_mel", crop="energy", n_mels=64,
            hop=240, channels=(24, 48, 80), head_hidden=96, frequency_bins=4, time_bins=3,
            pooled_max=True, dropout=.3, augmentation="noise_and_spec"),
    replace(TUNED, name="log_mel_compact_long", feature="log_mel", crop="energy", n_mels=64, hop=320,
            channels=(24, 40, 64), head_hidden=96, frequency_bins=3, time_bins=4,
            pooled_max=True, dropout=.25, augmentation="spec", batch_size=24, epochs=38,
            early_stop=8, learning_rate=.0025, smoothing=.02, weight_decay=.0005),
    replace(TUNED, name="log_mel_temporal_gru", feature="log_mel", crop="energy", n_mels=64, hop=240,
            channels=(24, 48, 64), head_hidden=96, temporal_gru_hidden=48,
            dropout=.25, augmentation="spec", batch_size=24, epochs=34, early_stop=8,
            learning_rate=.002),
    replace(TUNED, name="adaptive_pcen_temporal_gru", crop="energy", n_mels=48, hop=320,
            channels=(24, 40, 64), controller_log=True, head_hidden=96, temporal_gru_hidden=40,
            dropout=.3, augmentation="spec", batch_size=24, epochs=29, early_stop=6,
            learning_rate=.002),
)
PROFILES = (BASELINE, TUNED, NOISE, SPEC, FEATURE, ARCH, *EXTRA)
LABEL_INDEX = {name: index for index, name in enumerate(LABELS)}


def model_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def fingerprint(config, data, splits):
    valid_part = [(label, tuple(row["sample_id"] for row in splits[label]))
                  for label in ("train", "validation")]
    saved = asdict(config)
    for key, default in (("frequency_bins", 1), ("time_bins", 1), ("temporal_gru_hidden", 0)):
        if saved[key] == default:
            del saved[key]
    return hashlib.sha256(json.dumps((saved, data.manifest_hash, valid_part),
                                     sort_keys=True).encode()).hexdigest()


def synthetic_noise(x):
    noise = torch.randn_like(x)
    if torch.rand(()) < .5:
        source = torch.fft.rfft(noise)
        frequency = torch.arange(len(source), device=noise.device).clamp_min(1)
        noise = torch.fft.irfft(source / frequency.sqrt(), n=len(noise))
    snr = float(torch.empty(()).uniform_(12., 25.))
    scale = x.square().mean().sqrt() / noise.square().mean().sqrt().clamp_min(1e-8)
    return (x + noise * scale * 10 ** (-snr / 20)).clamp(-1., 1.)


def audio_variation(x):
    """Mild speed, gain, shift, and room reflection using this recording only."""
    if torch.rand(()) < .5:
        speed = float(torch.empty(()).uniform_(.94, 1.06))
        x = F.interpolate(x[None, None], size=round(len(x) / speed),
                          mode="linear", align_corners=False)[0, 0]
        if len(x) < 48000:
            x = fixed_waveform(x)
        else:
            offset = (len(x) - 48000) // 2
            x = x[offset:offset+48000]
    gain = 10 ** (float(torch.empty(()).uniform_(-5, 5)) / 20)
    if torch.rand(()) < .35:
        delay = int(torch.randint(150, 500, ()).item())
        x = x + .18 * F.pad(x[:-delay], (delay, 0))
    shift = int(torch.randint(-320, 321, ()).item())
    if shift > 0:
        x = F.pad(x[:-shift], (shift, 0))
    elif shift < 0:
        x = F.pad(x[-shift:], (0, -shift))
    return (x * gain).clamp(-1., 1.)


class Recordings(Dataset):
    def __init__(self, data, rows, config, training):
        self.rows = rows
        self.mode = config.augmentation if training else "none"
        self.extract = mel_transform(config)
        self.wave = [fixed_waveform(torch.from_numpy(data.audio[row["sample_id"]]), config.crop)
                     for row in rows] if self.mode in {"noise", "audio", "noise_and_spec", "channel_and_spec"} else None
        self.features = None
        if self.wave is None:
            self.features = []
            for start in range(0, len(rows), 48):
                samples = torch.stack([fixed_waveform(torch.from_numpy(data.audio[row["sample_id"]]), config.crop)
                                       for row in rows[start:start+48]])
                self.features.extend(self.extract(samples).unbind(0))
        self.frequency_mask = torchaudio_frequency_mask(config.n_mels)
        self.time_mask = torch_time_mask()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.wave is None:
            mel = self.features[index]
        else:
            wave = self.wave[index]
            if torch.rand(()) < .7:
                if self.mode == "channel_and_spec":
                    wave = audio_variation(wave)
                    if torch.rand(()) < .5:
                        width = int(torch.randint(2, 5, ())) * 2 + 1
                        wave = F.avg_pool1d(wave[None, None], width, stride=1, padding=width // 2)[0, 0]
                    if torch.rand(()) < .6:
                        wave = synthetic_noise(wave)
                else:
                    wave = audio_variation(wave) if self.mode == "audio" else synthetic_noise(wave)
            mel = self.extract(wave)
        if self.mode in {"spec", "noise_and_spec", "channel_and_spec"} and torch.rand(()) < .75:
            mel = self.time_mask(self.frequency_mask(mel))
        return mel, LABEL_INDEX[self.rows[index]["label"]]


def torchaudio_frequency_mask(mels):
    import torchaudio.transforms as transforms
    return transforms.FrequencyMasking(max(2, round(.10 * mels)))


def torch_time_mask():
    import torchaudio.transforms as transforms
    return transforms.TimeMasking(22)


def class_support(rows):
    return torch.bincount(torch.tensor([LABEL_INDEX[r["label"]] for r in rows]),
                          minlength=len(LABELS)).float()


def make_loader(data, rows, config, training=False):
    randomizer = torch.Generator().manual_seed(SEED)
    dataset = Recordings(data, rows, config, training)
    sampler = None
    if training and config.balance == "sampler":
        counts = class_support(rows)
        weights = [1 / counts[LABEL_INDEX[r["label"]]] for r in rows]
        sampler = WeightedRandomSampler(weights, len(rows), replacement=True, generator=randomizer)
    return DataLoader(dataset, batch_size=config.batch_size, generator=randomizer,
                      shuffle=training and sampler is None, sampler=sampler, num_workers=0)


def make_loss(config, train_rows, device):
    weights = None
    if config.balance == "weights":
        counts = class_support(train_rows)
        weights = torch.where(counts > 0, counts.sum() / (counts.clamp_min(1) * (counts > 0).sum()), 0)
        weights = weights.to(device)

    def loss(logits, labels):
        cross = F.cross_entropy(logits, labels, weight=weights, reduction="none",
                                label_smoothing=config.smoothing)
        if config.focal_gamma:
            probs = logits.softmax(1).gather(1, labels[:, None]).squeeze(1)
            cross = cross * (1 - probs).pow(config.focal_gamma)
        return cross.mean()

    return loss


def validation_summary(truth, prediction):
    observed = np.unique(truth)
    return (
        float(accuracy_score(truth, prediction)),
        float(f1_score(truth, prediction, labels=observed, average="macro", zero_division=0)),
        float(recall_score(truth, prediction, labels=observed, average="macro", zero_division=0)),
    )


@torch.inference_mode()
def logits_for(model, loader, device):
    model.eval()
    logits, targets = [], []
    for mel, labels in loader:
        logits.append(model(mel.to(device)).cpu())
        targets.append(labels)
    return torch.cat(logits), torch.cat(targets)


def train_experiment(config, data, splits, output_dir, force=False, warm_start=None, *,
                     architecture=LEGACY_ARCH):
    target = output_dir / "experiments" / config.name
    target.mkdir(parents=True, exist_ok=True)
    identity = fingerprint(config, data, splits)
    if architecture != LEGACY_ARCH:
        identity = hashlib.sha256((identity + architecture).encode()).hexdigest()
    source_hash = None
    if warm_start is not None:
        source_hash = hashlib.sha256(Path(warm_start).read_bytes()).hexdigest()
        identity = hashlib.sha256((identity + source_hash).encode()).hexdigest()
    checkpoint_path = target / "best.pth"
    report_path = target / "summary.json"
    if not force and checkpoint_path.is_file() and report_path.is_file():
        saved = json.loads(report_path.read_text())
        if saved["signature"] == identity:
            return {**saved, "best_checkpoint": str(checkpoint_path)}

    seed_all()
    device = model_device()
    model = create_model(config, architecture).to(device)
    if warm_start is not None:
        source_weights = torch.load(warm_start, weights_only=True, map_location=device)
        model.load_state_dict(source_weights["model_state_dict"], strict=True)
    train = make_loader(data, splits["train"], config, training=True)
    valid = make_loader(data, splits["validation"], config)
    make_optimizer = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[config.optimizer]
    optimizer = make_optimizer(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=.5) if config.scheduler else None
    loss_fn = make_loss(config, splits["train"], device)
    history, best_key, best, stale = [], None, None, 0
    start = perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss, correct, total = 0., 0, 0
        for mel, labels in train:
            mel, labels = mel.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(mel)
            loss = loss_fn(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss in {config.name}, epoch {epoch}.")
            loss.backward()
            if config.clip_gradient:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_gradient)
            optimizer.step()
            count = len(labels)
            train_loss += loss.item() * count
            correct += (logits.detach().argmax(1) == labels).sum().item()
            total += count
        logits, targets = logits_for(model, valid, device)
        validation_loss = float(F.cross_entropy(logits, targets))
        acc, macro_f1, balanced = validation_summary(targets.numpy(), logits.argmax(1).numpy())
        row = dict(experiment=config.name, epoch=epoch, train_loss=train_loss / total,
                   train_accuracy=correct / total, validation_loss=validation_loss,
                   validation_accuracy=acc, validation_macro_f1=macro_f1,
                   validation_balanced_accuracy=balanced, learning_rate=optimizer.param_groups[0]["lr"],
                   elapsed_seconds=perf_counter() - start)
        history.append(row)
        key = (acc, -epoch) if config.name == "baseline" else (acc, macro_f1, -validation_loss)
        if best_key is None or key > best_key:
            best, best_key, stale = row, key, 0
            pending = checkpoint_path.with_suffix(".tmp")
            torch.save({
                "model_state_dict": model.state_dict(), "class_names": list(LABELS),
                "sample_rate": 16000, "duration": 3.0, "architecture": architecture,
                "config": asdict(config), "signature": identity, "epoch": epoch,
            }, pending)
            pending.replace(checkpoint_path)
        else:
            stale += 1
        print(f"{config.name} {epoch:2}/{config.epochs} train={row['train_accuracy']:.2%} "
              f"validation={acc:.2%} loss={validation_loss:.4f}", flush=True)
        if schedule:
            schedule.step(validation_loss)
        if config.early_stop and stale >= config.early_stop:
            break

    write_csv(target / "history.csv", history)
    summary = {
        "config": asdict(config), "signature": identity, "best": best,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "training_seconds": perf_counter() - start,
        "best_checkpoint": str(checkpoint_path),
        "device": str(device), "epochs_executed": len(history),
        "initialized_from_sha256": source_hash,
    }
    write_json(report_path, summary)
    return summary


def validation_rank(experiment):
    values = experiment["best"]
    return (values["validation_macro_f1"], values["validation_balanced_accuracy"],
            values["validation_accuracy"], -experiment["parameter_count"])


def combination(results):
    """Combine the best validated change in each family, keeping the baseline as an option."""
    groups = {
        "opt": ({"baseline", "optimizer"}, ("optimizer", "learning_rate", "weight_decay", "batch_size",
                                           "early_stop", "clip_gradient", "smoothing", "scheduler", "epochs")),
        "augmentation": ({"baseline", "noise", "specaugment", "audio_variation"}, ("augmentation",)),
        "feature": ({"baseline", "feature_log_mel", "feature_fixed_pcen", "feature_energy_crop", "feature_log_mel_64"},
                    ("feature", "n_mels", "crop", "n_fft", "window", "hop")),
        "architecture": ({"baseline", "architecture"}, ("channels", "kernel", "gru_hidden", "gru_layers",
                                                        "bidirectional", "controller_log", "pooled_max",
                                                        "head_hidden", "dropout")),
    }
    changes = {}
    choices = {}
    for family, (names, keys) in groups.items():
        best = max((r for r in results if r["config"]["name"] in names), key=validation_rank)
        choices[family] = best["config"]["name"]
        changes.update({key: best["config"][key] for key in keys})
    return replace(BASELINE, name="combined", **changes), choices
