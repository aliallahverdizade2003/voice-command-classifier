"""Fine-tune a V3.1 temporal network on low-contrast, distant commands."""
import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from dataset import RATE, sha, write_csv, write_json
from far_field import ARCH, DEST, LOW_CONTRAST_DB, AttentiveTemporal, EnhancedMel
from field_audio import FIELD, load_bank, noise_clip
from finetune_pairs import read_split
from finetune_temporal import augment, infer, objective, targets
from network import Experiment
from noise_benchmark import pcm16
from retrain import DATASET, OUTPUT
from train_field import DEST as V31, contrast, draw, prepared
from train_robust import NEG_INDEX, OFFSETS, split_sources
from train_temporal import populate
from training import seed_all


SOURCE = V31 / "model/noisy/best_model.pth"


def backgrounds(bank, rng, count):
    for i in range(count):
        group = bank["hospital" if i % 2 else "crowd"]
        _, _, clip = noise_clip(rng, group, int(rng.uniform(1, 3)*RATE))
        yield pcm16(clip * 10**(rng.uniform(-43, -22)/20)), NEG_INDEX


def training_examples(data, rows):
    bank = load_bank("train")
    rng = np.random.default_rng(3200)
    for repeat in range(4):
        group = rows if repeat < 2 else [r for r in rows if r["series"] == "real"]
        for row, y in zip(group, targets(group).tolist()):
            cm = rng.uniform(40, 100) if repeat == 0 else rng.uniform(60, 100)
            snr = rng.uniform(15, 21) if repeat == 0 else rng.uniform(9, 15)
            kind = "hospital" if rng.random() < .55 else "crowd"
            yield draw(rng, bank, data.audio[row["sample_id"]], cm, snr, kind), y
    yield from backgrounds(bank, rng, 336)


def validation_examples(data, rows):
    bank = load_bank("validation")
    rng = np.random.default_rng(3201)
    for kind in bank:
        for i, (row, y) in enumerate(zip(rows, targets(rows).tolist())):
            x = data.audio[row["sample_id"]]
            yield draw(rng, bank, x, (60, 80, 100)[i % 3], 12, kind), y
            yield draw(rng, bank, x, 80, 20, kind), y
    yield from backgrounds(bank, rng, 96)


def features(examples, frontend, validation=False):
    waves, labels, batches = [], [], []
    for pcm, y in examples:
        if validation and contrast(pcm) >= LOW_CONTRAST_DB:
            continue
        waves.append(prepared(pcm))
        labels.append(y)
        if len(waves) == 48:
            batches.append(frontend(torch.stack(waves)))
            waves.clear()
    if waves:
        batches.append(frontend(torch.stack(waves)))
    return torch.cat(batches), torch.tensor(labels)


@torch.no_grad()
def validate(net, valid, truth, epoch):
    logits = infer(net.eval(), valid, OFFSETS).mean(0)
    records = []
    for temperature in (.6, .7, .8, .9, 1., 1.1, 1.2):
        prob, pred = (logits / temperature).softmax(1).max(1)
        pred[prob < .70] = NEG_INDEX
        accepted = pred != NEG_INDEX
        hits = int((accepted & (pred == truth)).sum())
        false = int((accepted & (truth == NEG_INDEX)).sum())
        wrong = int((accepted & (pred != truth)).sum()) - false
        records.append(dict(epoch=epoch, temperature=temperature, correct=hits, wrong=wrong,
                            false_accepts=false, score=hits - 2*wrong - 3*false))
    return max(records, key=lambda row: (row["score"], -row["wrong"], -row["false_accepts"]))


def fit(data, parts, output):
    if output.exists():
        raise FileExistsError("Choose a fresh --output directory.")
    torch.set_num_threads(3)
    seed_all()
    rows, _, _ = split_sources(parts)
    state = torch.load(SOURCE, map_location="cpu", weights_only=True)
    config = replace(Experiment(**state["config"]), name="temporal_far_v3_2",
                     epochs=10, learning_rate=.00055, augmentation="far_field_enhanced",
                     balance="double_general_quadruple_real_plus_background")
    net = AttentiveTemporal(config)
    inherited = net.load_state_dict(state["model_state_dict"], strict=False)
    if inherited.unexpected_keys or set(inherited.missing_keys) != {
        "frontend.params", *("attention." + k for k in net.attention.state_dict())
    }:
        raise ValueError(f"V3.1 transfer mismatch: {inherited}")
    frontend = EnhancedMel(config)
    if any(contrast(pcm16(data.audio[r["sample_id"]])) < LOW_CONTRAST_DB for r in parts["validation"]):
        raise ValueError("A clean validation command was routed to the far expert.")
    valid, truth = features(validation_examples(data, parts["validation"]), frontend, validation=True)
    print("Rendering distant commands and enhancing spectra", flush=True)
    inputs, labels = features(training_examples(data, rows), frontend)
    print("Training", len(labels), "Validation", len(truth), flush=True)
    opt = torch.optim.AdamW([
        dict(params=net.frontend.parameters(), lr=.008),
        dict(params=net.attention.parameters(), lr=.002),
        dict(params=list(net.stem.parameters()) + list(net.blocks.parameters()) + list(net.head.parameters()))
    ], lr=config.learning_rate, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, config.epochs, eta_min=.00005)
    ema = deepcopy(net).eval()
    history = []
    best = None
    for epoch in range(1, config.epochs + 1):
        net.train()
        total = 0.
        for ids in torch.randperm(len(labels)).split(config.batch_size):
            x = inputs[ids]
            if torch.rand(()) < .35:
                x = augment(x)
            loss = objective(net(x), labels[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), config.clip_gradient, error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(ids)
            with torch.no_grad():
                for dst, src in zip(ema.state_dict().values(), net.state_dict().values()):
                    if dst.is_floating_point():
                        dst.lerp_(src, .06)
                    else:
                        dst.copy_(src)
        schedule.step()
        record = validate(ema, valid, truth, epoch)
        record["train_loss"] = total / len(labels)
        history.append(record)
        print(record, flush=True)
        if best is None or record["score"] > best["score"]:
            best = record
            weights = deepcopy(ema.state_dict())
    provenance = dict(source_sha256=sha(SOURCE.read_bytes()), field_sha256=sha((FIELD/"sources.csv").read_bytes()),
                      manifest_sha256=data.manifest_hash, train_unique=len(rows), rendered=len(labels),
                      train_seed=3200, validation_seed=3201, selected=best,
                      validation_commands=int((truth != NEG_INDEX).sum()),
                      validation_negatives=int((truth == NEG_INDEX).sum()))
    state.update(architecture=ARCH, model_state_dict=weights, epoch=best["epoch"], config=asdict(config),
                 signature=sha(json.dumps(provenance, sort_keys=True).encode()))
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "v32"
        model = staging / "model"
        shutil.copytree(V31 / "model", model / "base")
        write_json(model / "routing.json", dict(contrast_db=LOW_CONTRAST_DB))
        path = model / "far/best_model.pth"
        path.parent.mkdir()
        torch.save(state, path)
        write_json(path.with_name("best_config.json"), dict(
            checkpoint_sha256=sha(path.read_bytes()), architecture=ARCH, best_epoch=best["epoch"],
            frontend="spectral_mask_learnable_pcen", temporal_attention=True, mel_offsets=OFFSETS,
            calibration=dict(threshold=.70, temperature=best["temperature"])))
        write_json(staging / "training/selection.json", provenance)
        write_csv(staging / "training/history.csv", history)
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    parts, lookup, data = read_split(OUTPUT, DATASET)
    populate(data, parts["train"] + parts["validation"], DATASET, lookup, "ffmpeg")
    fit(data, parts, args.output)
