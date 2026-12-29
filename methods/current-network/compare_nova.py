"""Choose a V4.1 wake model on validation only, then evaluate unseen streams."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from far_field import FarPredictor
from hey_nova import WINDOW, WakeDetector
from nova_mixed import BANK, commands, trim
from nova_original import OUT, ROOT, partition
from streaming import Session

PROBE = BANK / "probe41"
CANDIDATES = ("original", "mixed")
SILENCE = bytes(25600)


def pcm(path):
    return subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                           "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
                          stdout=subprocess.PIPE, check=True).stdout


def load(paths):
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(pcm, paths))


def probe(split):
    paths = sorted(PROBE.glob(f"{split}-*.wav"))
    assert len(paths) == (120 if split == "valid" else 200)
    return [(int(p.stem[-1]), x) for p,x in zip(paths, load(paths))]


def check_speakers():
    ids = []
    for group in ("Piper", "Holdout", "Calibration"):
        ids.append({int(p.stem.split("-")[-1]) for p in BANK.glob(group+"-*.wav")})
    for group in ("valid", "test"):
        ids.append({int(p.stem.split("-")[1]) for p in PROBE.glob(group+"-*.wav")})
    assert list(map(len, ids)) == [300,40,60,60,100]
    assert len(set.union(*ids)) == sum(map(len, ids))


class Collect:
    def __init__(self):
        self.windows = []

    def score(self, data):
        self.windows.append(np.pad(data, (0, WINDOW-len(data))))
        return 0.


class Replay:
    def __init__(self, scores):
        self.scores = iter(scores)

    def score(self, data):
        return next(self.scores)


@torch.inference_mode()
def cache(detector, samples):
    # Score the same VAD windows once for all thresholds. Only the first wake matters.
    bank = []
    for label, x in samples:
        collector = Collect()
        Session(collector, None, "wake").feed(x + SILENCE)
        scores = []
        for i in range(0, len(collector.windows), 48):
            inputs = torch.from_numpy(np.stack(collector.windows[i:i+48]))
            scores.extend(detector.model(detector.mel(inputs)).softmax(1)[:,1].tolist())
        bank.append((label, x, scores))
    return bank


def confusion(detector, samples, threshold, cached=False, predictions=None):
    totals = dict(tp=0, fn=0, fp=0, tn=0)
    for label, x, *extra in samples:
        scorer = Replay(extra[0]) if cached else detector
        session = Session(scorer, None, "wake", wake=threshold)
        events = session.feed(x + SILENCE)["events"]
        fired = any(e["kind"] == "wake" for e in events)
        if predictions is not None:
            hit = next((e for e in events if e["kind"] == "wake"), None)
            predictions.append(dict(label=label, wake=int(fired), at=hit["at"] if hit else ""))
        key = ("tp" if fired else "fn") if label else ("fp" if fired else "tn")
        totals[key] += 1
    return totals


def tune(detector, valid, background):
    pairs = cache(detector, valid)
    other = cache(detector, background)
    curve = []
    for h in (.50,.60,.70,.75,.80,.85,.88,.90,.92,.94,.96,.98,.99):
        c = confusion(None, pairs, h, True)
        b = confusion(None, other, h, True)
        # One point of hard-negative false wakes costs as much as one point of recall.
        # Ordinary commands should almost never open a session.
        utility = c["tp"]/60 - c["fp"]/60 - 4*b["fp"]/len(other)
        curve.append(dict(wake=h, score=round(utility, 6), probe=c, command_fp=b["fp"]))
    return max(curve, key=lambda row: (row["score"], -row["probe"]["fp"], row["wake"])), curve


def choose():
    valid = probe("valid")
    negatives = [(0,x) for x in load(commands("validation"))]
    assert len(negatives) == 112
    report = {}
    for tag in CANDIDATES:
        detector = WakeDetector(OUT / (tag+".pth"))
        best, curve = tune(detector, valid, negatives)
        report[tag] = dict(best=best, curve=curve)
        print(tag, best, flush=True)
    tag = max(CANDIDATES, key=lambda name: report[name]["best"]["score"])
    path = OUT / (tag+".pth")
    picked = dict(model=tag, threshold=report[tag]["best"]["wake"],
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    save("validation", report)
    save("selected", picked)
    return report


def save(name, value):
    (OUT / (name+".json")).write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")


def active(x):
    y = trim(np.frombuffer(x,"<i2").astype(np.float32))
    return (y * 14500).astype("<i2").tobytes()


def chain(detector, h, positives, model, gain, freeze):
    correct = missed = extra = 0
    for sample in positives:
        prefix = SILENCE + active(sample)
        x = prefix + gain + SILENCE + freeze + bytes(192000)
        events = Session(detector, model, wake=h).feed(x)["events"]
        sequence = [e.get("command",e["kind"]) for e in events]
        correct += sequence == ["wake","04_increase_gain","06_freeze","timeout"]
        missed += "wake" not in sequence
        alone = Session(detector, model, wake=h).feed(prefix + SILENCE)["events"]
        extra += any(e["kind"]=="command" for e in alone)
    return dict(total=len(positives), exact=correct, no_wake=missed, false_command_on_wake_alone=extra)


def evaluate(report, tags):
    test = probe("test")
    negatives = [(0,x) for x in load(commands("test"))]
    background = [(0,x) for x in load(commands("negative_check"))]
    assert len(negatives)==112 and len(background)==29
    groups = partition()
    own = [(int(p.parent.name=="positive"), x) for p,x in zip(groups,load(groups))]
    held = [item for p,item in zip(groups,own) if groups[p]=="held"]
    model = FarPredictor()
    paths = commands("test")
    gain, freeze = [active(pcm(next(p for p in paths if p.parent.name==name and "_101." in p.name)))
                    for name in ("04_increase_gain","06_freeze")]
    for tag in tags:
        path = ROOT/"app/nova_demo.pth" if tag == "v4" else OUT/(tag+".pth")
        net = WakeDetector(path)
        h = .92 if tag == "v4" else report[tag]["best"]["wake"]
        split = net if tag=="v4" else WakeDetector(OUT/(tag+"_split.pth"))
        logs = []
        metrics = dict(threshold=h, original_full_replay=confusion(net,own,h))
        for key, group, files, detector, samples in (
            ("original_held", "held", [p for p in groups if groups[p]=="held"], split, held),
            ("fresh", "probe", sorted(PROBE.glob("test-*.wav")), net, test),
            ("commands", "commands", paths, net, negatives),
            ("other", "negative_check", commands("negative_check"), net, background),
        ):
            predictions = []
            metrics[key] = confusion(detector, samples, h, predictions=predictions)
            logs.extend(dict(group=group, name=path.name, **result)
                        for path, result in zip(files, predictions, strict=True))
        if tag == "mixed":
            with (OUT/"mixed_predictions.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=logs[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(logs)
            save("mixed_held_chain", chain(split,h,[x for label,x in held if label],model,gain,freeze))
        metrics["joined"] = chain(net,h,[x for label,x in test if label],model,gain,freeze)
        print(tag, metrics, flush=True)
        save("test_"+tag,metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--tags", nargs="+", default=[*CANDIDATES,"v4"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_speakers()
    report = json.loads((OUT/"validation.json").read_text()) if args.evaluate_only else choose()
    evaluate(report, args.tags)
