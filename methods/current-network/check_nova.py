"""Reproducible local streaming checks. Not a real-world estimate of detector accuracy."""
import csv
import json
from time import perf_counter

from scipy.io import wavfile
import numpy as np
import torch

from far_field import FarPredictor
from hey_nova import WakeDetector
from streaming import Session
from train_nova_demo import clip, DATA, ROOT, FIXTURES


def pcm(x):
    return (np.clip(x, -1, .99996)*32768).astype("<i2").tobytes()


def main():
    torch.set_num_threads(1)
    detector = WakeDetector(ROOT / "app/nova_demo.pth")
    model = FarPredictor()

    def run(x, mode="assistant"):
        return Session(detector, model, mode).feed(pcm(np.r_[x, silence]))["events"]

    silence = np.zeros(12800)
    report = {}
    files = sorted(p for p in FIXTURES.glob("Mark-*.wav") if "demo" not in p.name)
    assert files, "Generate local fixtures with nova_voices.ps1"
    for kind, bank in [("mark", files), ("piper", sorted(FIXTURES.glob("Holdout-*.wav")))]:
        for positive in (True, False):
            group = [p for p in bank if (int(p.stem.split("-")[1]) < 3) == positive]
            detected = [p.name for p in group if any(e["kind"] == "wake" for e in
                        run(clip(p)*.45, "wake"))]
            report[kind + ("_positive" if positive else "_negative")] = dict(
                total=len(group), triggered=len(detected), files=detected)
    print({k: (v["triggered"], v["total"]) for k,v in report.items()}, flush=True)
    with (ROOT / "outputs/current_network_v2/evaluation/dataset_split.csv").open() as f:
        split = list(csv.DictReader(f))
        rows = [r for r in split if r["split"] == "test" and r["series"] == "real"]
    from retrain import decode
    raw = [np.frombuffer(decode(DATA / r["sample_id"], "ffmpeg"), "<i2") / 32768 for r in rows]
    start = perf_counter()
    false_wakes, correct, rejected, direct = [], 0, 0, 0
    latency = []
    for row, x in zip(rows, raw):
        if any(e["kind"] == "wake" for e in run(x, "wake")):
            false_wakes.append(row["sample_id"])
        direct += model.predict(pcm(x))["command"] == row["label"]
        events = run(x, "commands")
        latency.extend(e["ms"] for e in events if "ms" in e)
        results = [e.get("command") for e in events]
        correct += results == [row["label"]]
        rejected += not any(results)
    report["commands"] = dict(total=len(rows), false_wakes=false_wakes, correct=correct,
                              no_accept=rejected, direct=direct, median_ms=float(np.median(latency)),
                              elapsed=round(perf_counter()-start, 2))
    print(report["commands"], flush=True)
    for name in ("Mark-0--1", "David-0--1", "Zira-0--1"):
        wake = clip(FIXTURES / (name+".wav"))*.45
        gain, freeze = (clip(DATA / rows[i]["sample_id"])*.45 for i in [4, 6])
        x = np.concatenate([silence, wake, gain, silence, freeze, np.zeros(96000), gain])
        wavfile.write(FIXTURES / (name+"-stream-demo.wav"), 16000, np.frombuffer(pcm(x), "<i2"))
        report[name] = run(x)
        print(name, report[name], flush=True)
    # Vary the wake speaker with a fixed pair of real commands and no inserted pause.
    cases = sorted(p for p in FIXTURES.glob("Holdout-*.wav") if int(p.stem.split("-")[1]) < 3)
    chains, misses, spurious = 0, 0, 0
    for path in cases:
        wake = clip(path)*.45
        alone = run(np.r_[silence, wake, np.zeros(96000)])
        spurious += any(e["kind"] == "command" for e in alone)
        sequence = run(np.r_[silence, wake, gain, silence, freeze, np.zeros(96000)])
        misses += not any(e["kind"] == "wake" for e in sequence)
        chains += [e.get("command", e["kind"]) for e in sequence] == [
            "wake", "04_increase_gain", "06_freeze", "timeout"]
    report["joined"] = dict(total=len(cases), exact=chains, no_wake=misses,
                            wake_alone_false_commands=spurious)
    print(report["joined"], flush=True)
    negatives = [r for r in split if r["split"] == "negative_check"]
    alarms = 0
    for row in negatives:
        x = np.frombuffer(decode(DATA / row["sample_id"], "ffmpeg"), "<i2") / 32768
        alarms += any(e["kind"] == "wake" for e in run(x, "wake"))
    report["negative_check"] = dict(total=len(negatives), triggered=alarms)
    print(report["negative_check"])
    (FIXTURES / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
