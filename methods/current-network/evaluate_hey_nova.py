"""Verify the original Hey Nova audio and replay V4's wake gate without training."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from hey_nova import WakeDetector

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/hey_nova"
sys.path.insert(0, str(ROOT / "app"))
from streaming import Session, END_GAP, FRAME


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def decode(row):
    path = DATA / row["relative_path"]
    if path.parent not in (DATA / "positive", DATA / "negative"):
        raise ValueError(f"Unexpected path {path}")
    if int(row["label"]) != int(path.parent.name == "positive"):
        raise ValueError(f"Label mismatch for {path}")
    if digest(path.read_bytes()) != row["sha256"]:
        raise ValueError(f"File mismatch for {path}")
    pcm = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path),
                          "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
                         check=True, stdout=subprocess.PIPE).stdout
    if not pcm:
        raise ValueError(f"Empty clip {path}")
    return pcm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "app/nova_demo.pth")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    detector = WakeDetector(args.weights)
    with (DATA / "manifest.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    listed = {row["relative_path"] for row in rows}
    if len(listed) != len(rows) or listed != {p.relative_to(DATA).as_posix() for p in DATA.glob("*/*.mp3")}:
        raise ValueError("Manifest and dataset do not match")
    groups = defaultdict(list)
    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row, pcm in zip(rows, pool.map(decode, rows)):
            groups[digest(pcm)].append(row["relative_path"])
            one_shot = detector.score(np.frombuffer(pcm, "<i2").astype(np.float32)/32768)
            session = Session(detector, None, mode="wake")
            events = session.feed(pcm + bytes((END_GAP+1)*FRAME*2))["events"]
            records.append(dict(path=row["relative_path"], label=int(row["label"]),
                                clip_70=one_shot > .7,
                                stream=any(e["kind"] == "wake" for e in events)))

    def count(mode, samples):
        return {key: sum(r[mode] == predicted and r["label"] == actual for r in samples)
                for key, actual, predicted in (("tp",1,True), ("fn",1,False),
                                               ("tn",0,False), ("fp",0,True))}

    unique = [r for r in records if r["path"] in {paths[0] for paths in groups.values()}]
    result = dict(weights=args.weights.name, sha256=digest(args.weights.read_bytes()),
                  files=len(rows), unique_pcm=len(groups), duplicate_groups=[g for g in groups.values() if len(g)>1],
                  clip_70=count("clip_70", records), stream=count("stream", records),
                  stream_unique=count("stream", unique),
                  stream_errors=[r["path"] for r in records if r["stream"] != r["label"]])
    report = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(report, encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
