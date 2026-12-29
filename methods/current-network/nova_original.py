"""Reproduce the Colab training definitions locally, without running Colab cells."""
import ast
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import tempfile

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio
from torchaudio import transforms as T

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/hey_nova"
OUT = ROOT / "outputs/hey_nova_v4_1"
SEED = 41
DEFINITIONS = "5f6d7ee540a5bc5af9fe4cce6464e2897f3c6f5f6fb531cb80c56a9ca55d51c7"


def notebook():
    src = "".join(json.loads((ROOT / "Hey_Nova.ipynb").read_text(encoding="utf-8"))["cells"][1]["source"])
    nodes = [n for n in ast.parse(src).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
    definitions = "\n".join(ast.get_source_segment(src, node) for node in nodes)
    # Pinned to the reviewed three classes and training function in both notebooks.
    if hashlib.sha256(definitions.encode()).hexdigest() != DEFINITIONS:
        raise ValueError("Notebook definitions changed. Review before running.")
    namespace = dict(os=os, torch=torch, nn=nn, F=F, Dataset=Dataset, DataLoader=DataLoader,
                     torchaudio=torchaudio, T=T)
    exec(compile(definitions, "Hey_Nova.ipynb", "exec"), namespace)
    return namespace


def speaker(path):
    if path.name.startswith("ElevenLabs"):
        return "Antonio"
    return re.sub(r"[-_]?\d+$", "", re.sub(
        r"^(?:hey_nova|hey_nola|hey_nina|hey_soda|hey_sara|OK_nova|super_nova|hi_nova|never|hello|nova|hey)_",
        "", path.stem))


def partition():
    with (DATA / "manifest.csv").open(encoding="utf-8") as file:
        paths = {DATA/r["relative_path"]:r["sha256"] for r in csv.DictReader(file)}
    assert len(paths) == 101 and set(paths) == set(DATA.glob("*/*.mp3"))
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == sha for p, sha in paths.items())
    rng = random.Random(SEED)
    excluded = set()
    for label, target in [("positive", 8), ("negative", 12)]:
        names = {speaker(p) for p in paths if p.parent.name == label}
        excluded.update(rng.sample(sorted(names-excluded), target-len(names & excluded)))
    return {p: ("held" if speaker(p) in excluded else "fit") for p in paths}


def fit(source, tag):
    torch.manual_seed(SEED)
    implementation = notebook()
    logs = io.StringIO()
    print("Training", tag, len(list(source.glob("*/*.mp3"))), flush=True)
    with redirect_stdout(logs):
        model = implementation["train_model"](dataset_path=str(source), epochs=15)
    print(logs.getvalue())
    model.eval()
    torch.save(model.state_dict(), OUT / (tag+".pth"))
    (OUT / (tag+".txt")).write_text(logs.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    split = partition()
    fit(DATA, "original")
    with (OUT / "split.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["path","speaker_proxy","evaluation_split"])
        for path, group in split.items():
            writer.writerow([path.relative_to(DATA).as_posix(), speaker(path), group])
    with tempfile.TemporaryDirectory() as folder:
        for path, group in split.items():
            if group == "fit":
                dest = Path(folder) / path.relative_to(DATA)
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(path.read_bytes())
        fit(Path(folder), "original_split")
