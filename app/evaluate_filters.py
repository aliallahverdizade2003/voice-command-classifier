"""Replay the published command split and separate negative check. No fitting or tuning."""
import csv
import hashlib
import json
import subprocess

from local_app import HERE, PROJECT, RATE, bench, filter_pcm, load_models, predict_all, torch
from dataset import LABELS, NEGATIVE, pcm_info

DATASET = PROJECT / "datasets/Ultrasound_Voice_Dataset"
EVALUATION = PROJECT / "outputs/current_network_v2/evaluation"


def recordings():
    with (EVALUATION / "dataset_audit.csv").open(encoding="utf-8-sig") as src:
        hashes = {r["sample_id"]: r["source_sha256"] for r in csv.DictReader(src)}
    with (EVALUATION / "dataset_split.csv").open(encoding="utf-8-sig") as src:
        for row in csv.DictReader(src):
            if row["split"] not in ("test", "negative_check"):
                continue
            path = DATASET / row["sample_id"]
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != hashes[row["sample_id"]]:
                raise ValueError(f"Dataset mismatch: {path.name}")
            if row["label"] == NEGATIVE:
                pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                                               "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"])
            else:
                pcm = pcm_info(content)[0]
            yield row["label"], pcm


def main():
    torch.set_num_threads(1)
    models = load_models()
    items = list(recordings())
    profiles = {}
    for profile in ("raw", *bench.PROFILES):
        matrices = bench.empty_matrices()
        for label, pcm in items:
            audio = pcm if profile == "raw" else filter_pcm(pcm, set(profile.split("-")))
            bench.score(matrices, label, predict_all(models, audio))
        profiles[profile] = matrices
        print(profile, {key: bench.summary(m) for key, m in matrices.items()}, flush=True)
    data = dict(labels=LABELS, ids={k: m.model_id for k, m in models.items()}, profiles=profiles)
    (HERE / "reference.json").write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
