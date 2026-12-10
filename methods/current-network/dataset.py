"""Audit and partition the project's existing audio archive."""
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import wave
from zipfile import ZipFile

import numpy as np


RATE = 16000
NEGATIVE = "14_negative"
COMMANDS = (
    "00_capture_image", "01_capture_cine", "02_increase_depth",
    "03_decrease_depth", "04_increase_gain", "05_decrease_gain", "06_freeze",
    "07_toggle_auto_gain", "08_center_guide", "09_color_doppler",
    "10_power_doppler", "11_needle_enhance", "12_b_mode", "13_m_mode",
)
LABELS = (*COMMANDS, NEGATIVE)
SEED = 42


@dataclass
class ArchiveData:
    manifest_hash: str
    audio: dict
    rows: list
    summary: dict


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
    pending.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def locate_archive(start=None):
    """Support the repository root, an inner working directory or a Colab upload."""
    start = Path(start or Path.cwd()).resolve()
    for parent in (start, *start.parents):
        for candidate in (parent / "dataset_real_test_v1.zip", parent / "datasets/dataset_real_test_v1.zip"):
            if candidate.is_file():
                return candidate
    raise FileNotFoundError("Set DATASET_ZIP to the project's dataset_real_test_v1.zip.")


def pcm_info(audio_file):
    with wave.open(io.BytesIO(audio_file)) as wav:
        channels, sample_width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
        frames = wav.getnframes()
        data = wav.readframes(frames)
    if not frames or len(data) != frames * channels * sample_width:
        raise ValueError("Empty or truncated waveform.")
    if (channels, sample_width, rate) != (1, 2, RATE):
        raise ValueError(f"Expected mono 16-bit PCM at {RATE} Hz, got {(channels, sample_width, rate)}.")
    return data, channels, sample_width * 8, rate


def waveform(pcm):
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


def trimmed_fingerprint(pcm):
    """Detect exact matches after removing low-amplitude boundary samples."""
    samples = np.frombuffer(pcm, dtype="<i2")
    keep = np.flatnonzero(np.abs(samples.astype(np.int32)) > 64)
    trimmed = samples[keep[0]:keep[-1] + 1] if len(keep) else samples
    return sha(trimmed.tobytes())


def audit_archive(path, output_dir):
    audio = {}
    audit = []
    with ZipFile(path) as archive:
        names = archive.namelist()
        manifests = [name for name in names if PurePosixPath(name).name == "manifest.csv"]
        if len(manifests) != 1 or len(names) != len(set(names)):
            raise ValueError("Expected one manifest and unique ZIP entries.")
        manifest = archive.read(manifests[0])
        prefix = manifests[0].removesuffix("manifest.csv")
        rows = list(csv.DictReader(io.StringIO(manifest.decode("utf-8-sig"))))
        ids = {row["sample_id"] for row in rows}
        if len(ids) != len(rows):
            raise ValueError("Duplicate sample IDs in the manifest.")
        represented = {prefix + row["relative_path"] for row in rows if row["relative_path"]}
        audio_names = {n for n in names if n.lower().endswith(".wav")}
        if represented != audio_names:
            raise ValueError("WAV entries and manifest paths differ.")
        if path.name != "dataset_real_test_v1.zip":
            raise ValueError("Use the designated dataset_real_test_v1.zip archive.")
        for row in rows:
            identity = row["sample_id"]
            label = row["label"]
            status = row["status"]
            if label not in LABELS or status not in {"ok", "duplicate", "near_silent"}:
                raise ValueError(f"Unexpected label or state for {identity}.")
            item = {**{k: row[k] for k in (
                "sample_id", "label", "session_id", "status", "relative_path", "source_sha256",
                "duplicate_of")},
                "pcm_sha256": "", "trim_sha256": "", "sample_rate": None, "channels": None,
                "bit_depth": None, "duration_seconds": None, "peak_dbfs": None, "rms_dbfs": None,
                "clipped_samples": None, "audit_state": "", "reason": ""}
            rel = PurePosixPath(row["relative_path"])
            if status == "duplicate":
                if row["duplicate_of"] not in ids or row["relative_path"]:
                    raise ValueError(f"Broken duplicate reference: {identity}")
                item.update(audit_state="manifest_duplicate", reason="Original byte-identical repeat")
            elif rel.is_absolute() or ".." in rel.parts or not row["relative_path"]:
                raise ValueError(f"Invalid audio path: {identity}")
            else:
                try:
                    pcm, channels, bit_depth, rate = pcm_info(archive.read(prefix + rel.as_posix()))
                    if sha(pcm) != row["pcm_sha256"]:
                        raise ValueError("PCM checksum mismatch")
                    x = waveform(pcm)
                    peak = float(np.max(np.abs(x)))
                    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
                    item.update(pcm_sha256=sha(pcm), trim_sha256=trimmed_fingerprint(pcm),
                                sample_rate=rate, channels=channels, bit_depth=bit_depth,
                                duration_seconds=round(len(x) / rate, 6),
                                peak_dbfs=20 * np.log10(max(peak, 1e-10)),
                                rms_dbfs=20 * np.log10(max(rms, 1e-10)),
                                clipped_samples=int(np.sum(np.abs(x) >= 32767 / 32768)))
                    if status == "near_silent":
                        item.update(audit_state="review", reason="Near-silent recording in archive review")
                    else:
                        if not row["session_id"]:
                            raise ValueError("Missing recording group")
                        item["audit_state"] = "eligible"
                        audio[identity] = x
                except (wave.Error, EOFError, ValueError) as error:
                    item.update(audit_state="unreadable", reason=str(error))
            audit.append(item)
    eligible = [r for r in audit if r["audit_state"] == "eligible"]
    audio_rows = [r for r in audit if r["duration_seconds"] is not None]
    if not eligible:
        raise ValueError("The audit found no eligible recordings.")
    exact_pcm = Counter(row["pcm_sha256"] for row in eligible)
    trim = Counter(row["trim_sha256"] for row in eligible)
    class_counts = {k: 0 for k in LABELS}
    class_counts.update(Counter(row["label"] for row in eligible))
    duration = [r["duration_seconds"] for r in audio_rows]
    rms_levels = [r["rms_dbfs"] for r in audio_rows]
    observed = [count for count in class_counts.values() if count]
    summary = {
        "source": path.name, "archive_sha256": sha(path.read_bytes()),
        "manifest_sha256": sha(manifest), "manifest_rows": len(rows),
        "wav_entries": len(audio_names), "audited_wav": len(audio_rows),
        "audit_counts": dict(Counter(r["audit_state"] for r in audit)),
        "eligible": len(eligible), "eligible_by_class": class_counts,
        "eligible_groups": len({r["session_id"] for r in eligible}),
        "sample_rates_hz": dict(Counter(r["sample_rate"] for r in audio_rows)),
        "channels": dict(Counter(r["channels"] for r in audio_rows)),
        "bits_per_sample": dict(Counter(r["bit_depth"] for r in audio_rows)),
        "duration_seconds": {"min": min(duration), "median": float(np.median(duration)), "max": max(duration)},
        "longer_than_three_seconds": sum(r["duration_seconds"] > 3 for r in eligible),
        "rms_dbfs": {"min": min(rms_levels), "median": float(np.median(rms_levels)), "max": max(rms_levels)},
        "files_with_full_scale_samples": sum(r["clipped_samples"] > 0 for r in audio_rows),
        "extra_exact_pcm_repeats": sum(v - 1 for v in exact_pcm.values()),
        "extra_equal_after_boundary_trim": sum(v - 1 for v in trim.values()),
        "observed_class_min": min(observed),
        "observed_class_max": max(observed),
        "label_origin": "Archive manifest. Voice identity and human-reviewed transcripts are unavailable.",
    }
    write_json(output_dir / "dataset_audit.json", summary)
    write_csv(output_dir / "dataset_audit.csv", audit)
    return ArchiveData(summary["manifest_sha256"], audio, eligible, summary)


def partition(data, allow_repartition=False):
    """The repository's historical benchmark is never repurposed by default."""
    if not allow_repartition:
        raise PermissionError("The archive was reserved for testing. Explicit approval is required "
                              "before creating a new train/validation/test protocol.")

    parent = {r["session_id"]: r["session_id"] for r in data.rows}

    def leader(node):
        while parent[node] != node:
            node = parent[node]
        return node

    owners = {}
    for row in data.rows:
        for fingerprint in (row["pcm_sha256"], row["trim_sha256"], row["source_sha256"]):
            if fingerprint:
                previous = owners.setdefault(fingerprint, row["session_id"])
                first, second = sorted((leader(previous), leader(row["session_id"])))
                parent[second] = first

    groups = defaultdict(list)
    for row in data.rows:
        groups[leader(row["session_id"])].append(row)
    keys = sorted(groups)
    active = [label for label in LABELS if data.summary["eligible_by_class"][label]]
    counts = np.asarray([[sum(r["label"] == label for r in groups[k]) for label in active] for k in keys])
    if len(keys) < 3 or (counts > 0).sum(axis=0).min() < 3:
        raise ValueError("At least three independent groups per observed class are required.")
    rng = np.random.default_rng(SEED)
    chunks = max(1, round(len(keys) * .15))
    target = np.asarray([.7, .15, .15])
    best = None
    for _ in range(2500):
        shuffled = rng.permutation(len(keys))
        parts = (shuffled[2 * chunks:], shuffled[:chunks], shuffled[chunks:2 * chunks])
        actual = np.asarray([counts[r].sum(axis=0) for r in parts])
        if (actual == 0).any():
            continue
        error = float(np.abs((actual / actual.sum(axis=0)) - target[:, None]).mean())
        if best is None or error < best[0]:
            best = (error, parts)
    if best is None:
        raise ValueError("Could not make a valid group-disjoint three-way split.")
    return {
        split: [
            {"sample_id": row["sample_id"], "label": row["label"], "session_id": row["session_id"],
             "duplicate_group": keys[i], "split": split}
            for i in indices for row in groups[keys[i]]
        ]
        for split, indices in zip(("train", "validation", "test"), best[1], strict=True)
    }


def prepare_study(data, study_dir, output_dir, allow_repartition=False):
    """Make a reusable dataset view whose PCM is generated locally from the source ZIP."""
    proposed = partition(data, allow_repartition)
    if {r["sample_id"] for rows in proposed.values() for r in rows} != data.audio.keys():
        raise ValueError("The study split must use every eligible recording exactly once.")
    split_file = study_dir / "dataset_split.csv"
    manifest_file = study_dir / "dataset_summary.json"
    flat = [row for rows in proposed.values() for row in rows]
    if split_file.exists() and manifest_file.exists():
        with split_file.open(newline="", encoding="utf-8") as file:
            recorded = list(csv.DictReader(file))
        if recorded != flat:
            raise ValueError("Existing study split differs from the seeded source split.")
        if json.loads(manifest_file.read_text())["source_manifest_sha256"] != data.manifest_hash:
            raise ValueError("Existing study split was made from another audio manifest.")
    else:
        write_csv(split_file, flat)
        write_json(manifest_file, {
            "source": data.summary["source"],
            "source_manifest_sha256": data.manifest_hash,
            "seed": SEED,
            "repartition_historical_test": True,
            "split": {name: {"clips": len(rows), "sessions": len({r["session_id"] for r in rows}),
                             "commands": dict(Counter(r["label"] for r in rows))}
                      for name, rows in proposed.items()},
        })
    write_csv(output_dir / "dataset_split.csv", flat)

    # Read the study copy for training. Check its checksum against the original PCM.
    source = {r["sample_id"]: r for r in data.rows}
    for row in flat:
        identity = row["sample_id"]
        path = study_dir / "audio" / row["split"] / row["label"] / f"{identity}.wav"
        original_pcm = np.round(data.audio[identity] * 32768).astype("<i2").tobytes()
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_suffix(".tmp")
            with wave.open(str(pending), "wb") as file:
                file.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                file.writeframes(original_pcm)
            pending.replace(path)
        pcm, *_ = pcm_info(path.read_bytes())
        if sha(pcm) != source[identity]["pcm_sha256"]:
            raise ValueError(f"Study WAV differs from its manifest: {path}")
        data.audio[identity] = waveform(pcm)
    return proposed
