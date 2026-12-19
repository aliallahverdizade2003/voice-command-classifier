"""Optional, in-memory speaker references for the three confusable command pairs."""
import base64
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from dataset import LABELS, RATE
import speech


PAIRS = ((LABELS[2], LABELS[3]), (LABELS[4], LABELS[5]), (LABELS[9], LABELS[10]))
OTHER = {x: y for a, b in PAIRS for x, y in ((a, b), (b, a))}
MAX_EXAMPLES = 30


class ProfileError(ValueError):
    pass


def distance(a, b):
    """DTW with the same relative time band and Euclidean costs as the batch lab."""
    costs = cdist(a, b)
    m, n = costs.shape
    previous = np.full(n + 1, np.inf)
    previous[0] = 0.
    for i, row in enumerate(costs, 1):
        left = max(1, int(n * (i/m - .28) + .5))
        right = min(n, int(n * (i/m + .28) + .5))
        # Prefix minima implement cumulative horizontal moves without a Python column loop.
        sums = np.cumsum(row[left-1:right])
        start = np.minimum(previous[left-1:right], previous[left:right+1])
        start[1:] -= sums[:-1]
        previous.fill(np.inf)
        previous[left:right+1] = sums + np.minimum.accumulate(start)
    return float(previous[-1]) / max(m, n)


@dataclass(frozen=True)
class Example:
    label: str
    repeat: int
    frames: np.ndarray
    fingerprint: bytes


def features(pcm):
    frames = speech.cepstra(pcm)
    if frames is None:
        return None
    return np.asarray(frames, dtype="<f4")


def parse(example):
    if not isinstance(example, dict):
        raise ProfileError("نمونهٔ نامعتبر است.")
    label, repeat, audio = (example.get(k) for k in ("label", "repeat", "audio"))
    if (not isinstance(label, str) or label not in OTHER or type(repeat) is not int
            or not 1 <= repeat <= 9999 or not isinstance(audio, str)):
        raise ProfileError("فقط فرمان‌های جفتیِ شماره‌دار را انتخاب کن.")
    try:
        pcm = base64.b64decode(audio, validate=True)
    except ValueError as exc:
        raise ProfileError("دادهٔ صوتی نامعتبر است.") from exc
    if not pcm or len(pcm) % 2 or len(pcm) > 6 * RATE * 2:
        raise ProfileError("هر نمونه باید یک فرمان و حداکثر ۶ ثانیه باشد.")
    frames = features(pcm)
    if frames is None:
        raise ProfileError("یکی از نمونه‌ها بیش از حد کوتاه یا ضعیف است.")
    return Example(label, repeat, frames, sha256(frames).digest()), pcm


class References:
    def __init__(self, examples):
        self.by_label = {}
        for example in examples:
            self.by_label.setdefault(example.label, []).append(example.frames)
        # A query far from this speaker's within-command spread gets no template vote.
        self.radius = {label: 1.35 * np.median([distance(a, b) for a, b in combinations(frames, 2)])
                       for label, frames in self.by_label.items()}

    def resolve(self, result, frames):
        """Use only the CNN's predicted family. Never turn silence or a negative into a command."""
        top = result["candidate"]
        if frames is None or top not in self.by_label:
            return result
        alternative = OTHER[top]
        if result["command"] is None and (
            result["runner_up"] != alternative or result["confidence"] + result["runner_confidence"] < .90
        ):
            return result
        matches = {label: sorted(distance(frames, ref) for ref in self.by_label[label])
                   for label in (top, alternative)}
        best = min(matches, key=lambda label: matches[label][0])
        first, second = matches[best][:2]
        rival = matches[OTHER[best]][0]
        if first > self.radius[best] or first >= .95 * rival or best == result["command"]:
            return result
        # Overriding an accepted command requires two closer recordings and a larger margin.
        if result["command"] and (second >= rival or first >= .85 * rival):
            return result
        return dict(result, command=best, uncertain=False, reason=None, via_templates=True)


class PersonalTemporal:
    """One immutable session profile. The underlying CNN and its scores are never rewritten."""
    def __init__(self, model, items):
        if not isinstance(items, list) or not 6 <= len(items) <= MAX_EXAMPLES:
            raise ProfileError("از هر طرف یک جفت دست‌کم ۳ نمونه و در مجموع حداکثر ۳۰ نمونه لازم است.")
        samples = [parse(item) for item in items]
        examples = [ref for ref, _ in samples]
        labels = {ref.label for ref in examples}
        rounds = {ref.repeat for ref in examples}
        keys = {(ref.label, ref.repeat) for ref in examples}
        if (len(rounds) < 3 or any(OTHER[label] not in labels for label in labels)
                or len(keys) != len(samples) or len(keys) != len(rounds) * len(labels)):
            raise ProfileError("دو طرف هر جفت باید حداقل سه تکرار با شماره‌های یکسان داشته باشند.")
        self.fingerprints = {ref.fingerprint for ref in examples}
        if len(self.fingerprints) != len(samples):
            raise ProfileError("صدای تکراری پیدا شد. برای هر نمونه یک ضبط جداگانه انتخاب کن.")
        digest = sha256(model.model_id.encode())
        for path in (Path(__file__), Path(speech.__file__)):
            digest.update(path.read_bytes())
        for ref in sorted(examples, key=lambda r: (r.label, r.fingerprint)):
            digest.update(ref.label.encode() + ref.fingerprint)
        self.model_id = digest.hexdigest()[:16]
        self.base = model
        self.label, self.threshold = model.label, model.threshold
        self.references = References(examples)
        # Exclude the entire repetition across all commands before measuring distances
        # or estimating a matching radius. Only the scorer sees the query's label.
        self.summary = dict(count=len(examples), commands=len(labels), rounds=len(rounds),
                            original=0, matched=0, wrong=0, rejected=0)
        for repeat in rounds:
            held_out = References([ref for ref in examples if ref.repeat != repeat])
            for ref, pcm in samples:
                if ref.repeat == repeat:
                    raw = model.predict(pcm, RATE)
                    decision = held_out.resolve(raw, ref.frames)["command"]
                    self.summary["original"] += int(raw["command"] == ref.label)
                    self.summary["matched"] += int(decision == ref.label)
                    self.summary["wrong"] += int(decision is not None and decision != ref.label)
                    self.summary["rejected"] += int(decision is None)

    def predict(self, pcm, samples_per_second, *, microphone=False):
        result = self.base.predict(pcm, samples_per_second, microphone=microphone)
        result["personal"] = True
        if samples_per_second != RATE or result["reason"] == "quiet":
            return result
        frames = features(pcm)
        if frames is not None and sha256(frames).digest() in self.fingerprints:
            raise ProfileError("این صدا جزو نمونه‌های شخصی است. برای آزمون یک ضبط تازه بده.")
        return self.references.resolve(result, frames)
