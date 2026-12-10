"""Flag high waveform similarity under gain changes or time alignment."""
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import resample_poly

from dataset import RATE, write_json


def review_similar_waveforms(data, output_dir):
    rate = 1000
    threshold = .98
    grouped = defaultdict(list)
    for row in data.rows:
        x = resample_poly(data.audio[row["sample_id"]], rate, RATE)
        peaks = np.flatnonzero(np.abs(x) > max(.002, .05 * float(np.abs(x).max())))
        if not len(peaks):
            continue
        x = x[peaks[0]:peaks[-1] + 1]
        if len(x) < rate // 2:
            continue
        x = x - x.mean()
        norm = np.linalg.norm(x)
        if norm > 0:
            grouped[row["label"]].append((row, x / norm))

    pairs = []
    compared = 0
    for items in grouped.values():
        longest = max(len(x) for _, x in items)
        bins = next_fast_len(2 * longest - 1)
        spectra = [rfft(x, n=bins) for _, x in items]
        for (i, (a, x)), (j, (b, y)) in combinations(enumerate(items), 2):
            if min(len(x), len(y)) / max(len(x), len(y)) < .90:
                continue
            compared += 1
            peak = float(np.abs(irfft(spectra[i] * spectra[j].conjugate(), n=bins)).max())
            if peak >= threshold:
                pairs.append({
                    "first": a["sample_id"], "second": b["sample_id"],
                    "same_session": a["session_id"] == b["session_id"],
                    "similarity": min(1., peak),
                })
    result = {"scope": "same-class clips with similar active duration",
              "rate_hz": rate, "threshold": threshold, "pairs_compared": compared,
              "flagged_pairs": pairs, "manifest_sha256": data.manifest_hash}
    write_json(output_dir / "near_duplicate_audit.json", result)
    return result
