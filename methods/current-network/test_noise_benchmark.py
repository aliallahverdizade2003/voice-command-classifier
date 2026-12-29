"""Regression checks for the mono benchmark and training partitions."""
import unittest
from types import SimpleNamespace
import numpy as np

from dataset import LABELS, NEGATIVE, RATE, waveform
from finetune_pairs import read_split
from noise_benchmark import PROFILES, active_rms, add_deltas, cases, rms, summarize
from retrain import DATASET, OUTPUT
from train_robust import split_sources


class NoiseBenchmarkTests(unittest.TestCase):
    def test_snr_and_repeatability(self):
        rng = np.random.default_rng(42)
        audio = {str(i): rng.normal(0, .04, RATE // 2) for i in range(4)}
        audio["command"] = np.zeros(RATE)
        audio["command"][3200:9600] = .05
        rows = [dict(sample_id="command", label=LABELS[0])]
        negatives = [dict(sample_id=str(i), label=NEGATIVE) for i in range(4)]
        data = SimpleNamespace(audio=audio)
        clips = list(cases(data, rows, negatives))
        self.assertEqual(clips, list(cases(data, rows, negatives)))
        clean = audio["command"]
        for profile, snr, _, _, pcm in clips:
            if profile in PROFILES:
                noise = waveform(pcm) - clean
                measured = 20 * np.log10(active_rms(clean) / rms(noise))
                self.assertAlmostEqual(measured, snr, delta=.01)

    def test_distinct_failure_modes(self):
        a, b = LABELS[2:4]
        rows = [dict(profile="clean", snr_db=None, expected=a, prediction=p) for p in (a, b, NEGATIVE)]
        rows += [dict(profile="negative", snr_db=None, expected=NEGATIVE, prediction=p)
                 for p in (a, NEGATIVE)]
        (commands, negatives), _ = summarize(rows)
        self.assertEqual(commands["correct"], 1)
        self.assertEqual(commands["wrong_commands"], 1)
        self.assertEqual(commands["pair_swaps"], 1)
        self.assertEqual(commands["rejected_commands"], 1)
        self.assertEqual(negatives["wrong_commands"], 0)
        self.assertEqual(negatives["false_accept_rate"], .5)
        self.assertEqual(negatives["false_accepts"], 1)

    def test_comparison_requires_matching_inputs(self):
        baseline = dict(profile="mix4", snr_db=10, correct=8, wrong_commands=3,
                        rejected_commands=2, false_accepts=0)
        reference = dict(inputs_sha256="original", conditions=[baseline])
        current = [dict(baseline, correct=9, wrong_commands=2)]
        with self.assertRaisesRegex(ValueError, "different audio"):
            add_deltas(current, "changed", reference)
        add_deltas(current, "original", reference)
        self.assertEqual(current[0]["delta_correct"], 1)
        self.assertEqual(current[0]["delta_wrong_commands"], -1)

    def test_benchmark_sources_excluded_from_training(self):
        parts, _, _ = read_split(OUTPUT, DATASET)
        train, bank, reserved = split_sources(parts)
        self.assertEqual((len(train), len(bank), len(reserved)), (1824, 84, 16))
        self.assertTrue(all(row in train and row["label"] == NEGATIVE for row in bank))
        self.assertFalse(any(row in train for row in reserved))
        used = {row["sample_id"] for row in train + reserved + parts["validation"]}
        self.assertTrue(used.isdisjoint(row["sample_id"] for row in parts["test"] + parts["negative_check"]))


if __name__ == "__main__":
    unittest.main()
