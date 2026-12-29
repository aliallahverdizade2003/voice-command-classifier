"""Regression checks for the distance benchmark and clean/noisy routing."""
import unittest

import numpy as np

from dataset import RATE, waveform
from field_audio import DISTANCES, impulse, render, room, sources
from noise_benchmark import pcm16, rms
from train_field import CONTRAST_DB, contrast


class FieldTests(unittest.TestCase):
    def test_direct_path_delay_and_gain(self):
        scene = room(np.random.default_rng(42))
        for cm in DISTANCES:
            response = impulse(scene, cm)
            direct = np.flatnonzero(response)[0]
            self.assertEqual(direct, round(RATE * cm / 34300))
            self.assertAlmostEqual(response[direct], 20 / cm, places=6)
            self.assertTrue(np.any(response[direct+1:]))

    def test_background_stays_fixed_with_distance(self):
        rng = np.random.default_rng(31)
        scene = room(rng)
        speech = rng.normal(0, .03, RATE).astype(np.float32)
        noise = rng.normal(0, 1, RATE)
        noise /= rms(noise)
        residuals = []
        for cm in DISTANCES:
            mixed = waveform(render(speech, scene, cm, noise, 20))
            dry = waveform(render(speech, scene, cm, np.zeros_like(noise), 20))
            residuals.append(mixed - dry)
        for residual in residuals[1:]:
            np.testing.assert_allclose(residuals[0], residual, atol=2/32768)

    def test_field_sources(self):
        rows = sources()
        self.assertEqual(len({r["sha256"] for r in rows}), len(rows))
        for split in ("train", "validation", "test"):
            self.assertEqual({r["kind"] for r in rows if r["split"] == split}, {"hospital", "crowd"})

    def test_routing_uses_level_contrast(self):
        rng = np.random.default_rng(5)
        speech = np.zeros(2 * RATE)
        speech[RATE//2:RATE] = rng.normal(0, .09, RATE//2)
        mixed = speech + rng.normal(0, .05, len(speech))
        for gain in (.2, 1.):
            self.assertGreater(contrast(pcm16(gain * speech)), CONTRAST_DB)
            self.assertLess(contrast(pcm16(gain * mixed)), CONTRAST_DB)


if __name__ == "__main__":
    unittest.main()
