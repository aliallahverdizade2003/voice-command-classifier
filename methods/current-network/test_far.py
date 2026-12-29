"""Feature, transfer and paired evaluation checks for V3.2."""
import unittest

import torch

from classifiers import TemporalCommandModel
from dataset import NEGATIVE, RATE
from evaluate_far import statistics
from far_field import AttentiveTemporal, EnhancedMel
from network import Experiment, mel_transform


class FarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(32)
        cls.config = Experiment("test", feature="fixed_pcen", n_mels=48, hop=160,
                                channels=(32, 48, 64, 96), time_bins=3, head_hidden=80)

    def test_mask_is_bounded_and_ignores_padding(self):
        waves = torch.zeros(2, 3 * RATE)
        waves[1, RATE:2*RATE] = torch.randn(RATE) * .03
        enhanced = EnhancedMel(self.config)
        before = mel_transform(self.config)(waves)
        after = enhanced(waves)
        self.assertTrue(torch.isfinite(after).all())
        self.assertEqual(after[0].count_nonzero(), 0)
        self.assertLess(after[1].sum(), before[1].sum() * .9)
        self.assertTrue((after <= before + 1e-5).all())
        self.assertTrue((after >= .1 * before - 1e-5).all())
        torch.testing.assert_close(after[1:], enhanced(waves[1:]))
        torch.testing.assert_close(after[1], enhanced(waves[1]))

    def test_initial_logits_and_gradients(self):
        base = TemporalCommandModel(self.config).eval()
        net = AttentiveTemporal(self.config).eval()
        net.load_state_dict(base.state_dict(), strict=False)
        x = torch.rand(3, 48, 301)
        scores = net(x)
        torch.testing.assert_close(scores, base(x), atol=1e-5, rtol=1e-5)
        scores.square().sum().backward()
        for grad in (net.frontend.params.grad, net.attention[-1].weight.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum(), 0)

    def test_target_subset_and_false_accepts(self):
        rows = [dict(profile="hospital", source="527438", cm=cm, near_db=snr,
                     expected="a", route="far", v31=NEGATIVE, v32="a")
                for cm, snr in [(60, 12), (80, 12), (100, 12), (40, 12), (100, 20)]]
        rows.append(dict(profile="hospital_only", near_db=None, cm=None,
                         expected=NEGATIVE, route="far", v31=NEGATIVE, v32="a"))
        stats = {(s["profile"], s["near_db"], s["cm"]): s for s in statistics(rows)}
        self.assertEqual(stats["combined", 12, "60-100"]["gained"], 3)
        self.assertEqual(stats["emergency", 12, "60-100"]["n"], 3)
        self.assertEqual(stats["hospital_only", None, None]["v32_false_accepts"], 1)
        self.assertEqual(stats["hospital_only", None, None]["v32_wrong"], 0)


if __name__ == "__main__":
    unittest.main()
