"""Regression tests. Run with python app/test_comparison.py from the source checkout."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import local_app as app
from local_app import LABELS, NEGATIVE, RATE, bench, np, torch


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.models = app.load_models()
        cls.base = cls.models["baseline"]

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "trials.sqlite3"
        app.initialize_stats(self.path)

    def fake_trial(self, labels, device="laptop", filtered=None):
        def predictions(commands):
            return {k: dict(command=label, candidate=label or NEGATIVE, confidence=.9,
                            model_id=self.models[k].model_id, reason=None)
                    for k, label in zip(bench.KEYS, commands)}

        result = dict(outputs=predictions(labels), device=device, source="microphone", participant="1",
                      duration=2, peak=-6, rms=-24, clips=0)
        if filtered:
            result.update(profile="rms", filtered=predictions(filtered))
        return result

    def test_paired_coverage_and_export(self):
        right, wrong = LABELS[9], LABELS[10]
        first = self.fake_trial([wrong, None, right], filtered=[right, right, None])
        app.add_prediction(self.path, self.base, first, right)
        app.add_prediction(self.path, self.base, self.fake_trial([None, wrong, None], "phone"), NEGATIVE)
        stats = app.state(self.path, self.models)["stats"]
        self.assertEqual([stats[k]["correct"] for k in bench.KEYS], [1, 0, 2])
        rows = app.select_trials(self.path, self.models, {"profile": ["rms"], "device": ["laptop"]})
        report = bench.report(rows, "rms")
        self.assertEqual(report["standard"]["baseline"][9][10], 1)
        self.assertEqual(report["standard"]["paired"][9][-1], 1)
        self.assertEqual(report["matrices"]["temporal"][9][-1], 1)
        self.assertEqual(report["stats"]["paired"]["total"], 1)
        data = bench.trial_csv(rows, "rms").decode("utf-8-sig")
        row, = csv.DictReader(io.StringIO(data))
        self.assertEqual(row["filtered_paired_prediction"], right)
        self.assertEqual(row["baseline_correct"], "0")
        self.assertEqual(row["filtered_temporal_correct"], "0")
        with self.assertRaises(app.ApiError):
            app.select_trials(self.path, self.models, {"source": ["unsupported"]})

    def test_pending_label_is_counted_once(self):
        trial = self.fake_trial([None, LABELS[3], LABELS[2]])
        app.add_prediction(self.path, self.base, trial)
        state = app.state(self.path, self.models)
        self.assertEqual(state["stats"]["baseline"]["total"], 0)
        with self.assertRaises(app.ApiError):
            app.add_prediction(self.path, self.base, trial)
        pending = state["pending"]
        payload = dict(id=pending["id"], time=pending["time"], actual=LABELS[3])
        app.record_feedback(self.path, self.base, payload)
        with self.assertRaises(app.ApiError):
            app.record_feedback(self.path, self.base, payload)
        state = app.state(self.path, self.models)
        self.assertEqual(state["stats"]["paired"]["correct"], 1)
        self.assertEqual(state["stats"]["baseline"]["misses"], 1)
        self.assertEqual(state["stats"]["temporal"]["correct"], 0)
        self.assertIsNone(state["pending"])
        with self.assertRaises(app.ApiError):
            app.reset_history(self.path, self.base, {"confirm": False})
        app.reset_history(self.path, self.base, {"confirm": True})
        self.assertFalse(app.state(self.path, self.models)["history"])

    def test_older_trials_remain_readable_and_excluded(self):
        previous = dict(command=LABELS[2], comparison=dict(
            command=LABELS[3], model_id=self.models["temporal"].model_id))
        with app.open_stats(self.path) as db:
            db.execute("INSERT INTO trials (time, model, release, prediction, correct, actual) VALUES (?,?,?,?,?,?)",
                       ("2026-01-01", self.base.model_id, "legacy", json.dumps(previous), 1, None))
        result = app.state(self.path, self.models)
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["stats"]["baseline"]["total"], 0)
        self.assertEqual(result["history"][0]["actual"], LABELS[2])
        self.assertEqual(set(result["history"][0]["prediction"]["outputs"]), {"baseline", "temporal"})
        self.assertIn(b"legacy", app.archive_csv(self.path, self.models))
        changed = self.fake_trial([LABELS[0]]*3)
        changed["outputs"]["temporal"]["model_id"] = "previous-version"
        app.add_prediction(self.path, self.base, changed, LABELS[0])
        self.assertFalse(app.select_trials(self.path, self.models, {}))

    def test_silence_short_pcm_and_filters(self):
        for pcm in (bytes(2), bytes(RATE * 2)):
            lab = app.lab_analysis(pcm, set(bench.FILTERS), self.models)
            self.assertTrue(all(v["reason"] == "quiet" for v in lab["after"].values()))
            self.assertEqual(app.signal_levels(pcm)["peak"], None)
            json.dumps(lab, allow_nan=False)
        pcm = np.array([-32768, 0, 32767], dtype="<i2").tobytes()
        self.assertEqual(app.filter_pcm(pcm, set()), pcm)
        self.assertEqual(app.signal_levels(pcm)["clips"], 2)
        with self.assertRaises(app.ApiError):
            app.filter_pcm(pcm[:-1], set())
        with self.assertRaises(app.ApiError):
            app.filter_pcm(pcm, {"unknown"})

    def test_speech_preserves_quiet_and_low_contrast_inputs(self):
        for pcm in (bytes(2), bytes(RATE * 2), np.full(RATE, 1200, dtype="<i2").tobytes()):
            self.assertEqual(pcm, app.filter_pcm(pcm, {"speech"}))
            self.assertNotEqual(app.speech.diagnostics(pcm)["status"], "active")
        with self.assertRaises(app.ApiError):
            app.filter_pcm(bytes(640), {"speech", "rms"})

    def test_speech_level_does_not_depend_on_quiet_padding(self):
        n = np.arange(RATE)
        burst = (900 * np.sin(2*np.pi*440*n/RATE)).astype("<i2")
        signals = []
        for margin in (RATE // 2, RATE):
            pcm = np.pad(burst, margin).tobytes()
            processed = app.filter_pcm(pcm, {"speech"})
            y = np.frombuffer(processed, dtype="<i2") / 32768
            self.assertAlmostEqual(len(y) / RATE, 1.6, delta=.04)
            self.assertLessEqual(np.max(abs(y)), .901)
            self.assertAlmostEqual(app.speech.diagnostics(processed)["active_db"], -20, delta=.2)
            signals.append(y)
        np.testing.assert_array_equal(*signals)

    def test_batch_uses_same_predictions_and_only_returns_features_on_request(self):
        x = np.arange(RATE)
        pcm = (1800*np.sin(2*np.pi*330*x/RATE)).astype("<i2").tobytes()
        lab = app.lab_analysis(pcm, {"speech"}, self.models)
        plain = app.lab_analysis(pcm, {"speech"}, self.models, batch=True)
        comparison = app.lab_analysis(pcm, {"speech"}, self.models, batch=True, templates=True)
        self.assertNotIn("frames", lab)
        self.assertNotIn("frames", plain)
        self.assertNotIn("audio", comparison)
        self.assertEqual(len(comparison["frames"][0]), 13)
        for stage in ("before", "after"):
            self.assertEqual(lab[stage], plain[stage])
            self.assertEqual(lab[stage], comparison[stage])
        self.assertIsNone(app.speech.cepstra(bytes(RATE*2)))
        self.assertIsNone(app.speech.cepstra(pcm*7))
        json.dumps(comparison, allow_nan=False)

    def test_all_reference_profiles_and_models(self):
        reference = app.reference_report(self.models)
        self.assertEqual(set(reference), {"raw", *bench.PROFILES})
        for matrices in reference.values():
            self.assertEqual(set(matrices), set(bench.KEYS))
            for matrix in matrices.values():
                self.assertEqual(list(map(sum, matrix)), [8]*14 + [29])
                self.assertTrue(all(len(row) == len(LABELS) for row in matrix))

    def test_real_wav_and_identical_no_filter_results(self):
        from dataset import pcm_info
        path = app.PROJECT / "datasets/Ultrasound_Voice_Dataset/09_color_doppler/Color Doppler_real_101.wav"
        pcm = pcm_info(path.read_bytes())[0]
        lab = app.lab_analysis(pcm, set(), self.models)
        self.assertEqual(lab["before"], lab["after"])
        self.assertEqual(lab["before"], app.predict_all(self.models, pcm))
        for result in lab["before"].values():
            self.assertNotEqual(result["candidate"], result["runner_up"])
            self.assertGreaterEqual(result["confidence"], result["runner_confidence"])


if __name__ == "__main__":
    unittest.main()
