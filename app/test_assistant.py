"""V4 state machine tests. Audio is fed as ordered PCM chunks, no microphone required."""
import json
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from assistant import Runtime, Session, ApiError
from dataset import COMMANDS, NEGATIVE
from streaming import FRAME


def frames(n, level=0):
    return np.full(n * FRAME, level, dtype="<i2").tobytes()


def prediction(candidate=COMMANDS[6], confidence=.91):
    reason = "negative" if candidate == NEGATIVE else "low_confidence" if confidence < .7 else None
    return dict(candidate=candidate, confidence=confidence, route="clean", reason=reason)


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.detector, self.model = Mock(), Mock()
        self.detector.score.side_effect = lambda x: float(np.max(x) > .3) * .95
        self.model.predict.return_value = prediction()
        self.session = Session(self.detector, self.model)
        self.wake = frames(20, 13000) + frames(31)
        self.command = frames(24, 2000) + frames(31)

    def kinds(self, data):
        return [e["kind"] for e in self.session.feed(data)["events"]]

    def test_silence_and_unprompted_command(self):
        self.assertEqual(self.kinds(frames(500)), [])
        self.detector.score.assert_not_called()
        self.assertEqual(self.kinds(self.command), [])
        self.model.predict.assert_not_called()

    def test_multiple_repeat_timeout_and_rewake(self):
        stream = self.wake + self.command*2 + frames(300) + self.command + self.wake + self.command
        self.assertEqual(self.kinds(stream), ["wake","command","command","timeout","wake","command"])
        self.assertEqual(self.model.predict.call_count, 3)

    def test_seamless_and_chunk_invariance(self):
        data = frames(20,13000) + self.command + frames(300)
        events = []
        for i in range(0,len(data),514):
            events.extend(self.kinds(data[i:i+514]))
        self.assertEqual(events, ["wake","command","timeout"])
        self.assertEqual(self.kinds(data), events)

    def test_negative_does_not_extend(self):
        self.model.predict.return_value = prediction(NEGATIVE, .99)
        result = self.session.feed(self.wake + self.command + frames(300))["events"]
        self.assertEqual([e["kind"] for e in result], ["wake","rejected","timeout"])
        self.assertEqual(result[-1]["at"] - result[0]["at"], 5.)

    def test_strong_then_falling_score_and_isolated_spike(self):
        self.detector.score.side_effect = [.94, .84]
        self.assertEqual(self.kinds(frames(16, 13000)), ["wake"])
        self.session = Session(self.detector, self.model)
        self.detector.score.side_effect = [.94] + [.2]*20
        self.assertEqual(self.kinds(self.wake), [])

    def test_pause_between_words_is_not_a_second_command(self):
        data = self.wake + frames(18,2000) + frames(26) + self.command
        self.assertEqual(self.kinds(data), ["wake","command"])
        self.model.predict.assert_called_once()

    def test_command_begins_before_expiration(self):
        self.kinds(self.wake)
        wait = self.session.deadline - self.session.tick - 2
        self.assertEqual(self.kinds(frames(wait) + self.command), ["command"])
        self.assertEqual(self.kinds(frames(250)), ["timeout"])

    def test_long_speech_rejected_once(self):
        data = self.wake + frames(500,2500)
        self.assertEqual(self.kinds(data), ["wake","rejected","timeout"])
        self.model.predict.assert_not_called()

    def test_lab_and_thresholds(self):
        self.session = Session(self.detector, self.model, "wake", wake=.99)
        self.assertEqual(self.kinds(self.wake), ["miss"])
        self.session = Session(self.detector, self.model, "commands", command=.96)
        self.assertEqual(self.kinds(self.command), ["rejected"])
        self.model.predict.return_value = prediction(confidence=.61)
        self.session = Session(self.detector, self.model, "commands", command=.6)
        self.assertEqual(self.kinds(self.command), ["command"])

    def test_options(self):
        for options in [dict(timeout=True),dict(timeout=100),dict(mode="other"),
                        dict(command=float("nan")),dict(wake=10)]:
            with self.assertRaises(ValueError):
                Session(self.detector, self.model, **options)
        with self.assertRaises(ValueError):
            self.session.feed(b"x")


class ServiceTests(unittest.TestCase):
    def test_selected_model_and_calibration(self):
        from assistant import HERE, PROJECT, json_digest
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from hey_nova import TemporalWake, HeyNova, WakeDetector
        folder = PROJECT / "outputs/hey_nova_v4_1"
        selected = json.loads((folder / "selected.json").read_text())
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, patch("assistant.HERE", Path(tmp)):
            service = Runtime()
            self.assertEqual(service.wake_id, selected["sha256"][:16])
            self.assertIsInstance(service.wake.model, TemporalWake if selected["model"]=="mixed" else HeyNova)
            session = service.process("/api/start", None, None, "{}")
            self.assertEqual(service.sessions[session["key"]][1].wake_threshold, selected["threshold"])
            self.assertIsInstance(WakeDetector(folder / "original.pth").model, HeyNova)
            original = folder / "original.pth"
            (Path(tmp) / "hey_nova_model.pth").write_bytes(original.read_bytes())
            custom = Runtime()
            self.assertEqual(custom.wake_name, "custom")
            self.assertEqual(custom.wake_id, json_digest(original)[:16])

    def test_sessions_and_cleanup(self):
        torch.set_num_threads(2)
        service = Runtime()
        start = lambda: service.process("/api/start", None, None, json.dumps({}))["key"]
        a, b = start(), start()
        self.assertNotEqual(a,b)
        service.process("/api/audio", a, "0", frames(30))
        with self.assertRaises(ApiError):
            service.process("/api/audio", a, "0", frames(30))
        result = service.process("/api/audio", b, "0", frames(1))
        self.assertEqual(result["at"], .02)
        service.process("/api/stop", a, None, None)
        with self.assertRaises(ApiError):
            service.process("/api/audio", a, "1", frames(30))
        service.sessions[b] = (0, service.sessions[b][1])
        service.expire()
        self.assertFalse(service.sessions)


if __name__ == "__main__":
    unittest.main()
