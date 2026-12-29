"""One stream per client. All deadlines use the audio clock, also for fast WAV replays."""
from collections import deque
from time import perf_counter

import numpy as np

RATE = 16000
FRAME = 320
FPS = RATE // FRAME
END_GAP = 30
PREROLL = 7
COMMAND_CONTEXT = 15


def probability(value):
    if type(value) not in (int, float) or not .5 <= value <= .99:
        raise ValueError("Invalid threshold")
    return value


class Session:
    def __init__(self, detector, commands, mode="assistant", wake=.92, command=.70, timeout=5):
        if mode not in ("assistant", "wake", "commands"):
            raise ValueError("Invalid mode")
        if type(timeout) is not int or not 2 <= timeout <= 20:
            raise ValueError("Invalid timeout")
        self.detector, self.commands = detector, commands
        self.mode = mode
        self.wake_threshold = probability(wake)
        self.command_threshold = probability(command)
        self.timeout = timeout * FPS
        self.pending = b""
        self.tick = self.seq = 0
        self.noise = .0008
        self.deadline = None
        self.history = deque(maxlen=75)
        self.reset_voice()

    def reset_voice(self):
        self.history.clear()
        self.voice = []
        self.gap = self.voiced = self.age = 0
        self.peak = self.best = 0.
        self.hit = None
        self.blocked = False

    def event(self, kind, **fields):
        self.events.append(dict(kind=kind, at=self.tick / FPS, **fields))

    def feed(self, pcm):
        if len(pcm) % 2:
            raise ValueError("Incomplete PCM sample")
        data = self.pending + pcm
        n = len(data) // (FRAME * 2) * FRAME * 2
        self.pending = data[n:]
        self.events = []
        for frame in np.frombuffer(data[:n], "<i2").reshape(-1, FRAME):
            self.tick += 1
            x = frame.astype(np.float32) / 32768
            level = float(np.sqrt(np.mean(x*x)))
            loud = level >= max(.0018, self.noise * 3, .022*self.peak)
            if not loud:
                self.noise += .03 * (min(.018, level) - self.noise)
            self.gap = 0 if loud else self.gap + 1
            if self.blocked:
                if self.gap >= END_GAP:
                    self.reset_voice()
            elif self.mode == "commands" or self.deadline is not None:
                self.command_frame(x, loud)
            else:
                self.wake_frame(x, loud)
            if self.deadline is not None and self.tick >= self.deadline and not self.voice:
                self.deadline = None
                self.reset_voice()
                self.event("timeout")
        self.seq += 1
        state = "standby" if self.deadline is None and self.mode != "commands" else (
            "speech" if self.voice else "listening")
        remaining = max(0, self.deadline - self.tick) / FPS if self.deadline is not None else None
        return dict(events=self.events, state=state, remaining=remaining, at=self.tick/FPS,
                    wake_score=self.best, seq=self.seq)

    def wake_frame(self, x, loud):
        self.history.append(x)
        if not loud and not self.age:
            return
        self.age += 1
        self.voiced += int(loud)
        if self.voiced >= 10 and (self.age % 4 == 0 or self.gap == 4):
            start = perf_counter()
            span = min(len(self.history), self.age + PREROLL)
            score = self.detector.score(np.concatenate(list(self.history)[-span:]))
            self.best = max(score, self.best)
            # The next word can reduce the score within 80 ms. Require one full
            # threshold crossing and a close second score within the next 160 ms.
            if self.hit is not None and self.tick - self.hit > 8:
                self.hit = None
            floor = max(.5, self.wake_threshold - .10) if self.hit is not None else self.wake_threshold
            if score >= floor:
                if self.hit is None:
                    self.hit = self.tick
                # Wait for the word boundary or confirm on another overlapping window.
                if self.gap >= 3 or self.tick - self.hit >= 4:
                    self.event("wake", confidence=self.best, ms=round((perf_counter()-start)*1000, 1))
                    tail = list(self.history)[-PREROLL:] if self.gap < 3 else []
                    self.reset_voice()
                    if self.mode == "assistant":
                        self.deadline = self.tick + self.timeout
                        self.history.extend(tail)
                    else:
                        self.blocked = True
                    return
        if self.gap >= END_GAP:
            if self.mode == "wake" and self.voiced >= 6:
                self.event("miss", confidence=self.best)
            self.reset_voice()

    def command_frame(self, x, loud):
        if not self.voice:
            if not loud:
                self.history.append(x)
                return
            self.voice = list(self.history)[-COMMAND_CONTEXT:]
            self.history.clear()
        self.voice.append(x)
        self.peak = max(self.peak, float(np.sqrt(np.mean(x*x))))
        self.voiced += int(loud)
        if self.gap >= END_GAP:
            if self.voiced >= 8:
                self.classify()
            self.reset_voice()
        elif len(self.voice) >= 3*FPS + END_GAP:
            self.event("rejected", reason="too_long")
            self.reset_voice()
            self.blocked = True

    def classify(self):
        pcm = (np.concatenate(self.voice)*32768).astype("<i2").tobytes()
        start = perf_counter()
        result = self.commands.predict(pcm, microphone=True)
        elapsed = round(1000 * (perf_counter()-start), 1)
        # Keep the negative class rejected even when the user lowers the threshold.
        label, confidence = result["candidate"], result["confidence"]
        reason = result["reason"]
        if reason in (None, "low_confidence"):
            reason = None if confidence >= self.command_threshold else "low_confidence"
        if reason is None and self.deadline is not None:
            self.deadline = self.tick + self.timeout
        self.event("command" if reason is None else "rejected", reason=reason,
                   command=label if reason is None else None, candidate=label,
                   confidence=confidence, route=result["route"], ms=elapsed, gap_ms=END_GAP*20)
