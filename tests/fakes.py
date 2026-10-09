"""Deterministic fakes shared by tests (TESTING §1)."""

from __future__ import annotations

import numpy as np

from callsubs.asr.base import PCM, ASRUpdate, stable_prefix_rnnt

SR = 16000


class FakeASR:
    """Continuous 'RNNT': emits one word per ``word_sec`` of voiced audio, after ``lag_sec``.

    Words come from ``script`` in order; punctuation in the script is kept, so sentence
    boundaries are deterministic.
    """

    name = "fake"
    sample_rate = SR

    def __init__(self, script: str = "", language: str = "en", word_sec: float = 0.3, lag_sec: float = 0.3,
                 continuous: bool = True, threshold: float = 0.01) -> None:
        self.language = language
        self.continuous = continuous
        self.words = script.split() or [f"w{i}" for i in range(10000)]
        self.word_sec = word_sec
        self.lag = lag_sec
        self.threshold = threshold
        self.reset_count = 0
        self.fed_sec = 0.0
        self._voiced: list[float] = []  # stream time of each voiced 20 ms block
        self._emitted = 0
        self._next_word = 0
        self._t = 0.0

    def accept(self, pcm: PCM) -> None:
        for i in range(0, pcm.size, 320):
            blk = pcm[i:i + 320]
            self._t += blk.size / SR
            if float(np.sqrt(np.mean(blk ** 2))) > self.threshold:
                self._voiced.append(self._t)
        self.fed_sec += pcm.size / SR

    def _text(self) -> str:
        return " ".join(self.words[self._next_word - self._emitted:self._next_word])

    def poll(self) -> ASRUpdate | None:
        ready = [t for t in self._voiced if t <= self._t - self.lag]
        target = int(len(ready) * 0.02 / self.word_sec)
        while self._emitted < target and self._next_word < len(self.words):
            self._emitted += 1
            self._next_word += 1
        text = self._text()
        return ASRUpdate(text, stable_prefix_rnnt(text))

    def finalize(self) -> str:
        return self._text()

    def reset(self) -> None:
        self.reset_count += 1
        self._emitted = 0
        self._voiced = []
        self._t = 0.0

    def realtime_factor(self) -> float:
        return 0.01


def tone_bursts(spec: list[tuple[float, float]], amp: float = 0.2, total: float | None = None) -> np.ndarray:
    """Speech-like harmonic bursts at (start, end) seconds, silence elsewhere."""
    end = total if total is not None else max(e for _, e in spec) + 1.0
    t = np.arange(int(end * SR)) / SR
    out = np.zeros_like(t, dtype=np.float32)
    rng = np.random.default_rng(0)
    for s, e in spec:
        m = (t >= s) & (t < e)
        f0 = 140.0
        sig = sum(np.sin(2 * np.pi * f0 * k * t[m]) / k for k in range(1, 6))
        sig = sig * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t[m]))  # syllable rate modulation
        out[m] = (amp * sig / 2.3 + rng.normal(0, 0.005, m.sum())).astype(np.float32)
    return out
