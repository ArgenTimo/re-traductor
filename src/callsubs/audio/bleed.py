"""Echo/bleed protection for the outgoing lane (AUDIO.md §5.3).

If an outgoing utterance is ≥ 70 % (by normalised tokens) the same as incoming speech heard
within ±3 s, it is the other side's voice leaking from the speakers into the microphone and is
not shown. Times are wall-clock (both lanes have separate audio clocks).
"""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass

from callsubs.langdata import fold


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", fold(text.lower())) if len(w) > 1]


@dataclass(slots=True)
class _Heard:
    utt: int
    tokens: set[str]
    start: float
    end: float


class BleedFilter:
    def __init__(self, window_sec: float = 3.0, threshold: float = 0.7, min_tokens: int = 2) -> None:
        self.window = window_sec
        self.threshold = threshold
        self.min_tokens = min_tokens
        self._heard: deque[_Heard] = deque(maxlen=50)
        self.suppressed = 0

    def heard(self, utt: int, text: str, start: float, end: float | None = None) -> None:
        """Record (or update) incoming speech text."""
        end = time.monotonic() if end is None else end
        toks = set(tokens(text))
        for h in self._heard:
            if h.utt == utt:
                h.tokens, h.end = toks, end
                return
        self._heard.append(_Heard(utt, toks, start, end))

    def overlap(self, text: str, start: float, end: float) -> float:
        out = tokens(text)
        if len(out) < self.min_tokens:
            return 0.0
        best = 0.0
        for h in self._heard:
            if h.end < start - self.window or h.start > end + self.window:
                continue
            best = max(best, sum(t in h.tokens for t in out) / len(out))
        return best

    def is_bleed(self, text: str, start: float, end: float) -> bool:
        hit = self.overlap(text, start, end) >= self.threshold
        if hit:
            self.suppressed += 1
        return hit
