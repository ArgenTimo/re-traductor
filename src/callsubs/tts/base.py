"""Speech synthesis interface (DL-55). Every engine — the built-in Piper voices, an
OpenAI-compatible ``/audio/speech`` service, an external command or a user plugin (for example
a voice trained on my own recordings) — implements this, so engines are swapped in the config
without touching the dubbing code.

A plugin is any class ``plugin:<module>:<Class>`` with this shape; it is constructed as
``Class(lang, voice, options)`` (``options`` = ``[dub.<lane>] options`` table).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

PCM = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class Speech:
    pcm: PCM  # mono float32 in [-1, 1]
    sample_rate: int

    @property
    def seconds(self) -> float:
        return len(self.pcm) / self.sample_rate if self.sample_rate else 0.0


@runtime_checkable
class TTSEngine(Protocol):
    name: str

    async def start(self) -> None:
        """Load models / open connections (may take a while; called once)."""

    async def synthesize(self, text: str, speed: float = 1.0) -> Speech:
        """The whole phrase as audio. ``speed`` > 1 speaks faster (to catch up)."""

    async def close(self) -> None: ...


class TTSError(RuntimeError):
    """The engine failed for this phrase; dubbing skips it and goes on."""


def resample(pcm: PCM, src: int, dst: int) -> PCM:
    """Linear resampling (good enough for speech playback)."""
    if src == dst or len(pcm) == 0:
        return pcm
    n = max(1, round(len(pcm) * dst / src))
    x = np.linspace(0, len(pcm) - 1, n, dtype=np.float64)
    return np.interp(x, np.arange(len(pcm)), pcm).astype(np.float32)


def trim_silence(pcm: PCM, sample_rate: int, threshold: float = 0.01, keep_sec: float = 0.06) -> PCM:
    """Cut the silence engines put before and after a phrase (Piper: ~0.2–0.3 s each side) — over many
    short sentences it is a large part of the dubbing delay."""
    loud = np.flatnonzero(np.abs(pcm) > threshold)
    if len(loud) == 0:
        return pcm[:0]
    keep = int(keep_sec * sample_rate)
    return pcm[max(0, loud[0] - keep):min(len(pcm), loud[-1] + 1 + keep)]
