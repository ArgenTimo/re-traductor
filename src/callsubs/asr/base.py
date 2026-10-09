"""Streaming ASR protocol (ASR.md §1).

All methods are synchronous and are called from ONE worker thread per lane; implementations
do not need to be thread-safe across calls. ``poll`` returns the text of the stream since the
last ``reset`` (RNNT backends: append-only greedy result; whisper-chunked: re-decoded buffer).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

PCM = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class ASRUpdate:
    text: str
    stable_len: int  # prefix that will not change any more
    is_endpoint: bool = False


@runtime_checkable
class StreamingASR(Protocol):
    name: str
    language: str
    sample_rate: int
    #: True for RNNT-style backends whose stream continues across utterances (DL-4).
    #: False (whisper-chunked) means the caller must ``finalize()`` + ``reset()`` at every pause.
    continuous: bool

    def accept(self, pcm: PCM) -> None: ...
    def poll(self) -> ASRUpdate | None: ...
    def finalize(self) -> str: ...
    def reset(self) -> None: ...
    def realtime_factor(self) -> float: ...


class RtfMeter:
    """Exponentially smoothed real-time factor: decode time / audio time."""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.value = 0.0
        self.total_audio = 0.0
        self.total_compute = 0.0

    def add(self, audio_sec: float, compute_sec: float) -> None:
        if audio_sec <= 0:
            return
        self.total_audio += audio_sec
        self.total_compute += compute_sec
        r = compute_sec / audio_sec
        self.value = r if self.value == 0 else self.value + self.alpha * (r - self.value)

    def timed(self) -> _Timer:
        return _Timer(self)


class _Timer:
    def __init__(self, meter: RtfMeter) -> None:
        self.meter = meter
        self.audio = 0.0

    def __enter__(self) -> _Timer:
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.meter.add(self.audio, time.perf_counter() - self.t0)


def stable_prefix_rnnt(text: str) -> int:
    """For greedy RNNT: everything except the (possibly incomplete) last word is stable."""
    stripped = text.rstrip()
    cut = stripped.rfind(" ")
    return cut + 1 if cut >= 0 else 0
