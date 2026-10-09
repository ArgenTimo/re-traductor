"""Silero VAD v5 (ONNX) and speech/pause hysteresis (ASR.md §3).

``SileroVad`` scores 512-sample (32 ms) windows. ``VadGate`` turns probabilities into
``speech_start`` / ``speech_end`` decisions:

- start after ``min_speech_ms`` of consecutive windows with p >= threshold;
- end after ``pause_ms`` of windows with p < threshold - 0.15 (hysteresis);
- ``SpeechStart.t`` is the beginning of the first speech window, ``SpeechEnd.t`` the end
  of the last one, both in lane audio time (seconds of delivered audio).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

SR = 16000
WINDOW = 512
CONTEXT = 64
WINDOW_SEC = WINDOW / SR


class VadModel(Protocol):
    def prob(self, window: npt.NDArray[np.float32]) -> float: ...
    def reset(self) -> None: ...


class SileroVad:
    """Silero VAD v5: input [1, 64+512], state [2, 1, 128], sr int64."""

    def __init__(self, model_path: Path, threads: int = 1) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self._sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self._sr = np.array(SR, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)

    def prob(self, window: npt.NDArray[np.float32]) -> float:
        assert window.shape == (WINDOW,), window.shape
        x = np.concatenate([self._context, window])[None, :].astype(np.float32, copy=False)
        out, self._state = self._sess.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._context = window[-CONTEXT:].copy()
        return float(out[0, 0])


class SherpaSileroVad:
    """Silero v5 through sherpa-onnx's own onnxruntime (DL-26).

    With the CUDA build of sherpa-onnx, loading the pip ``onnxruntime`` too puts two different
    onnxruntime versions into one process → "double free or corruption". sherpa's VadModel gives a
    thresholded decision instead of a probability; ``VadGate`` hysteresis still works on 0/1.
    """

    def __init__(self, model_path: Path, threshold: float = 0.5) -> None:
        import sherpa_onnx

        cfg = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(model=str(model_path), threshold=threshold,
                                                        min_silence_duration=0.0, min_speech_duration=0.0,
                                                        window_size=WINDOW),
            sample_rate=SR, num_threads=1)
        self._m = sherpa_onnx.VadModel.create(cfg)
        self._n = int(self._m.window_size())  # 576 for v5: 64 samples of context + 512 new
        self.reset()

    def reset(self) -> None:
        self._m.reset()
        self._context = np.zeros(self._n - WINDOW, dtype=np.float32)

    def prob(self, window: npt.NDArray[np.float32]) -> float:
        x = np.concatenate([self._context, window]) if self._context.size else window
        self._context = window[WINDOW - (self._n - WINDOW):].copy() if self._n > WINDOW else self._context
        return 1.0 if self._m.is_speech(np.ascontiguousarray(x, dtype=np.float32)) else 0.0


class EnergyVad:
    """Deterministic stand-in used in tests and when the Silero model is missing."""

    def __init__(self, threshold_dbfs: float = -40.0) -> None:
        self.threshold_dbfs = threshold_dbfs

    def reset(self) -> None:
        pass

    def prob(self, window: npt.NDArray[np.float32]) -> float:
        rms = float(np.sqrt(np.mean(window.astype(np.float64) ** 2)) + 1e-12)
        db = 20 * np.log10(rms)
        return float(np.clip((db - self.threshold_dbfs) / 10 + 0.5, 0.0, 1.0))


@dataclass(frozen=True, slots=True)
class VadDecision:
    kind: str  # "start" | "end"
    t: float


class VadGate:
    def __init__(self, threshold: float = 0.5, min_speech_ms: int = 96, pause_ms: int = 600,
                 sentence_pause_ms: int | None = None) -> None:
        self.on = threshold
        self.off = max(0.01, threshold - 0.15)
        self.min_speech = max(1, round(min_speech_ms / 1000 / WINDOW_SEC))
        self.pause = max(1, round(pause_ms / 1000 / WINDOW_SEC))
        # a finished sentence ("…?" / "…." already recognised) closes after a shorter pause (DL-36)
        sp = sentence_pause_ms if sentence_pause_ms is not None else pause_ms
        self.sentence_pause = max(1, min(self.pause, round(sp / 1000 / WINDOW_SEC)))
        self.sentence_done: Callable[[], bool] = lambda: False
        self.speaking = False
        self._run = 0
        self._run_start = 0.0
        self._silence = 0
        self._last_speech_end = 0.0
        self.suppressed: Callable[[], bool] = lambda: False  # mic gate (AUDIO §5.4)

    def reset(self) -> None:
        self.speaking = False
        self._run = 0
        self._silence = 0

    def update(self, p: float, t_end: float) -> VadDecision | None:
        """Feed one window probability; ``t_end`` = lane audio time at the end of the window."""
        t_start = t_end - WINDOW_SEC
        if not self.speaking:
            if p >= self.on and not self.suppressed():
                if self._run == 0:
                    self._run_start = t_start
                self._run += 1
                if self._run >= self.min_speech:
                    self.speaking = True
                    self._run = 0
                    self._silence = 0
                    self._last_speech_end = t_end
                    return VadDecision("start", self._run_start)
            else:
                self._run = 0
            return None
        if p >= self.off:
            self._silence = 0
            self._last_speech_end = t_end
            return None
        self._silence += 1
        need = self.pause
        if self._silence >= self.sentence_pause and self._silence < self.pause and self.sentence_done():
            need = self.sentence_pause
        if self._silence >= need:
            self.speaking = False
            self._silence = 0
            return VadDecision("end", self._last_speech_end)
        return None


class Windower:
    """Re-chunks arbitrary PCM blocks into 512-sample windows."""

    def __init__(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)

    @property
    def pending(self) -> int:
        return int(self._buf.size)

    def push(self, pcm: npt.NDArray[np.float32]) -> list[npt.NDArray[np.float32]]:
        self._buf = np.concatenate([self._buf, pcm]) if self._buf.size else pcm
        n = self._buf.size // WINDOW
        out = [self._buf[i * WINDOW:(i + 1) * WINDOW] for i in range(n)]
        self._buf = self._buf[n * WINDOW:].copy()
        return out


class AsrFeedGate:
    """Decides which audio reaches the (continuous) ASR stream.

    During long silence nothing is fed (saves CPU); on speech start the last ``preroll_ms``
    are fed first so the word onset is not lost; after speech ends audio keeps flowing for
    ``tail_ms`` so the recogniser can emit the last words (late tail, DL-5).
    """

    def __init__(self, preroll_ms: int = 200, tail_ms: int = 1500) -> None:
        self.preroll = int(SR * preroll_ms / 1000)
        self.tail = tail_ms / 1000
        self._ring = np.zeros(0, dtype=np.float32)
        self._open_until = -1.0
        self._speaking = False

    def speech(self, speaking: bool, t: float) -> None:
        self._speaking = speaking
        if not speaking:
            self._open_until = t + self.tail

    def push(self, pcm: npt.NDArray[np.float32], t_end: float) -> npt.NDArray[np.float32] | None:
        """Returns audio to feed now (possibly with pre-roll prepended), or None."""
        if self._speaking or t_end <= self._open_until:
            if self._ring.size:
                out = np.concatenate([self._ring, pcm])
                self._ring = np.zeros(0, dtype=np.float32)
                return out
            return pcm
        self._ring = np.concatenate([self._ring, pcm])[-self.preroll:] if self.preroll else self._ring
        return None

    @property
    def feeding(self) -> bool:
        return self._speaking
