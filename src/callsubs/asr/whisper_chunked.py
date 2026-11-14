"""faster-whisper pseudo-streaming fallback (ASR.md §2.3).

Every ``step_sec`` of new audio the current utterance buffer (<= ``max_buffer_sec``) is
re-transcribed; the stable prefix is the word-level agreement of the last two hypotheses
("local agreement"). Not continuous: the pipeline calls ``finalize()`` + ``reset()`` at each pause.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from callsubs.asr.base import PCM, ASRUpdate, RtfMeter

SR = 16000

_WHISPER_CODES = (
    "af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha haw he hi hr ht hu "
    "hy id is it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl ps pt "
    "ro ru sa sd si sk sl sn so sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo yue zh"
)
WHISPER_LANGS = frozenset(_WHISPER_CODES.split())


def supports(lang: str) -> bool:
    return lang == "auto" or lang.split("-")[0].lower() in WHISPER_LANGS


def agreement(a: str, b: str) -> int:
    """Character length of the common word prefix of two hypotheses (in ``b``)."""
    wa, wb = a.split(), b.split()
    n = 0
    while n < min(len(wa), len(wb)) and wa[n] == wb[n]:
        n += 1
    if n == 0:
        return 0
    return len(" ".join(wb[:n]))


class WhisperChunkedASR:
    name = "whisper-chunked"
    sample_rate = SR
    continuous = False

    def __init__(self, model_dir: Path, language: str, threads: int = 4, device: str = "auto",
                 step_sec: float = 0.5, max_buffer_sec: float = 15.0, model: Any = None) -> None:
        if not supports(language):
            raise ValueError(f"whisper does not support language {language!r}")
        self.language = language.split("-")[0].lower()
        if model is None:
            from faster_whisper import WhisperModel

            dev = device
            if dev == "auto":
                dev = "cuda" if _cuda_ok() else "cpu"
            model = WhisperModel(str(model_dir), device=dev, compute_type="int8" if dev == "cpu" else "float16",
                                 cpu_threads=threads)
        self._model = model
        self.step = int(step_sec * SR)
        self.max_buf = int(max_buffer_sec * SR)
        self._rtf = RtfMeter()
        self.reset()

    def reset(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)
        self._since = 0
        self._prev = ""
        self._hyp = ""
        self._committed = ""  # text of audio trimmed from the front of an over-long buffer

    def set_language(self, language: str) -> bool:
        if not supports(language):
            return False
        self.language = language.split("-")[0].lower()
        return True

    def _transcribe(self, audio: PCM) -> str:
        with self._rtf.timed() as t:
            t.audio = audio.size / SR
            segments, _ = self._model.transcribe(
                audio, language=None if self.language == "auto" else self.language, beam_size=1, vad_filter=False,
                condition_on_previous_text=False, no_speech_threshold=0.6, without_timestamps=True,
            )
            text = " ".join(s.text.strip() for s in segments).strip()
        return text

    def accept(self, pcm: PCM) -> None:
        self._buf = np.concatenate([self._buf, pcm.astype(np.float32, copy=False)])
        self._since += pcm.size

    def poll(self) -> ASRUpdate | None:
        if self._since < self.step or self._buf.size < SR // 4:
            return None
        self._since = 0
        if self._buf.size > self.max_buf:
            # keep the agreed prefix as committed text and drop the oldest audio
            self._committed = self._full(self._hyp[: agreement(self._prev, self._hyp)])
            self._buf = self._buf[-self.max_buf // 2:]
            self._prev = self._hyp = ""
        hyp = self._transcribe(self._buf)
        stable = agreement(self._prev, hyp)
        self._prev, self._hyp = self._hyp, hyp
        full = self._full(hyp)
        return ASRUpdate(full, len(full) - len(hyp) + stable)

    def _full(self, hyp: str) -> str:
        return f"{self._committed} {hyp}".strip() if self._committed else hyp

    def finalize(self) -> str:
        if self._buf.size >= SR // 10:
            self._hyp = self._transcribe(self._buf)
        return self._full(self._hyp)

    def realtime_factor(self) -> float:
        return self._rtf.value


def _cuda_ok() -> bool:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count()) > 0
    except Exception:
        return False
