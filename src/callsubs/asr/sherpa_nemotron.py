"""Nemotron 3.5 ASR Streaming 0.6B via sherpa-onnx online transducer (ASR.md §2.1).

- language per stream: ``stream.set_option("language", key)`` (DL-3);
- one recogniser per (model, threads) shared by both lanes (DL-2) — each lane has its own
  stream and is decoded from its own thread;
- the sherpa endpoint detector is off: utterance boundaries come from the VAD (DL-4).
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from callsubs.asr.base import PCM, ASRUpdate, RtfMeter, stable_prefix_rnnt

SR = 16000

# base language → key of the encoder's prompt_dictionary (metadata of the 2026-06-11 export)
NEMOTRON_LANGS: dict[str, str] = {
    "af": "af-ZA", "am": "am-ET", "ar": "ar", "ay": "ay-BO", "az": "az-AZ", "bg": "bg", "bn": "bn-IN",
    "cs": "cs", "da": "da", "de": "de", "el": "el", "en": "en", "es": "es", "et": "et", "fa": "fa-IR",
    "fi": "fi", "fr": "fr", "gn": "gn-PY", "gu": "gu-IN", "ha": "ha-NG", "haw": "haw-US", "he": "he-IL",
    "hi": "hi", "hr": "hr", "hu": "hu", "hy": "hy-AM", "id": "id-ID", "ig": "ig-NG", "it": "it",
    "ja": "ja-JA", "ka": "ka-GE", "km": "km-KH", "kn": "kn-IN", "ko": "ko", "ku": "ku-TR", "ky": "ky-KG",
    "ln": "ln-CD", "lt": "lt", "lv": "lv", "mi": "mi-NZ", "ml": "ml-IN", "mr": "mr-IN", "ms": "ms-MY",
    "mt": "mt-MT", "nah": "nah-MX", "nb": "nb", "ne": "ne-NP", "nl": "nl", "nn": "nn", "no": "no",
    "ny": "ny-MW", "or": "or-KE", "pl": "pl", "pt": "pt", "qu": "qu-PE", "ro": "ro", "ru": "ru",
    "rw": "rw-RW", "si": "si-LK", "sk": "sk", "sl": "sl", "sm": "sm-WS", "so": "so-SO", "sv": "sv",
    "sw": "sw-KE", "ta": "ta-IN", "te": "te-IN", "tg": "tg-TJ", "th": "th-TH", "to": "to-TO", "tr": "tr",
    "uk": "uk", "ur": "ur-PK", "uz": "uz-UZ", "vi": "vi-VN", "yo": "yo-NG", "zh": "zh-CN", "zu": "zu-ZA",
}


def language_key(lang: str) -> str | None:
    lang = lang.lower()
    if lang in NEMOTRON_LANGS:
        return NEMOTRON_LANGS[lang]
    base = lang.split("-")[0]
    return NEMOTRON_LANGS.get(base)


def supports(lang: str) -> bool:
    return language_key(lang) is not None


_recognizers: dict[tuple[str, int], Any] = {}
_lock = threading.Lock()


def get_recognizer(model_dir: Path, threads: int) -> Any:
    import sherpa_onnx

    key = (str(model_dir), threads)
    with _lock:
        rec = _recognizers.get(key)
        if rec is None:
            rec = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(model_dir / "tokens.txt"),
                encoder=str(model_dir / "encoder.int8.onnx"),
                decoder=str(model_dir / "decoder.int8.onnx"),
                joiner=str(model_dir / "joiner.int8.onnx"),
                num_threads=threads,
                sample_rate=SR,
                decoding_method="greedy_search",
                enable_endpoint_detection=False,
            )
            _recognizers[key] = rec
        return rec


def release_recognizers() -> None:
    with _lock:
        _recognizers.clear()


class SherpaNemotronASR:
    name = "sherpa-nemotron"
    sample_rate = SR
    continuous = True

    def __init__(self, model_dir: Path, language: str, threads: int = 4) -> None:
        key = language_key(language)
        if key is None:
            raise ValueError(f"Nemotron 3.5 does not support language {language!r}")
        self.language = language
        self._key = key
        self._rec = get_recognizer(model_dir, threads)
        self._rtf = RtfMeter()
        self._stream = self._new_stream()
        self._last = ""

    def _new_stream(self) -> Any:
        st = self._rec.create_stream()
        st.set_option("language", self._key)
        return st

    def accept(self, pcm: PCM) -> None:
        with self._rtf.timed() as t:
            t.audio = pcm.size / SR
            self._stream.accept_waveform(SR, np.ascontiguousarray(pcm, dtype=np.float32))
            while self._rec.is_ready(self._stream):
                self._rec.decode_stream(self._stream)

    def poll(self) -> ASRUpdate | None:
        text: str = self._rec.get_result(self._stream)
        if text == self._last:
            return None
        self._last = text
        return ASRUpdate(text, stable_prefix_rnnt(text))

    def finalize(self) -> str:
        return str(self._rec.get_result(self._stream))

    def reset(self) -> None:
        self._stream = self._new_stream()
        self._last = ""

    def realtime_factor(self) -> float:
        return self._rtf.value
