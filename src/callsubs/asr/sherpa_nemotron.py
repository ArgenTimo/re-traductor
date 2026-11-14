"""Nemotron 3.5 ASR Streaming 0.6B via sherpa-onnx online transducer (ASR.md §2.1).

- language per stream: ``stream.set_option("language", key)`` (DL-3);
- one recogniser per (model, threads) shared by both lanes (DL-2) — each lane has its own
  stream and is decoded from its own thread;
- the sherpa endpoint detector is off: utterance boundaries come from the VAD (DL-4).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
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
    if lang == "auto":
        return "auto"  # the encoder's auto-detect prompt
    if lang in NEMOTRON_LANGS:
        return NEMOTRON_LANGS[lang]
    base = lang.split("-")[0]
    return NEMOTRON_LANGS.get(base)


def supports(lang: str) -> bool:
    return language_key(lang) is not None


_recognizers: dict[tuple[str, int, str], Any] = {}
_lock = threading.Lock()
used_cuda = False  # see callsubs.cli.main: CUDA sessions must not be torn down by the GC at exit
# The CUDA recogniser aborts ("double free or corruption") when it is used from more than one OS
# thread — even strictly serialised. Every CUDA call therefore runs on ONE dedicated thread
# (DL-26); CPU recognisers stay shared and thread-safe.
_gpu_pool: ThreadPoolExecutor | None = None


def on_gpu_thread[R](fn: Callable[[], R]) -> R:
    global _gpu_pool
    with _lock:
        if _gpu_pool is None:
            _gpu_pool = ThreadPoolExecutor(1, thread_name_prefix="asr-cuda")
    return _gpu_pool.submit(fn).result()


def cuda_build() -> bool:
    """True if the installed sherpa-onnx wheel ships the onnxruntime CUDA provider (DL-26)."""
    import importlib.util

    spec = importlib.util.find_spec("sherpa_onnx")
    if spec is None or not spec.submodule_search_locations:
        return False
    return any((Path(p) / "lib/libonnxruntime_providers_cuda.so").exists() for p in spec.submodule_search_locations)


def preload_cuda_libs() -> int:
    """dlopen CUDA 12 / cuDNN 9 runtime libraries from the ``nvidia-*-cu12`` wheels (RTLD_GLOBAL),
    so onnxruntime finds them without LD_LIBRARY_PATH. Returns the number of libraries loaded."""
    import ctypes
    import site

    libs: list[Path] = []
    for sp in site.getsitepackages():
        libs += sorted(Path(sp).glob("nvidia/*/lib/lib*.so*"))
    pending, loaded = libs, 0
    for _ in range(4):  # dependency order is unknown: retry until nothing new loads
        rest = []
        for lib in pending:
            try:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                loaded += 1
            except OSError:
                rest.append(lib)
        if len(rest) == len(pending):
            break
        pending = rest
    return loaded


def model_files(model_dir: Path) -> tuple[str, str, str]:
    """int8 export (CPU) or fp32 export (GPU: int8 ops fall back to CPU on the CUDA provider)."""
    if (model_dir / "encoder.int8.onnx").exists():
        return "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"
    return "encoder.onnx", "decoder.onnx", "joiner.onnx"


def get_recognizer(model_dir: Path, threads: int, provider: str = "cpu") -> Any:
    if provider == "cuda" and threading.current_thread().name.split("_")[0] != "asr-cuda":
        return on_gpu_thread(lambda: get_recognizer(model_dir, threads, provider))
    import sherpa_onnx

    key = (str(model_dir), threads, provider)
    with _lock:
        rec = _recognizers.get(key)
        if rec is None:
            if provider == "cuda":
                global used_cuda
                used_cuda = True
                preload_cuda_libs()
            enc, dec, join = model_files(model_dir)
            rec = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(model_dir / "tokens.txt"),
                encoder=str(model_dir / enc),
                decoder=str(model_dir / dec),
                joiner=str(model_dir / join),
                num_threads=threads,
                sample_rate=SR,
                decoding_method="greedy_search",
                enable_endpoint_detection=False,
                provider=provider,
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

    def __init__(self, model_dir: Path, language: str, threads: int = 4, provider: str = "cpu") -> None:
        key = language_key(language)
        if key is None:
            raise ValueError(f"Nemotron 3.5 does not support language {language!r}")
        self.language = language
        self._key = key
        self.provider = provider
        self._rec = get_recognizer(model_dir, threads, provider)
        self._gpu = provider == "cuda"
        self._rtf = RtfMeter()
        self._stream = self._new_stream()
        self._last = ""

    def _run[R](self, fn: Callable[[], R]) -> R:
        return on_gpu_thread(fn) if self._gpu else fn()

    def _new_stream(self) -> Any:
        def make() -> Any:
            st = self._rec.create_stream()
            st.set_option("language", self._key)
            return st

        return self._run(make)

    def accept(self, pcm: PCM) -> None:
        data = np.ascontiguousarray(pcm, dtype=np.float32)

        def feed() -> None:
            self._stream.accept_waveform(SR, data)
            while self._rec.is_ready(self._stream):
                self._rec.decode_stream(self._stream)

        with self._rtf.timed() as t:
            t.audio = pcm.size / SR
            self._run(feed)

    def poll(self) -> ASRUpdate | None:
        text: str = self._run(lambda: str(self._rec.get_result(self._stream)))
        if text == self._last:
            return None
        self._last = text
        return ASRUpdate(text, stable_prefix_rnnt(text))

    def finalize(self) -> str:
        return self._run(lambda: str(self._rec.get_result(self._stream)))

    def reset(self) -> None:
        self._stream = self._new_stream()
        self._last = ""

    def set_language(self, language: str) -> bool:
        """For the next stream (the caller resets in a pause, DL-99); False = not supported."""
        key = language_key(language)
        if key is None:
            return False
        self.language, self._key = language, key
        return True

    def realtime_factor(self) -> float:
        return self._rtf.value
