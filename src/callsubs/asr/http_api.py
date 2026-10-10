"""Speech recognition through an OpenAI-compatible ``/audio/transcriptions`` API (DL-49):
OpenAI, Groq, a local faster-whisper-server/speaches or whisper.cpp server …

Same pseudo-streaming as ``whisper-chunked``: every ``partial_step_sec`` the growing phrase is
re-sent (local agreement gives the stable prefix), at the pause the whole phrase once more for the
final. ``partial_step_sec = 0`` sends only the final — cheapest, but no live words. Runs in the
lane's ASR thread (synchronous HTTP).
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np

from callsubs.asr.base import PCM
from callsubs.asr.whisper_chunked import WhisperChunkedASR
from callsubs.config import ProviderConfig
from callsubs.mt.providers import provider_key

SR = 16000


@dataclass(frozen=True, slots=True)
class _Seg:
    text: str


def wav_bytes(pcm: PCM) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


class HttpTranscriber:
    """faster-whisper-like ``transcribe()`` over HTTP (so ``WhisperChunkedASR`` can drive it)."""

    def __init__(self, name: str, prov: ProviderConfig, transport: httpx.BaseTransport | None = None) -> None:
        self.url = prov.base_url.rstrip("/") + "/audio/transcriptions"
        self.model = prov.model or "whisper-1"
        self.key = provider_key(name, prov)
        self.prompt = prov.prompt
        self.client = httpx.Client(timeout=httpx.Timeout(prov.timeout_sec, connect=3.0), transport=transport)

    def transcribe(self, audio: PCM, language: str | None = None, **_: Any) -> tuple[list[_Seg], None]:
        data: dict[str, str] = {"model": self.model, "response_format": "json"}
        if language:
            data["language"] = language
        if self.prompt:
            data["prompt"] = self.prompt
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        r = self.client.post(self.url, data=data, files={"file": ("speech.wav", wav_bytes(audio), "audio/wav")},
                             headers=headers)
        if r.status_code != 200:
            raise RuntimeError(f"transcription API HTTP {r.status_code}: {r.text[:200]}")
        return [_Seg(str(r.json().get("text") or "").strip())], None


class HttpApiASR(WhisperChunkedASR):
    name = "api"

    def __init__(self, name: str, prov: ProviderConfig, language: str, transcriber: Any = None) -> None:
        step = prov.partial_step_sec if prov.partial_step_sec > 0 else 3600.0
        super().__init__(None, "auto", step_sec=step, max_buffer_sec=25.0,  # type: ignore[arg-type]
                         model=transcriber or HttpTranscriber(name, prov))
        self.language = language.split("-")[0].lower()
