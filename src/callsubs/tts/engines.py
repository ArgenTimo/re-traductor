"""Built-in synthesis engines and the factory (DL-55)."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import io
import os
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import numpy as np

from callsubs import logs, models
from callsubs.config import Config, DubLane, Lane, ProviderConfig, provider_ref
from callsubs.proc import no_console
from callsubs.tts.base import PCM, Speech, TTSEngine, TTSError

log = logs.get("tts")


def decode_wav(data: bytes) -> Speech:
    try:
        with wave.open(io.BytesIO(data)) as w:
            raw = w.readframes(w.getnframes())
            rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
    except (wave.Error, EOFError) as e:
        raise TTSError(f"not a WAV file: {e}") from e
    if width != 2:
        raise TTSError("only 16-bit WAV is supported")
    pcm: PCM = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1).astype(np.float32)
    return Speech(pcm, rate)


def piper_voices(lang: str) -> list[str]:
    """Registry Piper voices for a language, installed ones first."""
    names = [n for n, s in models.REGISTRY.items() if s.kind == "tts" and n != "espeak-ng-data"
             and lang.split("-")[0] in s.languages]
    return sorted(names, key=lambda n: not models.is_installed(n))


class PiperEngine:
    """Piper voices through sherpa-onnx (already a dependency): ~0.3 s per phrase on 2 CPU threads."""

    name = "piper"

    def __init__(self, voice: str, threads: int = 2) -> None:
        self.voice = voice
        self.threads = threads
        self._tts: Any = None
        self._ex = ThreadPoolExecutor(1, thread_name_prefix=f"tts-{voice}")

    async def start(self) -> None:
        for need in (self.voice, "espeak-ng-data"):
            if not models.is_installed(need):
                raise TTSError(f"voice {need} is not installed: callsubs models download {need}")
        loop = asyncio.get_running_loop()
        self._tts = await loop.run_in_executor(self._ex, self._load)

    def _load(self) -> Any:
        import sherpa_onnx

        with contextlib.suppress(OSError, AttributeError):  # this thread only: under the ASR and the translator
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 5)
        d = models.model_dir(self.voice)
        onnx = next(d.glob("*.onnx"))
        cfg = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(onnx), tokens=str(d / "tokens.txt"),
                data_dir=str(models.model_dir("espeak-ng-data") / "espeak-ng-data")),
            num_threads=self.threads, provider="cpu"))
        return sherpa_onnx.OfflineTts(cfg)

    async def synthesize(self, text: str, speed: float = 1.0) -> Speech:
        if self._tts is None:
            raise TTSError("not started")
        loop = asyncio.get_running_loop()
        audio = await loop.run_in_executor(self._ex, lambda: self._tts.generate(text, sid=0, speed=speed))
        return Speech(np.asarray(audio.samples, dtype=np.float32), int(audio.sample_rate))

    async def close(self) -> None:
        self._ex.shutdown(wait=False, cancel_futures=True)


class OpenAITTSEngine:
    """Any OpenAI-compatible ``/audio/speech``: OpenAI, Kokoro-FastAPI, openedai-speech, XTTS/F5 servers
    (a cloned voice of mine served this way plugs in here)."""

    name = "api"

    def __init__(self, name: str, prov: ProviderConfig, voice: str,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        from callsubs.mt.providers import provider_key

        self.url = prov.base_url.rstrip("/") + "/audio/speech"
        self.model = prov.model or "tts-1"
        self.voice = voice or "alloy"
        self.key = provider_key(name, prov)
        self.timeout = prov.timeout_sec
        self.transport = transport
        self._client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, connect=3.0), transport=self.transport)

    async def synthesize(self, text: str, speed: float = 1.0) -> Speech:
        if self._client is None:
            raise TTSError("not started")
        body = {"model": self.model, "voice": self.voice, "input": text, "response_format": "wav", "speed": speed}
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        try:
            r = await self._client.post(self.url, json=body, headers=headers)
        except httpx.HTTPError as e:
            raise TTSError(f"speech API request failed: {e}") from e
        if r.status_code != 200:
            raise TTSError(f"speech API HTTP {r.status_code}: {r.text[:200]}")
        return decode_wav(r.content)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()


class CommandEngine:
    """An external program: the text on stdin, a 16-bit WAV on stdout (piper, espeak-ng --stdout,
    RHVoice, a script around my own model …). Run without a shell, argv from the config."""

    name = "command"

    def __init__(self, argv: list[str], timeout_sec: float = 30.0) -> None:
        if not argv:
            raise TTSError("dub engine 'command' needs [dub.<lane>] command = [program, args …]")
        self.argv = argv
        self.timeout = timeout_sec

    async def start(self) -> None:
        import shutil

        if shutil.which(self.argv[0]) is None:
            raise TTSError(f"command not found: {self.argv[0]}")

    async def synthesize(self, text: str, speed: float = 1.0) -> Speech:
        p = await asyncio.create_subprocess_exec(*self.argv, stdin=asyncio.subprocess.PIPE,
                                                 stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                                                 **no_console())
        try:
            out, _ = await asyncio.wait_for(p.communicate(text.encode()), self.timeout)
        except TimeoutError as e:
            p.kill()
            raise TTSError("synthesis command timed out") from e
        if p.returncode != 0:
            raise TTSError(f"synthesis command exited with {p.returncode}")
        return decode_wav(out)

    async def close(self) -> None:
        return None


def load_plugin(spec: str, lang: str, voice: str, options: dict[str, str]) -> TTSEngine:
    """``plugin:<module>:<Class>`` — the user's own engine (e.g. a voice trained on my recordings)."""
    _, module, cls = spec.split(":", 2)
    try:
        obj = getattr(importlib.import_module(module), cls)(lang, voice, dict(options))
    except Exception as e:
        raise TTSError(f"cannot load {spec}: {e}") from e
    if not isinstance(obj, TTSEngine):
        raise TTSError(f"{spec} does not implement start/synthesize/close")
    return obj


def create(cfg: Config, lane: Lane, lang: str) -> TTSEngine:
    d: DubLane = cfg.dub.lane(lane)
    engine = d.engine
    if engine == "command":
        return CommandEngine(d.command)
    if engine.startswith("plugin:"):
        return load_plugin(engine, lang, d.voice, d.options)
    if engine.startswith("clone:"):
        from callsubs.tts.clone import CloneEngine

        return CloneEngine(engine[6:], lang)
    name = provider_ref(engine)
    if name is not None:
        return OpenAITTSEngine(name, cfg.providers[name], d.voice)
    voice = d.voice or next(iter(piper_voices(lang)), "")
    if not voice:
        raise TTSError(f"no Piper voice for {lang!r}: choose another engine or a voice")
    return PiperEngine(voice)
