"""My cloned voice as a dub engine ``clone:<voice>`` (DL-63).

Zero-shot cloning with Qwen3-TTS 0.6B (Apache-2.0; ru, en, es, de, fr, it, pt, zh, ja, ko) from a
calibration sample (voice_profiles.py). It runs in a separate venv with PyTorch
(``~/.local/share/callsubs/venvs/voiceclone``), installed from the panel ("Voice calibration" →
"Install") — never in the core's environment. ``faster-qwen3-tts`` (CUDA graphs) makes it faster
than real time on a laptop RTX 3070 (≈0.6–0.75 s per second of speech, ~16 s start-up); Piper stays
the fastest engine.

The core starts the worker (``tts/clone_worker.py serve``) as a child process on 127.0.0.1 and
talks to it like to any OpenAI-compatible speech server.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import secrets
import shutil
from collections.abc import Callable
from pathlib import Path

import httpx

from callsubs import logs, paths, proc
from callsubs.tts.base import Speech, TTSError
from callsubs.tts.engines import decode_wav

log = logs.get("tts.clone")

PACKAGES = ["faster-qwen3-tts==0.5.4", "transformers==5.15.1", "soundfile", "librosa"]
LANGUAGES = ("ru", "en", "es", "de", "fr", "it", "pt", "zh", "ja", "ko")


def venv_dir() -> Path:
    return paths.data_dir() / "venvs" / "voiceclone"


def venv_python() -> Path:
    return venv_dir() / "bin" / "python"


def worker_script() -> Path:
    return Path(__file__).with_name("clone_worker.py")


def installed() -> bool:
    site = venv_dir() / "lib"
    return venv_python().is_file() and any(site.glob("python3*/site-packages/faster_qwen3_tts/__init__.py"))


async def install(progress: Callable[[str], None] | None = None) -> None:
    """Create the venv and install the cloning stack (~6 GB with PyTorch/CUDA). The model itself
    (~2 GB) is downloaded by Hugging Face on the first start."""
    say = progress or (lambda m: None)
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is needed to install the voice cloning engine: https://docs.astral.sh/uv/")

    async def run(*argv: str) -> None:
        p = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.PIPE,
                                                 stderr=asyncio.subprocess.STDOUT)
        assert p.stdout is not None
        async for line in p.stdout:
            text = line.decode(errors="replace").strip()
            if text:
                say(text[:160])
        if await p.wait() != 0:
            raise RuntimeError(f"{' '.join(argv[:3])} … failed")

    venv_dir().parent.mkdir(parents=True, exist_ok=True)
    if not venv_python().is_file():
        say("creating the environment…")
        await run(uv, "venv", str(venv_dir()), "--python", "3.12")
    say("installing PyTorch and Qwen3-TTS (several GB)…")
    await run(uv, "pip", "install", "--python", str(venv_python()), *PACKAGES)
    say("done")


class CloneEngine:
    """Owns its worker: a random token for every request, the port the worker itself announces — an
    endpoint someone else opened is never used (security review)."""

    name = "clone"

    def __init__(self, voice: str, lang: str, start_timeout: float = 300.0) -> None:
        self.voice = voice
        self.lang = lang
        self.start_timeout = start_timeout
        self.token = secrets.token_urlsafe(32)
        self.port = 0
        self._p: asyncio.subprocess.Process | None = None
        self._client: httpx.AsyncClient | None = None

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def start(self) -> None:
        if not installed():
            raise TTSError("the voice cloning engine is not installed (panel → Voice calibration → Install)")
        from callsubs.voice_profiles import voices_dir

        if not (voices_dir() / self.voice / "ref.wav").is_file():
            raise TTSError(f"no calibrated voice {self.voice!r} (panel → Voice calibration)")
        env = {**os.environ, "CALLSUBS_CLONE_TOKEN": self.token}
        self._p = await proc.spawn(
            [str(venv_python()), str(worker_script()), "serve", "--voices", str(voices_dir())],
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, env=env)
        assert self._p.stdout is not None
        try:
            while True:  # the worker announces the port it bound (stray library output is skipped)
                line = await asyncio.wait_for(self._p.stdout.readline(), self.start_timeout)
                if not line:
                    raise TTSError(f"the voice cloning worker exited ({self._p.returncode})")
                with contextlib.suppress(ValueError):
                    msg = json.loads(line)
                    if isinstance(msg, dict) and msg.get("ready"):
                        self.port = int(msg["port"])
                        break
        except TimeoutError as e:
            raise TTSError("the voice cloning worker did not start in time") from e
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=2.0),
                                         headers={"Authorization": f"Bearer {self.token}"})
        self._drain = asyncio.ensure_future(self._discard_stdout())
        # the first sentences of a fresh worker are slow (the voice prompt is built, CUDA graphs warm up
        # for new lengths): pay that during the start-up, not in the middle of the speech
        warm = {"ru": ["Привет.", "Это короткая проверка голоса перед началом.",
                       "Сейчас начнётся озвучка, и голос будет звучать естественно и без задержек."]}.get(
            self.lang.split("-")[0], ["Hello.", "This is a short voice check before we start.",
                                      "Dubbing starts now, and the voice should sound natural and without delay."])
        for text in warm:
            with contextlib.suppress(TTSError):
                await self.synthesize(text)
        log.info("cloned voice ready", voice=self.voice)

    async def _discard_stdout(self) -> None:
        assert self._p is not None and self._p.stdout is not None
        with contextlib.suppress(Exception):
            while await self._p.stdout.read(65536):
                pass

    async def synthesize(self, text: str, speed: float = 1.0) -> Speech:
        if self._client is None:
            raise TTSError("not started")
        body = {"input": text, "voice": self.voice, "language": self.lang, "speed": speed,
                "response_format": "wav"}
        try:
            r = await self._client.post(f"{self.base}/v1/audio/speech", json=body)
        except httpx.HTTPError as e:
            raise TTSError(f"voice cloning worker: {e}") from e
        if r.status_code != 200:
            raise TTSError(f"voice cloning worker HTTP {r.status_code}: {r.text[:200]}")
        return decode_wav(r.content)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
        if self._p is not None:
            await proc.terminate(self._p, grace=3.0)


async def once(voice: str, lang: str, text: str, out: Path) -> str:
    """The panel's "Listen": a one-shot run of the worker (loads the model, says it, exits)."""
    from callsubs.voice_profiles import voices_dir

    p = await asyncio.create_subprocess_exec(
        str(venv_python()), str(worker_script()), "once", "--voices", str(voices_dir()), "--voice", voice,
        "--lang", lang, "--text", text, "--out", str(out),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    stdout, _ = await p.communicate()
    if p.returncode != 0:
        raise TTSError(f"voice cloning failed (exit {p.returncode})")
    return stdout.decode(errors="replace").strip().splitlines()[-1] if stdout else ""


__all__ = ["CloneEngine", "install", "installed", "once"]
