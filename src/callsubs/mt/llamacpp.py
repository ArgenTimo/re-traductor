"""Local translation: Hy-MT2 (or TranslateGemma) via llama-server (TRANSLATION §2.1).

CallSubs starts and supervises ``llama-server`` (``mt.local.manage_server``) or uses an
external URL. Requests go to the OpenAI-compatible ``/v1/chat/completions`` with
``stream=true`` and NO system prompt; prompt templates are the model card's.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from urllib.parse import urlparse

import httpx

from callsubs import logs, models, proc
from callsubs.bus import TranslatorTag
from callsubs.config import MtLocalConfig
from callsubs.mt import languages
from callsubs.mt.base import MTRequest, TranslatorError, clean_output, max_tokens_for
from callsubs.proc import no_console

log = logs.get("mt.local")

DEFAULT_TMPL = (
    "Translate the following text into {lang}. Note that you should only output the translated result "
    "without any additional explanation:\n\n{text}"
)
TERMS_TMPL = (
    "Reference the following translations:\n{terms}\n\nTranslate the following text into {lang}. "
    "Note that you must ONLY output the translated result without any additional explanation:\n\n{text}"
)
BACKGROUND_TMPL = (
    "[Background Information]\n{background}\n\nPlease translate the following text into {lang}, taking the "
    "provided background information into consideration. Only output the translated result.\n\n"
    "[Source Text]\n{text}"
)


def build_prompt(req: MTRequest, use_context: bool) -> str:
    lang = languages.hymt2_name(req.dst_lang)
    if req.glossary:
        terms = "\n".join(f"{a} translates to {b}" for a, b in req.glossary.items())
        return TERMS_TMPL.format(terms=terms, lang=lang, text=req.text)
    if use_context and req.context:
        background = " ".join(src for src, _ in req.context[-2:])
        return BACKGROUND_TMPL.format(background=background, lang=lang, text=req.text)
    return DEFAULT_TMPL.format(lang=lang, text=req.text)


def resolve_gpu_layers(cfg: MtLocalConfig, binary: Path | None) -> int:
    if cfg.gpu_layers != "auto":
        return int(cfg.gpu_layers)
    gpu_build = binary is not None and models.llama_server_has_gpu_backend(binary)
    return 99 if gpu_build and (models.has_vulkan_gpu() or models.nvidia_ok()) else 0


def list_devices(binary: Path) -> list[tuple[str, str]]:
    """[(id, description)] from ``llama-server --list-devices`` (e.g. ("Vulkan1", "NVIDIA GeForce ..."))."""
    import subprocess

    try:
        out = subprocess.run([str(binary), "--list-devices"], capture_output=True, text=True, timeout=20,
                             **no_console())
    except (OSError, subprocess.SubprocessError):
        return []
    devs = []
    for line in (out.stdout + out.stderr).splitlines():
        line = line.strip()
        if ":" in line and line.split(":", 1)[0] and line.split(":", 1)[0][-1].isdigit():
            ident, desc = line.split(":", 1)
            if " " not in ident:
                devs.append((ident, desc.strip()))
    return devs


_DISCRETE = ("nvidia", "geforce", "rtx", "radeon rx", "radeon pro", "arc a", "arc b")


def pick_device(pref: str, devices: list[tuple[str, str]]) -> str | None:
    """Prefer a discrete GPU: splitting layers between an iGPU and a dGPU is slower than the dGPU
    alone (Hy-MT2 1.8B: 146 vs 173 tok/s on RTX 3070 + Radeon iGPU, DL-21)."""
    if pref != "auto":
        return pref
    usable = [(i, d) for i, d in devices if "llvmpipe" not in d.lower()]
    for i, d in usable:
        if any(k in d.lower() for k in _DISCRETE):
            return i
    return usable[0][0] if usable else None


def model_file(name: str) -> Path:
    if name not in models.REGISTRY:
        raise TranslatorError(f"unknown local MT model {name!r}")
    return models.model_path(name)


class LlamaServer:
    """Supervised llama-server process: start, health-check, restart with backoff."""

    def __init__(self, cfg: MtLocalConfig, on_state: Callable[[bool, str], None] | None = None,
                 ctx: int = 2048, slots: int | None = None, name: str = "llama-server",
                 fit: bool = False) -> None:
        self.cfg = cfg
        self.fit = fit  # let llama.cpp offload only what fits in the free VRAM (assist, DL-30)
        self.ctx = ctx
        self.slots = slots
        self.name = name
        u = urlparse(cfg.url)
        self.host = u.hostname or "127.0.0.1"
        self.port = u.port or 18731
        self.proc: asyncio.subprocess.Process | None = None
        self.ready = asyncio.Event()
        self.restarts = 0
        self._stopping = False
        self._task: asyncio.Task[None] | None = None
        self._on_state = on_state
        self.gpu_layers = 0
        self.device: str | None = None

    def argv(self) -> list[str]:
        binary = models.llama_server_bin(self.cfg.server_bin)
        if binary is None:
            raise TranslatorError("llama-server not found: `callsubs models download llama-server` "
                                  "or install llama.cpp")
        mf = model_file(self.cfg.model)
        if not mf.is_file():
            raise TranslatorError(f"model {self.cfg.model} not downloaded: callsubs models download {self.cfg.model}")
        self.gpu_layers = resolve_gpu_layers(self.cfg, binary)
        # CPU: 2 slots (concurrent generations divide the cores); GPU: 4 (partial + final per lane)
        slots = str(self.slots or (4 if self.gpu_layers else 2))
        argv = [str(binary), "-m", str(mf), "--host", self.host, "--port", str(self.port),
                "-c", str(self.ctx), "-np", slots, "--cont-batching", "--no-webui", "-t", str(self.cfg.threads),
                "--log-disable"]
        if self.fit and self.gpu_layers:
            argv += ["--fit", "on", "--fit-target", "400", "--fit-ctx", str(self.ctx)]
        else:
            argv += ["-ngl", str(self.gpu_layers)]
        self.device = pick_device(self.cfg.device, list_devices(binary)) if self.gpu_layers else None
        if self.device:
            argv += ["--device", self.device]
        return argv

    async def start(self) -> None:
        self._task = asyncio.create_task(self._supervise(), name=self.name)

    async def _supervise(self) -> None:
        backoff = 0.5
        while not self._stopping:
            try:
                argv = self.argv()
            except TranslatorError as e:
                self._state(False, str(e))
                await asyncio.sleep(5)
                continue
            log.info("starting llama-server", model=self.cfg.model, ngl=self.gpu_layers, device=self.device,
                     threads=self.cfg.threads)
            env = {**os.environ, "LLAMA_ARG_LOG_DISABLE": "1"}
            self.proc = await proc.spawn(argv,
                                         stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                                         stdin=asyncio.subprocess.DEVNULL, env=env)
            if await self._wait_healthy(timeout=60):
                backoff = 0.5
                self.ready.set()
                self._state(True, "ready")
            code = await self.proc.wait()
            self.ready.clear()
            if self._stopping:
                break
            self.restarts += 1
            self._state(False, f"llama-server exited with code {code}")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 5.0)

    async def _wait_healthy(self, timeout: float) -> bool:
        url = f"http://{self.host}:{self.port}/health"
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        async with httpx.AsyncClient(timeout=1.0) as c:
            while loop.time() < deadline:
                if self.proc is None or self.proc.returncode is not None:
                    return False
                with contextlib.suppress(httpx.HTTPError):
                    if (await c.get(url)).status_code == 200:
                        return True
                await asyncio.sleep(0.1)
        return False

    def _state(self, ok: bool, msg: str) -> None:
        if not ok:
            log.warning("llama-server problem", msg=msg)
        if self._on_state:
            self._on_state(ok, msg)

    async def stop(self) -> None:
        self._stopping = True
        await proc.terminate(self.proc)
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task


class LlamaCppTranslator:
    name: TranslatorTag = "local"

    def __init__(self, cfg: MtLocalConfig, on_state: Callable[[bool, str], None] | None = None,
                 context_for_partials: bool = False) -> None:
        self.cfg = cfg
        self.server = LlamaServer(cfg, on_state) if cfg.manage_server else None
        self.base = f"http://{self.server.host}:{self.server.port}" if self.server else cfg.url.rstrip("/")
        self._client: httpx.AsyncClient | None = None
        self.context_for_partials = context_for_partials

    async def start(self) -> None:
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=2.0))
        if self.server:
            await self.server.start()

    async def wait_ready(self, timeout: float = 60.0) -> bool:
        if self.server is None:
            return True
        try:
            await asyncio.wait_for(self.server.ready.wait(), timeout)
            return True
        except TimeoutError:
            return False

    async def close(self) -> None:
        if self.server:
            await self.server.stop()
        if self._client:
            await self._client.aclose()

    def supports(self, src: str, dst: str) -> bool:
        if self.cfg.model.startswith("hy-mt2"):
            return languages.hymt2_supports(src) and languages.hymt2_supports(dst)
        return True

    async def translate(self, req: MTRequest) -> AsyncIterator[str]:
        if self._client is None:
            raise TranslatorError("translator not started")
        if self.server is not None and not self.server.ready.is_set():
            raise TranslatorError("llama-server is not ready")
        prompt = build_prompt(req, use_context=req.final or self.context_for_partials)
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "top_k": self.cfg.top_k,
            "repeat_penalty": self.cfg.repetition_penalty,
            "max_tokens": max_tokens_for(req.text),
            "cache_prompt": True,
        }
        parts: list[str] = []
        try:
            async with self._client.stream("POST", f"{self.base}/v1/chat/completions", json=body) as r:
                if r.status_code != 200:
                    raise TranslatorError(f"llama-server HTTP {r.status_code}")
                async for line in r.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data.strip() == "[DONE]":
                        break
                    delta = json.loads(data)["choices"][0]["delta"].get("content")
                    if delta:
                        parts.append(delta)
                        yield clean_output("".join(parts))
        except httpx.HTTPError as e:
            raise TranslatorError(f"llama-server request failed: {e}") from e
        if not parts:
            yield ""
