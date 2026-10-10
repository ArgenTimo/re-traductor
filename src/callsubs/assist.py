"""Reply suggestions ("assist"): when the other side finishes a remark or question, a local
LLM drafts 1–2 short replies in my language. Shown only to me — the store hides the assist
overlay in share mode and with hide_all. No cloud service is involved.

Runs its own supervised llama-server (Qwen3-4B-Instruct by default) on the GPU if present.
A new incoming utterance cancels a suggestion that is still being generated.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections import deque
from collections.abc import Callable

import httpx

from callsubs import logs, models
from callsubs.config import AssistConfig, Config, MtLocalConfig
from callsubs.mt import languages
from callsubs.mt.llamacpp import LlamaServer

log = logs.get("assist")

SYSTEM = (
    "You help a person during a live voice call. You see the recent conversation between THEM "
    "and ME. Suggest what ME could say next. Give 1 or 2 options, each one short spoken sentence "
    "(at most 15 words), natural and polite, matching the topic. If THEM asked a question, answer "
    "it directly in a reasonable way. Write in {lang}. Output only the options, one per line, each "
    "starting with \"• \". No explanations."
)


def build_messages(history: list[tuple[str, str]], lang: str) -> list[dict[str, str]]:
    """history: [("THEM"|"THEM?"|"ME", text)], the last item is THEM's latest remark; "THEM?" — a question
    (found by its words, "?" and intonation, DL-80): the options must answer it."""
    lines = [f"THEM (asks): {text}" if who == "THEM?" else f"{who}: {text}" for who, text in history]
    asked = bool(history) and history[-1][0] == "THEM?"
    user = "Conversation:\n" + "\n".join(lines) + ("\n\nTHEM just asked ME a question. What could ME answer?"
                                                   if asked else "\n\nWhat could ME reply now?")
    return [{"role": "system", "content": SYSTEM.format(lang=languages.name(lang))},
            {"role": "user", "content": user}]


def clean(text: str) -> str:
    out = []
    for line in text.splitlines():
        line = line.strip().lstrip("-*•").strip()
        if line:
            out.append(f"• {line}")
    return "\n".join(out[:2])


def _same(a: str, b: str) -> bool:
    """The same remark, whatever sign the question marking put at its end."""
    def norm(s: str) -> str:
        return s.strip().rstrip(".?!…»\"')").lower()
    return norm(a) == norm(b)


def available(cfg: Config) -> bool:
    a = cfg.assist
    return (a.enabled and a.model in models.REGISTRY and models.is_installed(a.model)
            and models.llama_server_bin(cfg.mt.local.server_bin) is not None)


class Assistant:
    def __init__(self, cfg: Config, show: Callable[[str], None], health: Callable[[str, bool, str], None],
                 suggest: bool = True) -> None:
        self.cfg = cfg
        self.suggest = suggest  # False: the server only serves the careful translation pass (DL-42)
        self.a: AssistConfig = cfg.assist
        self.show = show
        self.health = health
        local = MtLocalConfig(model=self.a.model, server_bin=cfg.mt.local.server_bin, threads=self.a.threads,
                              url=self.a.url, gpu_layers=self.a.gpu_layers, device=self.a.device)
        self.server = LlamaServer(local, lambda ok, msg: health("assist", ok, msg), ctx=2048, slots=1,
                                  name="llama-server-assist", fit=True)
        self.history: deque[tuple[str, str]] = deque(maxlen=max(2, self.a.context_turns * 2))
        self._job: asyncio.Task[None] | None = None
        self._warm: asyncio.Task[None] | None = None
        self._client: httpx.AsyncClient | None = None
        self.latency_ms: deque[float] = deque(maxlen=200)
        self._for: str | None = None  # the remark the current suggestion answers

    async def start(self) -> None:
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.a.timeout_sec, connect=2.0))
        await self.server.start()
        self._warm = asyncio.create_task(self._warm_up(), name="assist-warmup")

    async def _warm_up(self) -> None:
        """Load the prompt cache with the system prompt: the first real suggestion is then fast."""
        try:
            await asyncio.wait_for(self.server.ready.wait(), 120)
        except TimeoutError:
            return
        assert self._client is not None
        body = {"messages": build_messages([("THEM", "Hello!")], self.cfg.session.mine), "max_tokens": 1,
                "cache_prompt": True}
        with contextlib.suppress(httpx.HTTPError):
            await self._client.post(f"http://{self.server.host}:{self.server.port}/v1/chat/completions", json=body)

    async def close(self) -> None:
        self.cancel()
        if self._warm is not None:
            self._warm.cancel()
        await self.server.stop()
        if self._client is not None:
            await self._client.aclose()

    def cancel(self) -> None:
        if self._job is not None and not self._job.done():
            self._job.cancel()

    # events from the app (finals only: the text of a finished utterance)
    def heard(self, text: str) -> None:
        """THEM finished an utterance → remember it and draft replies (with ``only_questions``: only for
        a question; one that only the intonation reveals comes a moment later through ``asked``)."""
        if not text.strip():
            return
        from callsubs.questions import is_question

        ask = is_question(text.strip(), self.cfg.lane_langs("incoming")[0])
        self.history.append(("THEM?" if ask else "THEM", text.strip()))
        self.cancel()
        self._for = None
        if self.suggest and (ask or not self.a.only_questions) and \
                (ask or len(text.split()) >= self.a.min_words):
            self._start(text.strip())

    def asked(self, text: str) -> None:
        """The latest remark turned out to be a question (intonation, the careful pass): mark it and, if no
        suggestion answered it yet, draft one."""
        text = text.strip()
        if not self.history or not text:
            return
        who, last = self.history[-1]
        if who == "ME" or not _same(last, text):
            return
        self.history[-1] = ("THEM?", last)
        if self.suggest and self._for != last:
            self.cancel()
            self._start(last)

    def _start(self, remark: str) -> None:
        self._for = remark
        self._job = asyncio.create_task(self._suggest(list(self.history)), name="assist")

    def said(self, text: str) -> None:
        if text.strip():
            self.history.append(("ME", text.strip()))

    def them_speaking(self) -> None:
        """THEM continues talking: a suggestion for an unfinished thought is not useful yet."""
        self.cancel()

    async def _suggest(self, history: list[tuple[str, str]]) -> None:
        if not self.server.ready.is_set() or self._client is None:
            return
        lang = self.cfg.session.mine if self.a.language == "mine" else self.cfg.lane_langs("outgoing")[1]
        body = {"messages": build_messages(history, lang), "stream": True, "temperature": 0.4,
                "top_p": 0.9, "max_tokens": 80, "cache_prompt": True}
        url = f"http://{self.server.host}:{self.server.port}/v1/chat/completions"
        t0 = time.monotonic()
        parts: list[str] = []
        try:
            async with self._client.stream("POST", url, json=body) as r:
                if r.status_code != 200:
                    raise httpx.HTTPError(f"HTTP {r.status_code}")
                async for line in r.aiter_lines():
                    if not line.startswith("data: ") or line[6:].strip() == "[DONE]":
                        continue
                    delta = json.loads(line[6:])["choices"][0]["delta"].get("content")
                    if delta:
                        parts.append(delta)
            text = clean("".join(parts))
            self.latency_ms.append((time.monotonic() - t0) * 1000)
            if text:
                self.show(text)
            self.health("assist", True, "ok")
        except asyncio.CancelledError:
            raise
        except (httpx.HTTPError, ValueError, KeyError) as e:
            self.health("assist", False, str(e)[:120])


