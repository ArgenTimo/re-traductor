"""Careful second pass (TRANSLATION §6, DL-42).

The fast pass shows a translation as early as possible and sacrifices quality: short utterances,
forced cuts in the middle of a sentence, little context. Meanwhile the refiner walks the lane
history from the oldest unrefined piece, takes a block of finished, settled sentences and
re-translates it as one text with the previous refined blocks as context. The result replaces the
fast text on screen (drawn in ``refined_color``) and goes to the session log.

It is the lowest-priority job on the translator: it waits until no final and no incoming
partial is being translated, does one request at a time and pauses while translation is slow.

Engines (``[mt.refine] backend``):
- ``local`` — the same Hy-MT2 server, with background context (no extra memory);
- ``assist`` — the reply-suggestion LLM (Qwen3-4B), prompted as a careful translator/editor;
- ``claude-cli`` / ``claude-api`` — Claude (opt-in: uses the user's subscription/key).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

import httpx

from callsubs import logs
from callsubs.bus import TranslatorTag
from callsubs.config import LANES, Lane
from callsubs.mt import languages
from callsubs.mt.base import MTRequest, Translator, TranslatorError, clean_output, max_tokens_for
from callsubs.subtitles import RefineJob, SubtitleStore

log = logs.get("mt.refine")

CAREFUL_SYSTEM = (
    "You are a careful professional interpreter. The text is an automatic transcript of live speech: "
    "recognition errors, missing punctuation and sentences split in odd places are common. Translate it "
    "into {lang} so that it reads naturally and faithfully, fixing obvious recognition mistakes from "
    "context. Do not add, summarise or explain anything. Output only the translation."
)


def careful_messages(job: RefineJob, dst: str) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": CAREFUL_SYSTEM.format(lang=languages.name(dst))}]
    if job.context:
        ctx = "\n".join(f"{s}\n→ {t}" for s, t in job.context)
        msgs.append({"role": "user", "content": f"Earlier in the conversation (already translated):\n{ctx}"})
        msgs.append({"role": "assistant", "content": "Understood."})
    user = job.src
    if job.fast:
        user = (f"Source:\n{job.src}\n\nQuick draft translation (may contain mistakes):\n{job.fast}\n\n"
                f"Write the corrected {languages.name(dst)} translation of the source.")
    msgs.append({"role": "user", "content": user})
    return msgs


class ChatTranslator:
    """A careful translator on an OpenAI-compatible llama-server (the reply-suggestion model)."""

    name: TranslatorTag = "local"

    def __init__(self, base: Callable[[], str | None], timeout_sec: float = 20.0) -> None:
        self.base = base
        self._client: httpx.AsyncClient | None = None
        self.timeout = timeout_sec
        self.job: RefineJob | None = None  # the block being refined (context for the prompt)

    async def start(self) -> None:
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, connect=2.0))

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    def supports(self, src: str, dst: str) -> bool:
        return True

    async def translate(self, req: MTRequest) -> AsyncIterator[str]:
        base = self.base()
        if self._client is None or base is None:
            raise TranslatorError("careful translator is not ready")
        job = self.job or RefineJob(req.lane, [], req.text, "", req.context)
        body = {"messages": careful_messages(job, req.dst_lang), "stream": True, "temperature": 0.1,
                "top_p": 0.9, "max_tokens": max_tokens_for(req.text) + 40, "cache_prompt": True}
        parts: list[str] = []
        try:
            async with self._client.stream("POST", f"{base}/v1/chat/completions", json=body) as r:
                if r.status_code != 200:
                    raise TranslatorError(f"HTTP {r.status_code}")
                async for line in r.aiter_lines():
                    if not line.startswith("data: ") or line[6:].strip() == "[DONE]":
                        continue
                    delta = json.loads(line[6:])["choices"][0]["delta"].get("content")
                    if delta:
                        parts.append(delta)
                        yield clean_output("".join(parts))
        except httpx.HTTPError as e:
            raise TranslatorError(f"careful translator request failed: {e}") from e
        if not parts:
            yield ""


@dataclass
class RefineRecord:
    lane: Lane
    ids: list[int]
    src: str
    fast: str
    refined: str | None
    ms: float
    engine: str


class Refiner:
    def __init__(self, store: SubtitleStore, translator: Translator, engine: str,
                 langs: dict[Lane, tuple[str, str]], idle: Callable[[], Awaitable[None]],
                 slow: Callable[[], bool], on_done: Callable[[RefineRecord], None] | None = None,
                 interval: float = 0.4) -> None:
        self.store = store
        self.t = translator
        self.engine = engine
        self.langs = langs
        self.idle = idle  # awaitable that completes when the translator has no urgent work
        self.slow = slow
        self.on_done = on_done
        self.interval = interval
        self._kick = asyncio.Event()
        self.busy = False
        self.done = 0
        self.failed = 0
        self.latency_ms: list[float] = []

    def kick(self) -> None:
        self._kick.set()

    async def run(self) -> None:
        while True:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._kick.wait(), self.interval)
            self._kick.clear()
            if self.slow():
                continue  # translation is behind real time: the fast pass needs it all
            for ln in LANES:  # incoming first
                if ln not in self.langs:
                    continue
                job = self.store.refine_job(ln)
                if job is not None:
                    await self._do(job)
                    self._kick.set()  # more may be waiting
                    break

    async def _do(self, job: RefineJob) -> None:
        await self.idle()
        src, dst = self.langs[job.lane]
        req = MTRequest(job.lane, job.ids[-1], 0, src, dst, job.src, True, context=job.context)
        if isinstance(self.t, ChatTranslator):
            self.t.job = job
        out: str | None = None
        self.busy = True
        t0 = time.monotonic()
        try:
            async for piece in self.t.translate(req):
                out = piece
        except asyncio.CancelledError:
            raise
        except Exception as e:  # keep the fast text, move on
            log.debug("refinement failed", error=str(e))
            out = None
        finally:
            self.busy = False
        ms = (time.monotonic() - t0) * 1000
        ok = bool(out and out.strip())
        if ok:
            self.done += 1
            self.latency_ms = [*self.latency_ms[-199:], ms]
        else:
            self.failed += 1
        self.store.apply_refined(job.lane, job.ids, out if ok else None)
        if self.on_done is not None:
            self.on_done(RefineRecord(job.lane, job.ids, job.src, job.fast, out if ok else None, ms, self.engine))

    def stats(self) -> dict[str, object]:
        lat = sorted(self.latency_ms)
        return {"engine": self.engine, "done": self.done, "failed": self.failed,
                "p50_ms": round(lat[len(lat) // 2]) if lat else None}
