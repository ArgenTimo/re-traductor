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
- ``claude-cli`` / ``claude-api`` — Claude (opt-in: uses the user's subscription/key);
- ``provider:<name>`` — any OpenAI-compatible LLM API or DeepL (``mt/providers.py``).

Each lane has its own engine (``[lanes.<lane>] careful``, DL-49). Extra job sources (``extra``) come
after both lanes: the self-check of the conversation panel (DL-98).
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from callsubs import logs
from callsubs.config import LANES, Lane
from callsubs.mt import languages
from callsubs.mt.base import MTRequest, Translator
from callsubs.subtitles import RefineJob, SubtitleStore

log = logs.get("mt.refine")

@dataclass
class RefineRecord:
    lane: Lane
    ids: list[int]
    src: str
    fast: str
    refined: str | None
    ms: float
    engine: str


@dataclass
class ExtraSource:
    """Careful jobs outside the store's lanes (lowest priority): ``job`` gives the next one, ``apply``
    takes the result (None = failed)."""

    name: str
    translator: Translator
    langs: tuple[str, str]
    job: Callable[[], RefineJob | None]
    apply: Callable[[list[int], str | None], None]
    engine: str = ""
    done: int = field(default=0)


class Refiner:
    def __init__(self, store: SubtitleStore, translators: dict[Lane, Translator], engines: dict[Lane, str],
                 langs: dict[Lane, tuple[str, str]], idle: Callable[[], Awaitable[None]],
                 slow: Callable[[], bool], on_done: Callable[[RefineRecord], None] | None = None,
                 interval: float = 0.4) -> None:
        self.store = store
        self.t = translators
        self.engines = engines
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
        self.extra: list[ExtraSource] = []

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
                if ln not in self.t:
                    continue
                job = self.store.refine_job(ln)
                if job is not None:
                    await self._do(job)
                    self._kick.set()  # more may be waiting
                    break
            else:
                for ex in self.extra:
                    job = ex.job()
                    if job is not None:
                        await self._do_extra(ex, job)
                        self._kick.set()
                        break

    async def _do_extra(self, ex: ExtraSource, job: RefineJob) -> None:
        await self.idle()
        if self.slow():
            return
        src, dst = ex.langs
        req = MTRequest(job.lane, job.ids[-1], 0, src, dst, job.src, True, context=job.context, draft=job.fast)
        out = await self._run(ex.translator, req)
        ex.done += out is not None
        ex.apply(job.ids, out)

    async def _run(self, tr: Translator, req: MTRequest) -> str | None:
        out: str | None = None
        self.busy = True
        try:
            async for piece in tr.translate(req):
                out = piece
        except asyncio.CancelledError:
            raise
        except Exception as e:  # keep the fast text, move on
            log.debug("refinement failed", error=str(e))
            out = None
        finally:
            self.busy = False
        return out if out and out.strip() else None

    async def _do(self, job: RefineJob) -> None:
        src, dst = self.langs[job.lane]
        if languages.same(src, dst):  # spoken in the reader's language (DL-99): nothing to re-translate
            self.store.apply_refined(job.lane, job.ids, None)
            return
        await self.idle()
        req = MTRequest(job.lane, job.ids[-1], 0, src, dst, job.src, True, context=job.context, draft=job.fast)
        t0 = time.monotonic()
        out = await self._run(self.t[job.lane], req)
        ms = (time.monotonic() - t0) * 1000
        ok = out is not None
        if ok:
            self.done += 1
            self.latency_ms = [*self.latency_ms[-199:], ms]
        else:
            self.failed += 1
        self.store.apply_refined(job.lane, job.ids, out if ok else None)
        if self.on_done is not None:
            self.on_done(RefineRecord(job.lane, job.ids, job.src, job.fast, out if ok else None, ms,
                                      self.engines[job.lane]))

    def stats(self) -> dict[str, object]:
        lat = sorted(self.latency_ms)
        return {"engine": self.engines.get("incoming") or next(iter(self.engines.values()), None),
                "engines": dict(self.engines), "done": self.done, "failed": self.failed,
                "p50_ms": round(lat[len(lat) // 2]) if lat else None}
