"""Per-lane translation scheduling and stabilisation (TRANSLATION §4, DL-8, DL-15).

- partial jobs: at most ONE in flight per lane ("single-flight, latest wins"); the next job
  starts when the previous finishes, no more often than ``debounce`` and only if the source
  grew by a word or its stable prefix changed; the first job waits for ``min_words`` words or
  0.7 s of speech;
- partial translations stream into the overlay token by token (throttled); while a new job's
  output is still a prefix of the previous translation, the previous (longer) text stays;
- finals are never cancelled by partials; a final whose source equals the source of the
  last completed partial reuses that translation instantly; in hybrid mode a refine backend
  (Claude) runs afterwards and replaces the text quietly only if it differs;
- a backend failure shows the source text marked ``untranslated`` and tries the fallback;
- outgoing partials wait while incoming has a job in flight (incoming priority).
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from callsubs import logs
from callsubs.bus import AsrFinal, AsrPartial, MtResult, TranslatorTag
from callsubs.config import Lane
from callsubs.mt.base import MTRequest, Translator, TranslatorError
from callsubs.mt.glossary import Glossary

log = logs.get("mt.scheduler")


def norm_key(text: str) -> str:
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


def common_word_prefix(a: str, b: str) -> int:
    """Char length (in ``b``) of the common prefix of whole words."""
    wa, wb = a.split(), b.split()
    n = 0
    while n < min(len(wa), len(wb)) and wa[n] == wb[n]:
        n += 1
    return len(" ".join(wb[:n])) if n else 0


@dataclass
class TranslatorSet:
    partial: Translator | None
    final: Translator | None
    refine: Translator | None = None
    fallback: Translator | None = None
    debounce_ms: int = 250
    passthrough: bool = False  # their == mine: show transcripts

    def all(self) -> list[Translator]:
        seen: list[Translator] = []
        for t in (self.partial, self.final, self.refine, self.fallback):
            if t is not None and t not in seen:
                seen.append(t)
        return seen


@dataclass
class SchedParams:
    min_words: int = 2
    min_speech_sec: float = 0.7
    final_timeout_sec: float = 6.0
    context_turns: int = 2
    stream_throttle_ms: int = 80
    partials_enabled: bool = True


@dataclass
class Metrics:
    first_token_ms: deque[float] = field(default_factory=lambda: deque(maxlen=500))
    last_token_ms: deque[float] = field(default_factory=lambda: deque(maxlen=500))
    partial_jobs: int = 0
    partial_superseded: int = 0
    finals: int = 0
    finals_from_cache: int = 0
    refine_changed: int = 0
    refine_total: int = 0
    refine_timeouts: int = 0
    refine_skipped: int = 0
    errors: int = 0


class PriorityGate:
    """Shared between lanes: finals before partials (any lane), incoming partials before outgoing.

    On a CPU-bound translator concurrent generations slow each other down; without this, partials
    of the next utterance kept the previous final waiting for seconds (DL-28).
    """

    def __init__(self) -> None:
        self.incoming_idle = asyncio.Event()
        self.incoming_idle.set()
        self.finals_idle = asyncio.Event()
        self.finals_idle.set()
        self._finals = 0

    def final_enter(self) -> None:
        self._finals += 1
        self.finals_idle.clear()

    def final_exit(self) -> None:
        self._finals = max(0, self._finals - 1)
        if self._finals == 0:
            self.finals_idle.set()


Publish = Callable[[MtResult], None]
Health = Callable[[str, bool, str], None]


class LaneTranslator:
    def __init__(self, lane: Lane, src: str, dst: str, tset: TranslatorSet, publish: Publish,
                 params: SchedParams | None = None, glossary: Glossary | None = None,
                 gate: PriorityGate | None = None, health: Health | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.lane = lane
        self.src, self.dst = src, dst
        self.same = False  # switched live into the reader's own language: shown as recognised (DL-99)
        self.t = tset
        self.publish = publish
        self.p = params or SchedParams()
        self.glossary = glossary or Glossary()
        self.gate = gate or PriorityGate()
        self.health = health or (lambda comp, ok, msg: None)
        self.clock = clock
        self.metrics = Metrics()
        self.context: deque[tuple[int, str, str]] = deque(maxlen=max(1, self.p.context_turns))  # (utt, src, dst)
        self._refines: set[asyncio.Task[None]] = set()
        self._wake = asyncio.Event()
        self._finals: asyncio.Queue[AsrFinal] = asyncio.Queue()
        self._tasks: list[asyncio.Task[None]] = []
        # per-utterance state
        self._utt = 0
        self._src = ""
        self._stable = 0
        self._first_partial_t = 0.0
        self._scheduled_src = ""
        self._scheduled_stable = -1
        self._last_job_start = -1e9
        self._inflight: asyncio.Task[None] | None = None
        self._inflight_src = ""
        self._inflight_utt = -1
        self._completed: dict[tuple[int, str], str] = {}  # (utt, norm(src)) → dst
        self._shown = ""
        self._shown_streaming = False
        self._last_completed = ""
        self._rev = 0  # monotonic per lane: a late final of an older utterance is never "stale"
        self._finalized: set[int] = set()

    @property
    def passthrough(self) -> bool:
        return self.t.passthrough or self.same

    def set_langs(self, src: str, dst: str) -> None:
        """New languages from the next request on (the call's languages changed, DL-99)."""
        from callsubs.mt.languages import same

        self.src, self.dst = src, dst
        self.same = same(src, dst)
        self.context.clear()  # the previous pairs would mislead the model

    # ------------------------------------------------------------------ inputs

    def on_partial(self, ev: AsrPartial) -> None:
        if ev.utt_id in self._finalized:
            return
        if ev.utt_id != self._utt:
            self._new_utterance(ev.utt_id, ev.t)
        self._src, self._stable = ev.text, ev.stable_len
        if self.passthrough:  # subtitles without translation: the recognised text IS the subtitle
            self._emit(ev.utt_id, ev.text, ev.text, final=False, translator="none",
                       unstable_from=ev.stable_len if ev.stable_len < len(ev.text) else None)
            return
        self._wake.set()

    def on_final(self, ev: AsrFinal) -> None:
        self.gate.final_enter()
        self._finalized.add(ev.utt_id)
        if len(self._finalized) > 200:
            self._finalized = set(sorted(self._finalized)[-100:])
        self._finals.put_nowait(ev)

    def _new_utterance(self, utt_id: int, t: float) -> None:
        self._utt = utt_id
        self._first_partial_t = self.clock()
        self._scheduled_src = ""
        self._scheduled_stable = -1
        self._completed = {k: v for k, v in self._completed.items() if k[0] >= utt_id - 2}
        self._shown = ""
        self._shown_streaming = False
        self._last_completed = ""

    # ------------------------------------------------------------------ lifecycle

    async def run(self) -> None:
        self._tasks = [asyncio.create_task(self._partial_loop(), name=f"mt-partial-{self.lane}"),
                       asyncio.create_task(self._final_loop(), name=f"mt-final-{self.lane}")]
        try:
            await asyncio.gather(*self._tasks)
        finally:
            for t in self._tasks:
                t.cancel()

    async def stop(self) -> None:
        for t in [*self._tasks, *self._refines, *([self._inflight] if self._inflight else [])]:
            t.cancel()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t

    # ------------------------------------------------------------------ partials

    def _partial_ready(self) -> float | None:
        """None → nothing to do; 0 → start now; >0 → seconds to wait (debounce)."""
        if self.passthrough or self.t.partial is None or not self.p.partials_enabled:
            return None
        if self._utt in self._finalized or not self._src:
            return None
        if self._inflight is not None and not self._inflight.done():
            return None
        words = len(self._src.split())
        speech = self.clock() - self._first_partial_t
        if words < self.p.min_words and speech < self.p.min_speech_sec:
            return self.p.min_speech_sec - speech
        changed = norm_key(self._src) != norm_key(self._scheduled_src)
        more_words = words > len(self._scheduled_src.split())
        stable_changed = self._stable != self._scheduled_stable
        if not (changed and (more_words or stable_changed)):
            return None
        wait = self.t.debounce_ms / 1000 - (self.clock() - self._last_job_start)
        return max(0.0, wait)

    async def _partial_loop(self) -> None:
        while True:
            delay = self._partial_ready()
            if delay is None:
                self._wake.clear()
                await self._wake.wait()
                continue
            if delay > 0:
                self._wake.clear()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), delay)
                continue
            if not self.gate.finals_idle.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.gate.finals_idle.wait(), 0.5)
                continue
            if self.lane == "outgoing" and not self.gate.incoming_idle.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.gate.incoming_idle.wait(), 0.5)
                if not self.gate.incoming_idle.is_set():
                    continue
            self._start_partial()
            await asyncio.sleep(0)

    def _start_partial(self) -> None:
        src, utt = self._src, self._utt
        self._scheduled_src, self._scheduled_stable = src, self._stable
        self._last_job_start = self.clock()
        self._inflight_src = src
        self._inflight_utt = utt
        self.metrics.partial_jobs += 1
        if self.lane == "incoming":
            self.gate.incoming_idle.clear()
        self._inflight = asyncio.create_task(self._run_partial(utt, src), name=f"mt-job-{self.lane}")

    def _context(self) -> list[tuple[str, str]]:
        if not self.p.context_turns:
            return []
        return [(s, d) for _u, s, d in list(self.context)[-self.p.context_turns:]]

    def _remember(self, utt: int, src: str, dst: str) -> None:
        for i, (u, _s, _d) in enumerate(self.context):
            if u == utt:  # late-tail revision or refinement of the same utterance
                self.context[i] = (utt, src, dst)
                return
        self.context.append((utt, src, dst))

    def _req(self, utt: int, text: str, final: bool) -> MTRequest:
        return MTRequest(self.lane, utt, self._rev, self.src, self.dst, text, final, self._context(),
                         self.glossary.terms(self.src, self.dst, text))

    async def _run_partial(self, utt: int, src: str) -> None:
        tr = self.t.partial
        assert tr is not None
        t0 = self.clock()
        first = True
        last_pub = 0.0
        out = ""
        try:
            async for out in tr.translate(self._req(utt, src, False)):
                now = self.clock()
                if first:
                    self.metrics.first_token_ms.append((now - t0) * 1000)
                    first = False
                # once the utterance is final, keep generating (the final reuses the result)
                # but stop drawing partial text
                if self._displayable(utt) and (now - last_pub) * 1000 >= self.p.stream_throttle_ms:
                    last_pub = now
                    self._show_partial(utt, src, out, streaming=True, translator=tr.name)
            self.metrics.last_token_ms.append((self.clock() - t0) * 1000)
            self.health(tr.name, True, "ok")
            self._completed[(utt, norm_key(src))] = out
            if self._displayable(utt):
                self._show_partial(utt, src, out, streaming=False, translator=tr.name)
                self._last_completed = out
        except TranslatorError as e:
            self.metrics.errors += 1
            self.health(tr.name, False, str(e))
            if self._displayable(utt):
                self._emit(utt, src, src, final=False, translator="none", untranslated=True)
        finally:
            if self.lane == "incoming":
                self.gate.incoming_idle.set()
            self._wake.set()

    def _displayable(self, utt: int) -> bool:
        return utt == self._utt and utt not in self._finalized

    def _show_partial(self, utt: int, src: str, out: str, streaming: bool, translator: TranslatorTag) -> None:
        if streaming and self._shown and self._shown.startswith(out):
            return  # new job still catching up with what is on screen: keep the longer text
        stable = common_word_prefix(self._last_completed, out) if self._last_completed else 0
        unstable = stable if streaming or stable < len(out) else None
        if out == self._shown and not streaming and not self._shown_streaming:
            return
        self._shown = out
        self._shown_streaming = streaming
        self._emit(utt, src, out, final=False, translator=translator, streaming=streaming, unstable_from=unstable)

    def _emit(self, utt: int, src: str, text: str, final: bool, translator: TranslatorTag,
              streaming: bool = False, unstable_from: int | None = None, untranslated: bool = False) -> None:
        self._rev += 1
        self.publish(MtResult(self.lane, utt, self._rev, text, final, translator, streaming=streaming,
                              src_text=src, unstable_from=unstable_from, untranslated=untranslated))

    # ------------------------------------------------------------------ finals

    async def _final_loop(self) -> None:
        while True:
            ev = await self._finals.get()
            try:
                await self._handle_final(ev)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # never let one utterance kill the lane
                log.exception("final translation failed", lane=self.lane, error=str(e))
            finally:
                self.gate.final_exit()

    async def _translate_full(self, tr: Translator, req: MTRequest, timeout: float,
                              stream_to: int | None = None) -> str:
        """Run a translation to the end; with ``stream_to`` the growing text is shown (non-final)."""
        async def collect() -> str:
            out = ""
            last_pub = 0.0
            async for piece in tr.translate(req):
                out = piece
                now = self.clock()
                if stream_to is not None and out and (now - last_pub) * 1000 >= self.p.stream_throttle_ms:
                    last_pub = now
                    self._emit(stream_to, req.text, out, final=False, translator=tr.name, streaming=True,
                               unstable_from=0)
            return out

        return await asyncio.wait_for(collect(), timeout)

    async def _handle_final(self, ev: AsrFinal) -> None:
        utt, src = ev.utt_id, ev.text
        self.metrics.finals += 1
        job = self._inflight
        if job is not None and not job.done() and self._inflight_utt == utt:
            if norm_key(self._inflight_src) == norm_key(src):
                # same text as the running partial: let it finish and reuse the result
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await asyncio.wait_for(asyncio.shield(job), self.p.final_timeout_sec)
            else:
                job.cancel()
                self.metrics.partial_superseded += 1
        if not src.strip():
            self._emit(utt, src, "", final=True, translator="none")
            return
        if self.passthrough:
            self._emit(utt, src, src, final=True, translator="none")
            return
        cached = self._completed.get((utt, norm_key(src)))
        dst: str | None = cached
        used: TranslatorTag = self.t.partial.name if (cached is not None and self.t.partial) else "none"
        if cached is not None:
            self.metrics.finals_from_cache += 1
        else:
            for tr in (self.t.final, self.t.fallback):
                if tr is None:
                    continue
                t0 = self.clock()
                try:
                    dst = await self._translate_full(tr, self._req(utt, src, True), self.p.final_timeout_sec,
                                                     stream_to=utt)
                    self.metrics.last_token_ms.append((self.clock() - t0) * 1000)
                    self.health(tr.name, True, "ok")
                    used = tr.name
                    break
                except (TranslatorError, TimeoutError) as e:
                    self.metrics.errors += 1
                    self.health(tr.name, False, f"final: {str(e) or 'timeout'}")
        if dst is None:
            self._emit(utt, src, src, final=True, translator="none", untranslated=True)
            return
        self._emit(utt, src, dst, final=True, translator=used)
        self._remember(utt, src, dst)
        refine = self.t.refine
        if refine is not None and refine is not self.t.final and used != refine.name:
            if len(self._refines) >= 2:
                self.metrics.refine_skipped += 1  # Claude is slower than the conversation: keep local
            else:
                task = asyncio.create_task(self._refine(refine, utt, src, dst), name=f"mt-refine-{self.lane}")
                self._refines.add(task)
                task.add_done_callback(self._refines.discard)

    async def _refine(self, tr: Translator, utt: int, src: str, dst: str) -> None:
        """Runs beside the final queue so a slow Claude never delays the next local final."""
        self.metrics.refine_total += 1
        try:
            better = await self._translate_full(tr, self._req(utt, src, True), self.p.final_timeout_sec)
            self.health(tr.name, True, "ok")
            if better and norm_key(better) != norm_key(dst):
                self.metrics.refine_changed += 1
                self._remember(utt, src, better)
                self._emit(utt, src, better, final=True, translator=tr.name)
        except TimeoutError:
            self.metrics.refine_timeouts += 1
            self.health(tr.name, False, "timeout")
        except TranslatorError as e:
            self.metrics.errors += 1
            self.health(tr.name, False, str(e))
