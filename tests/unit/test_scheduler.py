from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from callsubs.bus import AsrFinal, AsrPartial, MtResult, TranslatorTag
from callsubs.mt.base import MTRequest, TranslatorError
from callsubs.mt.glossary import Glossary
from callsubs.mt.scheduler import LaneTranslator, PriorityGate, SchedParams, TranslatorSet, common_word_prefix


class FakeTr:
    def __init__(self, name: TranslatorTag = "local", delay: float = 0.01, prefix: str = "T:",
                 fail: bool = False, hang: bool = False) -> None:
        self.name = name
        self.delay = delay
        self.prefix = prefix
        self.fail = fail
        self.hang = hang
        self.reqs: list[MTRequest] = []
        self.active = 0
        self.max_active = 0

    async def start(self) -> None: ...
    async def close(self) -> None: ...

    def supports(self, src: str, dst: str) -> bool:
        return True

    async def translate(self, req: MTRequest) -> AsyncIterator[str]:
        self.reqs.append(req)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.fail:
                raise TranslatorError("boom")
            if self.hang:
                await asyncio.sleep(100)
            out = ""
            for w in [self.prefix, *req.text.upper().split()]:
                await asyncio.sleep(self.delay)
                out = f"{out} {w}".strip()
                yield out
        finally:
            self.active -= 1


def make(tset: TranslatorSet, **kw: object) -> tuple[LaneTranslator, list[MtResult]]:
    out: list[MtResult] = []
    params = SchedParams(min_words=2, min_speech_sec=0.05, final_timeout_sec=0.5, stream_throttle_ms=0)
    lt = LaneTranslator("incoming", "en", "ru", tset, out.append, params, **kw)  # type: ignore[arg-type]
    return lt, out


async def settle(t: float = 0.3) -> None:
    await asyncio.sleep(t)


async def test_single_flight_latest_wins_and_streaming() -> None:
    tr = FakeTr(delay=0.03)
    lt, out = make(TranslatorSet(tr, tr, debounce_ms=0))
    task = asyncio.create_task(lt.run())
    lt.on_partial(AsrPartial("incoming", 1, "hello there", 6, 0.5))
    await asyncio.sleep(0.02)
    for txt in ("hello there my", "hello there my dear", "hello there my dear friend"):
        lt.on_partial(AsrPartial("incoming", 1, txt, 10, 0.6))
        await asyncio.sleep(0.01)
    await settle(0.6)
    assert tr.max_active == 1
    texts = [r.text for r in tr.reqs]
    assert texts[0] == "hello there" and texts[-1] == "hello there my dear friend"
    assert len(texts) <= 3  # intermediate sources were coalesced, not each translated
    assert any(r.streaming for r in out) and not out[-1].streaming
    assert out[-1].text == "T: HELLO THERE MY DEAR FRIEND"
    revs = [r.revision for r in out]
    assert revs == sorted(revs)
    task.cancel()


async def test_min_words_and_debounce() -> None:
    tr = FakeTr()
    lt, _out = make(TranslatorSet(tr, tr, debounce_ms=200))
    lt.p.min_speech_sec = 10
    task = asyncio.create_task(lt.run())
    lt.on_partial(AsrPartial("incoming", 1, "hi", 0, 0.1))
    await settle(0.1)
    assert tr.reqs == []  # one word, not enough speech
    lt.on_partial(AsrPartial("incoming", 1, "hi there", 3, 0.2))
    await settle(0.1)
    assert len(tr.reqs) == 1
    lt.on_partial(AsrPartial("incoming", 1, "hi there you", 9, 0.3))
    await asyncio.sleep(0.05)
    assert len(tr.reqs) == 1  # debounce 200 ms
    await settle(0.3)
    assert len(tr.reqs) == 2
    # same words again (punctuation only) and unchanged stable prefix → no new job
    lt.on_partial(AsrPartial("incoming", 1, "hi there you", 9, 0.4))
    await settle(0.3)
    assert len(tr.reqs) == 2
    task.cancel()


async def test_final_reuses_completed_partial() -> None:
    tr = FakeTr()
    lt, out = make(TranslatorSet(tr, tr, debounce_ms=0))
    task = asyncio.create_task(lt.run())
    lt.on_partial(AsrPartial("incoming", 1, "good morning all", 5, 0.5))
    await settle()
    n = len(tr.reqs)
    lt.on_final(AsrFinal("incoming", 1, "Good morning, all.", 1.0))
    await settle()
    assert len(tr.reqs) == n  # served from cache
    fin = [r for r in out if r.final]
    assert fin and fin[-1].text == "T: GOOD MORNING ALL" and lt.metrics.finals_from_cache == 1
    task.cancel()


async def test_final_waits_for_running_partial_with_same_text() -> None:
    tr = FakeTr(delay=0.05)
    lt, out = make(TranslatorSet(tr, tr, debounce_ms=0))
    task = asyncio.create_task(lt.run())
    lt.on_partial(AsrPartial("incoming", 1, "see you soon", 5, 0.5))
    await asyncio.sleep(0.03)
    lt.on_final(AsrFinal("incoming", 1, "see you soon", 1.0))
    await settle(0.5)
    assert len(tr.reqs) == 1
    assert [r.text for r in out if r.final] == ["T: SEE YOU SOON"]
    assert not any(not r.final and not r.streaming and r.revision > out[-1].revision for r in out)
    task.cancel()


async def test_final_with_new_text_translates_with_context() -> None:
    tr = FakeTr()
    lt, _out = make(TranslatorSet(tr, tr, debounce_ms=0))
    task = asyncio.create_task(lt.run())
    lt.on_final(AsrFinal("incoming", 1, "first one", 1.0))
    await settle()
    lt.on_final(AsrFinal("incoming", 2, "second one", 2.0))
    await settle()
    req = tr.reqs[-1]
    assert req.final and req.text == "second one"
    assert req.context == [("first one", "T: FIRST ONE")]
    task.cancel()


async def test_late_tail_revision_replaces_context_entry() -> None:
    tr = FakeTr()
    lt, _out = make(TranslatorSet(tr, tr, debounce_ms=0))
    task = asyncio.create_task(lt.run())
    lt.on_final(AsrFinal("incoming", 1, "we went", 1.0))
    lt.on_final(AsrFinal("incoming", 1, "we went home", 1.5, revision=1))
    await settle()
    assert list(lt.context) == [(1, "we went home", "T: WE WENT HOME")]
    task.cancel()


async def test_hybrid_refine_replaces_only_when_different() -> None:
    loc = FakeTr("local")
    claude = FakeTr("claude-cli", prefix="C:")
    lt, out = make(TranslatorSet(loc, loc, refine=claude, fallback=claude, debounce_ms=0))
    task = asyncio.create_task(lt.run())
    lt.on_final(AsrFinal("incoming", 1, "nice day", 1.0))
    await settle()
    fin = [r for r in out if r.final]
    assert [r.translator for r in fin] == ["local", "claude-cli"]
    assert fin[-1].text == "C: NICE DAY" and lt.context[-1][2] == "C: NICE DAY"
    same = FakeTr("claude-cli", prefix="T:")
    lt.t.refine = same
    lt.on_final(AsrFinal("incoming", 2, "nice day", 2.0))
    await settle()
    assert [r.translator for r in out if r.final and r.utt_id == 2] == ["local"]
    task.cancel()


async def test_refine_timeout_keeps_local_and_reports_health() -> None:
    loc = FakeTr("local")
    claude = FakeTr("claude-cli", hang=True)
    health: list[tuple[str, bool, str]] = []
    lt, out = make(TranslatorSet(loc, loc, refine=claude, debounce_ms=0),
                   health=lambda c, ok, m: health.append((c, ok, m)))
    task = asyncio.create_task(lt.run())
    lt.on_final(AsrFinal("incoming", 1, "ok then", 1.0))
    await settle(0.8)
    assert [r.translator for r in out if r.final] == ["local"]
    assert ("claude-cli", False, "timeout") in health and lt.metrics.refine_timeouts == 1
    task.cancel()


async def test_backend_failure_shows_source_then_fallback() -> None:
    bad = FakeTr("local", fail=True)
    good = FakeTr("claude-cli", prefix="C:")
    lt, out = make(TranslatorSet(bad, bad, fallback=good, debounce_ms=0))
    task = asyncio.create_task(lt.run())
    lt.on_partial(AsrPartial("incoming", 1, "where is it", 5, 0.5))
    await settle()
    assert out[0].untranslated and out[0].text == "where is it"
    lt.on_final(AsrFinal("incoming", 1, "where is it", 1.0))
    await settle()
    assert out[-1].final and out[-1].text == "C: WHERE IS IT" and not out[-1].untranslated
    # everything failing: final shows the source, marked
    lt.t.fallback = None
    lt.on_final(AsrFinal("incoming", 2, "nothing works", 2.0))
    await settle()
    assert out[-1].final and out[-1].untranslated and out[-1].text == "nothing works"
    task.cancel()


async def test_passthrough_and_empty_final() -> None:
    lt, out = make(TranslatorSet(None, None, passthrough=True))
    task = asyncio.create_task(lt.run())
    lt.on_partial(AsrPartial("incoming", 1, "same lang", 4, 0.5))
    lt.on_final(AsrFinal("incoming", 1, "same lang", 1.0))
    lt.on_final(AsrFinal("incoming", 2, "", 2.0))
    await settle(0.1)
    assert [(r.text, r.translator, r.final) for r in out] == [
        ("same lang", "none", False), ("same lang", "none", True), ("", "none", True)]
    task.cancel()


async def test_outgoing_partials_yield_to_incoming() -> None:
    gate = PriorityGate()
    slow = FakeTr(delay=0.1)
    fast = FakeTr(delay=0.001)
    inc, _ = make(TranslatorSet(slow, slow, debounce_ms=0), gate=gate)
    outg, _ = make(TranslatorSet(fast, fast, debounce_ms=0), gate=gate)
    outg.lane = "outgoing"
    t1, t2 = asyncio.create_task(inc.run()), asyncio.create_task(outg.run())
    inc.on_partial(AsrPartial("incoming", 1, "a b c d", 2, 0.1))
    await asyncio.sleep(0.05)
    outg.on_partial(AsrPartial("outgoing", 1, "x y", 2, 0.1))
    await asyncio.sleep(0.1)
    assert fast.reqs == []  # incoming job still running
    await settle(0.8)
    assert fast.reqs
    t1.cancel()
    t2.cancel()


async def test_glossary_terms_are_passed() -> None:
    tr = FakeTr()
    g = Glossary({"en-ru": {"Anna": "Anne", "Bob": "Rob"}})
    lt, _ = make(TranslatorSet(tr, tr, debounce_ms=0), glossary=g)
    task = asyncio.create_task(lt.run())
    lt.on_final(AsrFinal("incoming", 1, "ask anna please", 1.0))
    await settle()
    assert tr.reqs[-1].glossary == {"Anna": "Anne"}
    task.cancel()


def test_common_word_prefix() -> None:
    assert common_word_prefix("Hello, how are you", "Hello, how did it go") == len("Hello, how")
    assert common_word_prefix("", "abc") == 0


@pytest.mark.parametrize("bad", ["", "   "])
def test_norm_key_empty(bad: str) -> None:
    from callsubs.mt.scheduler import norm_key

    assert norm_key(bad) == ""


async def test_slow_refine_does_not_block_next_final() -> None:
    loc = FakeTr("local")
    claude = FakeTr("claude-cli", delay=0.2, prefix="C:")
    lt, out = make(TranslatorSet(loc, loc, refine=claude, debounce_ms=0))
    lt.p.final_timeout_sec = 5
    task = asyncio.create_task(lt.run())
    lt.on_final(AsrFinal("incoming", 1, "one two three", 1.0))
    lt.on_final(AsrFinal("incoming", 2, "four five", 1.1))
    lt.on_final(AsrFinal("incoming", 3, "six", 1.2))
    lt.on_final(AsrFinal("incoming", 4, "seven", 1.3))
    await asyncio.sleep(0.25)
    local_finals = [r.utt_id for r in out if r.final and r.translator == "local"]
    assert local_finals == [1, 2, 3, 4]  # all local finals shown while Claude is still busy
    assert lt.metrics.refine_skipped >= 1
    await settle(2.0)
    assert any(r.translator == "claude-cli" for r in out)
    task.cancel()


async def test_partials_wait_for_pending_finals_of_any_lane() -> None:
    gate = PriorityGate()
    slow = FakeTr(delay=0.08)
    fast = FakeTr(delay=0.001)
    inc, inc_out = make(TranslatorSet(slow, slow, debounce_ms=0), gate=gate)
    outg, _ = make(TranslatorSet(fast, fast, debounce_ms=0), gate=gate)
    outg.lane = "outgoing"
    t1, t2 = asyncio.create_task(inc.run()), asyncio.create_task(outg.run())
    inc.on_final(AsrFinal("incoming", 1, "one two three four", 1.0))  # ~0.4 s on the slow backend
    await asyncio.sleep(0.02)
    outg.on_partial(AsrPartial("outgoing", 1, "x y z", 2, 1.1))
    await asyncio.sleep(0.15)
    assert fast.reqs == []  # waits for the final
    await settle(0.8)
    assert any(r.final for r in inc_out) and fast.reqs
    assert gate.finals_idle.is_set()
    t1.cancel()
    t2.cancel()
