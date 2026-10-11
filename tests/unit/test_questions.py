"""Questions from the original: words, "?", intonation; the careful pass fixes the sign (DL-68)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from callsubs import questions as q
from callsubs.bus import AsrFinal, AsrPartial, MtResult
from callsubs.config import Config
from callsubs.subtitles import SubtitleStore
from tests.textdata import texts

T = texts("test_questions")


@pytest.mark.parametrize(("text", "lang", "ask"), [
    (T["why_lake"], "ru", True),
    (T["do_you_know_li"], "ru", True),
    (T["will_it_help_li"], "ru", True),
    (T["indirect_li"], "ru", False),  # live: indirect
    (T["true_yes"], "ru", True),
    (T["how_much"], "ru", True),
    (T["come_tomorrow"], "ru", False),  # yes/no without cues: only the voice can tell
    (T["when_i_came"], "ru", False),
    (T["as_i_said"], "ru", False),
    ("Do you know him.", "en", True),
    ("Why is it so expensive", "en", True),
    ("It is fine, right.", "en", True),
    ("I think so.", "en", False),
    ("When I came home, it was late.", "en", False),
    (T["spanish_station"], "es", True),
    (T["where_are_you"], "auto", True),  # the recogniser's own "?"
])
def test_text_cues(text: str, lang: str, ask: bool) -> None:
    assert q.is_question(text, lang) is ask


def _tone(f_start: float, f_end: float, sec: float = 1.6) -> np.ndarray:
    sr = q.SR
    n_flat, n_end = int((sec - 0.4) * sr), int(0.4 * sr)
    f = np.concatenate([np.full(n_flat, f_start), np.linspace(f_start, f_end, n_end)])
    return (0.3 * np.sin(2 * np.pi * np.cumsum(f) / sr)).astype(np.float32)


def test_intonation_decides_a_yes_no_question() -> None:
    rise = q.final_rise(_tone(150, 230))
    fall = q.final_rise(_tone(200, 140))
    assert rise is not None and rise > 2.5 and fall is not None and fall < -2
    assert q.is_question(T["come_tomorrow"], "ru", rise)
    assert not q.is_question(T["come_tomorrow"], "ru", fall)
    long = T["long_phrase"]
    assert not q.is_question(long, "ru", 5.9)  # a long phrase rising at its end: unfinished thought
    assert not q.is_question(T["come_tomorrow"], "ru", 18.4)  # an octave error of the pitch tracker
    # live: the recogniser's "?" on an indirect question, the voice falling → a statement
    assert not q.is_question(T["indirect_with_mark"], "ru", -2.9)
    assert q.final_rise(np.zeros(8000, np.float32)) is None  # silence: no opinion


def test_signs() -> None:
    assert q.as_question(T["come_tomorrow"]) == T["come_tomorrow_q"]
    assert q.as_question(T["quoted_come"]) == T["quoted_come_q"]
    assert q.as_question(T["already_q"]) == T["already_q"]
    assert q.as_statement(T["home_q"]) == T["home_s"]


def test_phrase_audio_cuts_the_phrase() -> None:
    pa = q.PhraseAudio(keep_sec=5)
    pa.feed(np.zeros(16000, np.float32))
    pa.begin(1, lag_sec=0.0)
    pa.feed(np.ones(32000, np.float32))
    clip = pa.end(1, lag_sec=0.0)
    assert clip is not None and len(clip) == 32000 + int(0.3 * 16000)


class Clock:
    t = 100.0

    def __call__(self) -> float:
        return self.t


def _final(st: SubtitleStore, utt: int, src: str, dst: str, rev: int) -> None:
    st.on_asr(AsrPartial("incoming", utt, src, 0, 0.0))  # type: ignore[arg-type]
    st.on_asr(AsrFinal("incoming", utt, src, 1.0))  # type: ignore[arg-type]
    st.on_mt(MtResult("incoming", utt, rev, dst, True, "local"))  # type: ignore[arg-type]


def test_careful_pass_puts_the_right_sign_and_marks_questions() -> None:
    out: list[dict[str, Any]] = []
    clock = Clock()
    st = SubtitleStore(Config(session={"their": "ru", "mine": "en"},  # type: ignore[arg-type]
                              overlay={"incoming": {"scope": "all"}}), out.append, clock)  # type: ignore[arg-type]
    st.refine_enabled = True
    _final(st, 1, T["come_tomorrow"], "You will come tomorrow.", 1)
    st.set_rise("incoming", 1, 4.0)  # the voice went up at the end
    clock.t += 2
    _final(st, 2, T["i_will_be_home"], "I will be home.", 2)
    st.set_rise("incoming", 2, -3.0)
    clock.t += 2
    job = st.refine_job("incoming")
    assert job is not None and job.ids == [1]
    st.apply_refined("incoming", job.ids, "Will you come tomorrow.")
    job = st.refine_job("incoming")
    assert job is not None
    st.apply_refined("incoming", job.ids, "I will be at home?")  # the translator's wrong "?"
    m = [x for x in out if x["t"] == "sub"][-1]
    assert m["text"] == "Will you come tomorrow? I will be at home."
    assert m["questions"] == [[0, len("Will you come tomorrow?")]]
    assert st.hist["incoming"][0].src == T["come_tomorrow_q"]  # the original line is fixed too
    assert st.history("incoming")["items"][0]["questions"] == [(0, 23)]


def test_question_colour_in_the_layout() -> None:
    from callsubs.overlay.layout import LaneState, compose

    def mono(text: str, px: int, bold: bool, italic: bool) -> float:
        return len(text) * px * 0.5

    st = LaneState(text="Is it? Yes.", refined=[(0, 11)], questions=[(0, 6)])
    lay = compose(st, {"max_width_pct": 100, "font_px": 20, "question_color": "#00F", "refined_color": "#0F0"},
                  1000, mono)
    segs = [(s.text, s.color) for s in lay.blocks[0].lines[0].segments]
    assert segs == [("Is it?", "#00F"), (" Yes.", "#0F0")]


def test_instant_translation_gets_questions_before_the_careful_pass() -> None:
    out: list[dict[str, Any]] = []
    st = SubtitleStore(Config(session={"their": "ru", "mine": "en"},  # type: ignore[arg-type]
                              overlay={"incoming": {"scope": "all"}}), out.append, Clock())  # type: ignore[arg-type]
    st.refine_enabled = True
    _final(st, 1, T["why_left"], "Why did he leave.", 1)  # the words decide at once
    m = [x for x in out if x["t"] == "sub"][-1]
    assert m["text"] == "Why did he leave?" and m["questions"] == [[0, 17]]
    _final(st, 2, T["come_tomorrow"], "You will come tomorrow.", 2)
    assert [x for x in out if x["t"] == "sub"][-1]["questions"] == [[0, 17]]
    st.set_rise("incoming", 2, 4.5)  # the voice, measured a moment later
    m = [x for x in out if x["t"] == "sub"][-1]
    assert m["text"] == "Why did he leave? You will come tomorrow?"
    assert m["questions"] == [[0, 17], [18, 41]]
    assert st.hist["incoming"][1].src == T["come_tomorrow_q"]


def test_instant_questions_can_be_off() -> None:
    out: list[dict[str, Any]] = []
    st = SubtitleStore(Config(session={"their": "ru", "mine": "en"},  # type: ignore[arg-type]
                              mt={"refine": {"questions_fast": False}}), out.append, Clock())  # type: ignore[arg-type]
    _final(st, 1, T["why_left"], "Why did he leave.", 1)
    m = [x for x in out if x["t"] == "sub"][-1]
    assert m["text"].endswith("Why did he leave.") and m["questions"] == []


async def test_suggestions_answer_questions() -> None:
    import asyncio
    import json

    import httpx

    from callsubs.assist import Assistant

    shown: list[str] = []
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(200, text='data: {"choices": [{"delta": {"content": "• Yes"}}]}\n\ndata: [DONE]\n\n')

    cfg = Config(session={"their": "ru", "mine": "en"}, assist={"only_questions": True})  # type: ignore[arg-type]
    a = Assistant(cfg, shown.append, lambda c, ok, m: None)
    a._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    a.server.ready.set()
    a.heard(T["statement_dacha"])  # a statement: no suggestion with only_questions
    await asyncio.sleep(0.05)
    assert not calls
    a.heard(T["why_not_come"])  # a question by its words: suggested at once, and to be answered
    await asyncio.sleep(0.05)
    assert len(calls) == 1
    user = calls[0]["messages"][1]["content"]
    assert f"THEM (asks): {T['why_not_come']}" in user and "asked ME a question" in user
    a.asked(T["why_not_come_q"])  # the careful pass confirms it: no second suggestion
    await asyncio.sleep(0.05)
    assert len(calls) == 1
    a.heard(T["come_tomorrow_bare"])  # only the voice tells it is a question …
    await asyncio.sleep(0.05)
    assert len(calls) == 1
    a.asked(T["come_tomorrow_q"])  # … measured a moment later
    await asyncio.sleep(0.05)
    assert len(calls) == 2 and f"THEM (asks): {T['come_tomorrow_bare']}" in calls[1]["messages"][1]["content"]
    a.asked("Something else?")  # not the latest remark: ignored
    await asyncio.sleep(0.05)
    assert len(calls) == 2
    await a._client.aclose()


def test_store_announces_a_question_once() -> None:
    out: list[dict[str, Any]] = []
    st = SubtitleStore(Config(session={"their": "ru", "mine": "en"}), out.append, Clock())  # type: ignore[arg-type]
    heard: list[tuple[str, int, str]] = []
    st.on_question = lambda ln, utt, src: heard.append((ln, utt, src))
    _final(st, 1, T["come_tomorrow"], "You will come tomorrow.", 1)
    assert heard == []
    st.set_rise("incoming", 1, 4.5)
    st.set_rise("incoming", 1, 4.6)
    assert heard == [("incoming", 1, T["come_tomorrow_q"])]
