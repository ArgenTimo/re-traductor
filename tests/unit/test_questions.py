"""Questions from the original: words, "?", intonation; the careful pass fixes the sign (DL-68)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from callsubs import questions as q
from callsubs.bus import AsrFinal, AsrPartial, MtResult
from callsubs.config import Config
from callsubs.subtitles import SubtitleStore


@pytest.mark.parametrize(("text", "lang", "ask"), [
    ("Почему озеро загрязняется.", "ru", True),
    ("Знаешь ли ты об этом.", "ru", True),
    ("Будет ли от этого толк.", "ru", True),
    ("Даже если решение примут, непонятно, будет ли у него реальный эффект.", "ru", False),  # live: indirect
    ("Это правда, да.", "ru", True),
    ("Сколько это стоит", "ru", True),
    ("Ты придёшь завтра.", "ru", False),  # yes/no without cues: only the voice can tell
    ("Когда я пришёл, все спали.", "ru", False),
    ("Как я уже говорил, всё хорошо.", "ru", False),
    ("Do you know him.", "en", True),
    ("Why is it so expensive", "en", True),
    ("It is fine, right.", "en", True),
    ("I think so.", "en", False),
    ("When I came home, it was late.", "en", False),
    ("¿Dónde está la estación.", "es", True),
    ("Ты где?", "auto", True),  # the recogniser's own "?"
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
    assert q.is_question("Ты придёшь завтра.", "ru", rise)
    assert not q.is_question("Ты придёшь завтра.", "ru", fall)
    long = "И там очень активно протестуют учёные, но у нас не очень принято сейчас слушать учёных."
    assert not q.is_question(long, "ru", 5.9)  # a long phrase rising at its end: unfinished thought
    assert not q.is_question("Ты придёшь завтра.", "ru", 18.4)  # an octave error of the pitch tracker
    # live: the recogniser's "?" on an indirect question, the voice falling → a statement
    assert not q.is_question("Генпрокуратура даже не скрывает, зачем всё это делается?", "ru", -2.9)
    assert q.final_rise(np.zeros(8000, np.float32)) is None  # silence: no opinion


def test_signs() -> None:
    assert q.as_question("Ты придёшь завтра.") == "Ты придёшь завтра?"
    assert q.as_question("«Ты придёшь»") == "«Ты придёшь?»"
    assert q.as_question("Уже?") == "Уже?"
    assert q.as_statement("Я дома?") == "Я дома."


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
    _final(st, 1, "Ты придёшь завтра.", "You will come tomorrow.", 1)
    st.set_rise("incoming", 1, 4.0)  # the voice went up at the end
    clock.t += 2
    _final(st, 2, "Я буду дома.", "I will be home.", 2)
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
    assert st.hist["incoming"][0].src == "Ты придёшь завтра?"  # the original line is fixed too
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
    _final(st, 1, "Почему он ушёл.", "Why did he leave.", 1)  # the words decide at once
    m = [x for x in out if x["t"] == "sub"][-1]
    assert m["text"] == "Why did he leave?" and m["questions"] == [[0, 17]]
    _final(st, 2, "Ты придёшь завтра.", "You will come tomorrow.", 2)
    assert [x for x in out if x["t"] == "sub"][-1]["questions"] == [[0, 17]]
    st.set_rise("incoming", 2, 4.5)  # the voice, measured a moment later
    m = [x for x in out if x["t"] == "sub"][-1]
    assert m["text"] == "Why did he leave? You will come tomorrow?"
    assert m["questions"] == [[0, 17], [18, 41]]
    assert st.hist["incoming"][1].src == "Ты придёшь завтра?"


def test_instant_questions_can_be_off() -> None:
    out: list[dict[str, Any]] = []
    st = SubtitleStore(Config(session={"their": "ru", "mine": "en"},  # type: ignore[arg-type]
                              mt={"refine": {"questions_fast": False}}), out.append, Clock())  # type: ignore[arg-type]
    _final(st, 1, "Почему он ушёл.", "Why did he leave.", 1)
    m = [x for x in out if x["t"] == "sub"][-1]
    assert m["text"].endswith("Why did he leave.") and m["questions"] == []
