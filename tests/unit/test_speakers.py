"""Who is speaking (DL-69): clustering, colours in the store, the layout and the history."""

from __future__ import annotations

from typing import Any

import numpy as np

from callsubs.config import Config
from callsubs.speakers import SpeakerTracker
from callsubs.subtitles import SubtitleStore
from tests.unit.test_questions import Clock, _final


def _voice(seed: int, dim: int = 256) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim)
    return v / np.linalg.norm(v)


def _near(v: np.ndarray, seed: int, noise: float = 0.35) -> np.ndarray:
    e = v + noise * np.random.default_rng(seed).normal(size=v.size) / np.sqrt(v.size)
    return e / np.linalg.norm(e)


def test_tracker_tells_two_voices_apart() -> None:
    a, b = _voice(1), _voice(2)
    tr = SpeakerTracker()
    seq = [tr.assign(_near(a, i), 3.0) for i in range(5)] + [tr.assign(_near(b, 10 + i), 3.0) for i in range(5)]
    seq += [tr.assign(_near(a, 20), 2.0), tr.assign(_near(b, 21), 2.0)]
    assert seq == [1] * 5 + [2] * 5 + [1, 2]


def test_short_phrases_never_start_a_voice() -> None:
    tr = SpeakerTracker()
    assert tr.assign(_voice(1), 0.8) is None  # too short to trust
    assert tr.assign(_voice(1), 2.0) == 1
    assert tr.assign(_voice(2), 0.8) is None  # unlike anyone, and too short to be someone new
    assert len(tr.voices) == 1


def test_max_speakers_caps_new_voices() -> None:
    tr = SpeakerTracker(max_speakers=2)
    assert [tr.assign(_voice(i), 3.0) for i in range(4)][:2] == [1, 2]
    assert len(tr.voices) == 2


def _store(style: str) -> tuple[SubtitleStore, list[dict[str, Any]]]:
    out: list[dict[str, Any]] = []
    st = SubtitleStore(Config(session={"their": "ru", "mine": "en"},  # type: ignore[arg-type]
                              overlay={"incoming": {"scope": "all"}},  # type: ignore[arg-type]
                              speakers={"style": style}), out.append, Clock())  # type: ignore[arg-type]
    return st, out


def test_store_tags_speaker_changes() -> None:
    st, out = _store("tag")
    _final(st, 1, "Привет.", "Hi.", 1)
    st.set_speaker("incoming", 1, 1)
    _final(st, 2, "Как дела.", "How are you.", 2)
    st.set_speaker("incoming", 2, 1)
    _final(st, 3, "Хорошо.", "Fine.", 3)
    st.set_speaker("incoming", 3, 2)
    m = [x for x in out if x["t"] == "sub"][-1]
    assert m["text"] == "● Hi. How are you. ● Fine."
    pal = Config().speakers.palette
    assert m["spans"] == [[0, 1, pal[0]], [19, 20, pal[1]]]
    assert [i["speaker"] for i in st.history("incoming")["items"]] == [1, 1, 2]


def test_store_colours_text_and_can_be_off() -> None:
    st, out = _store("text")
    _final(st, 1, "Привет.", "Hi.", 1)
    st.set_speaker("incoming", 1, 3)
    m = [x for x in out if x["t"] == "sub"][-1]
    assert m["text"] == "Hi." and m["spans"] == [[0, 3, Config().speakers.palette[2]]]
    st.cfg.speakers.enabled = False
    st.set_speaker("incoming", 1, 4)
    m = [x for x in out if x["t"] == "sub"][-1]
    assert m["text"] == "Hi." and m["spans"] == []


def test_speaker_colour_in_the_layout() -> None:
    from callsubs.overlay.layout import LaneState, compose

    def mono(text: str, px: int, bold: bool, italic: bool) -> float:
        return len(text) * px * 0.5

    st = LaneState(text="● Hi. ● Yes?", questions=[(8, 12)], spans=[(0, 1, "#F00"), (6, 7, "#0F0")])
    lay = compose(st, {"max_width_pct": 100, "font_px": 20, "question_color": "#00F"}, 1000, mono)
    segs = [(s.text, s.color) for s in lay.blocks[0].lines[0].segments]
    assert segs == [("●", "#F00"), (" Hi.", None), (" ●", "#0F0"), (" Yes?", "#00F")]
