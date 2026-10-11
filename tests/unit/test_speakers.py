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
    _final(st, 1, "Hello.", "Hi.", 1)
    st.set_speaker("incoming", 1, 1)
    _final(st, 2, "How is it going.", "How are you.", 2)
    st.set_speaker("incoming", 2, 1)
    _final(st, 3, "Fine.", "Fine.", 3)
    st.set_speaker("incoming", 3, 2)
    m = [x for x in out if x["t"] == "sub"][-1]
    assert m["text"] == "● Hi. How are you. ● Fine."
    pal = Config().speakers.palette
    assert m["spans"] == [[0, 1, pal[0]], [19, 20, pal[1]]]
    assert [i["speaker"] for i in st.history("incoming")["items"]] == [1, 1, 2]


def test_store_colours_text_and_can_be_off() -> None:
    st, out = _store("text")
    _final(st, 1, "Hello.", "Hi.", 1)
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


def test_speaker_of_falls_back_to_whoever_spoke_last() -> None:
    st, _ = _store("tag")
    _final(st, 1, "Hello.", "Hi.", 1)
    assert st.speaker_of("incoming", 1) is None
    st.set_speaker("incoming", 1, 2)
    assert st.speaker_of("incoming", 1) == 2
    assert st.speaker_of("incoming", 2) == 2  # still speaking, not measured yet


def test_gender_from_pitch() -> None:
    from callsubs.speakers import gender_of, median_pitch

    t = np.arange(int(16000 * 1.5)) / 16000

    def voice(f0: float) -> np.ndarray:
        return (0.3 * np.sin(2 * np.pi * f0 * t) + 0.1 * np.sin(4 * np.pi * f0 * t)).astype(np.float32)

    assert abs((median_pitch(voice(115)) or 0) - 115) < 3
    assert abs((median_pitch(voice(220)) or 0) - 220) < 5  # not 110: no octave error
    assert median_pitch(np.zeros(16000, np.float32)) is None
    assert gender_of([140, 175, 150]) == "male" and gender_of([200, 160, 190]) == "female"
    assert gender_of([165]) is None and gender_of([]) is None


class _Eng:
    name = "fake"

    def __init__(self, voice: str) -> None:
        self.voice, self.said = voice, []  # type: ignore[var-annotated]

    async def start(self) -> None: ...

    async def synthesize(self, text: str, speed: float = 1.0) -> Any:
        from callsubs.tts.base import Speech

        self.said.append(text)
        return Speech(np.full(2205, 0.5, np.float32), 22050)

    async def close(self) -> None: ...


async def test_each_speaker_gets_a_voice_of_their_sex() -> None:
    import asyncio

    from callsubs.tts.voiceset import SpeakerVoices

    made: dict[str, _Eng] = {}

    def make(v: str) -> _Eng:
        made[v] = _Eng(v)
        return made[v]

    main = _Eng("irina")
    vs = SpeakerVoices(main, "irina", [("irina", "female"), ("denis", "male"), ("dmitri", "male"),
                                       ("kseniya", "female")], make, max_voices=3)
    assert vs.get(1) is main and vs.get(None) is main
    vs.add_pitch(2, 210)
    assert vs.get(2) is main and "kseniya" not in made  # one phrase: too early to tell
    vs.add_pitch(2, 190)
    assert vs.get(2) is main  # loading in the background: the lane's voice meanwhile
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert vs.get(2) is made["kseniya"]
    vs.add_pitch(3, 120)
    vs.add_pitch(3, 140)
    assert vs.voice_for(3) == "denis"
    assert vs.voice_for(4) is None  # nothing measured: decided on the second request
    assert vs.voice_for(4) in {"irina", "kseniya", "denis"}  # max_voices reached: reuse
    await vs.close()


async def test_dubber_speaks_with_the_speakers_voice() -> None:
    import asyncio

    from callsubs.config import DubLane
    from callsubs.dub import Dubber
    from callsubs.tts.voiceset import SpeakerVoices

    main, other = _Eng("a"), _Eng("b")
    vs = SpeakerVoices(main, "a", [("b", None)], lambda v: other)
    who = {1: 1, 2: 2}

    class Player:
        async def write(self, pcm: Any) -> None: ...
        async def close(self) -> None: ...

    vs.get(2)
    vs.get(2)  # the second request decides and starts loading "b"
    await asyncio.sleep(0)
    d = Dubber("incoming", main, Player(), DubLane(enabled=True), 60.0, voices=vs, speaker_of=lambda u, pos: who.get(u))
    await d.start()
    task = asyncio.create_task(d.run())
    d.say(1, "First.")
    d.say(2, "Second.")
    for _ in range(50):
        await asyncio.sleep(0.01)
        if other.said:
            break
    task.cancel()
    assert main.said == ["First."] and other.said == ["Second."]


def test_a_named_speaker_is_shown_by_name() -> None:
    st, out = _store("tag")
    _final(st, 1, "Hello.", "Hi.", 1)
    st.set_speaker("incoming", 1, 2)
    v0 = st.ver
    assert st.name_speaker("incoming", 2, "  Anna\n") == "Anna"
    m = [x for x in out if x["t"] == "sub"][-1]
    assert m["text"] == "● Anna: Hi." and m["spans"][0][:2] == [0, 7]
    h = st.history("incoming", v0)
    assert h["names"] == {"2": "Anna"} and [i["id"] for i in h["items"]] == [1]  # re-read by the panel
    st.name_speaker("incoming", 2, "")
    assert [x for x in out if x["t"] == "sub"][-1]["text"] == "● Hi."


def test_change_point_inside_a_phrase() -> None:
    from callsubs.speakers import change_points

    a, b = _voice(1), _voice(2)
    one = [_near(a, i, 0.5) for i in range(8)]
    assert change_points(one) == [0]
    two = one[:5] + [_near(b, 10 + i, 0.5) for i in range(4)]
    assert change_points(two) == [0, 5]
    cough = [*one[:4], b, *one[4:]]  # one odd window does not split
    assert change_points(cough) == [0]


def test_text_is_cut_at_a_word_boundary() -> None:
    from callsubs.speakers import split_by_turns

    t = "I think so too. No, wait, that is wrong."
    assert split_by_turns(t, [(0.4, 2)], 1) == [(0, "I think so too.", 1), (16, "No, wait, that is wrong.", 2)]
    assert split_by_turns(t, [], 1) == [(0, t, 1)]
    assert split_by_turns(t, [(0.0, 2)], 1) == [(0, t, 2)]  # changed right at the start


def test_a_turn_inside_a_phrase_gets_its_own_tag_and_keeps_questions() -> None:
    st, out = _store("tag")
    _final(st, 1, "Yes. Will you come?", "Yes I agree. Will you come?", 1)
    st.hist["incoming"][0].questions = [(13, 27)]
    st.set_speaker("incoming", 1, 1, [(0.4, 2)])
    m = [x for x in out if x["t"] == "sub"][-1]
    pal = Config().speakers.palette
    assert m["text"] == "● Yes I agree. ● Will you come?"
    assert m["spans"] == [[0, 1, pal[0]], [15, 16, pal[1]]] and m["questions"] == [[17, 31]]
    assert st.history("incoming")["items"][0]["turns"] == [[0.4, 2]]
    assert st.speaker_of("incoming", 2) == 2  # the one who spoke last


def test_merged_careful_block_keeps_the_speaker_change() -> None:
    from callsubs.subtitles import Piece, _merged_turns

    p1, p2 = Piece(1, "aaaa", "x", False, speaker=1), Piece(2, "bbbb", "y", False, speaker=2)
    assert _merged_turns([p1, p2]) == [(0.5, 2)]
    p2.speaker = 1
    assert _merged_turns([p1, p2]) == []


def test_dub_voice_changes_where_the_other_person_takes_over() -> None:
    from callsubs.dub import Dubber

    st, _ = _store("tag")
    _final(st, 1, "Yes. Will you come?", "Yes I agree. Will you come?", 1)
    st.set_speaker("incoming", 1, 1, [(0.4, 2)])
    d = Dubber("incoming", _Eng("a"), None, Config().dub.incoming, 60.0)  # type: ignore[arg-type]
    d.say(1, "Yes I agree. Will you come?")
    assert [(p.text, st.speaker_of("incoming", 1, p.pos)) for p in d.queue] == [
        ("Yes I agree.", 1), ("Will you come?", 2)]
