"""Steady live subtitles (DL-83): the box does not jump while a turn is being written."""

from __future__ import annotations

from callsubs.overlay.layout import LaneState, Stabilizer, compose


def mono(text: str, px: int, bold: bool, italic: bool) -> float:
    return len(text) * px * 0.5


STYLE = {"max_width_pct": 50, "font_px": 20, "max_lines": 3, "turn_max_lines": 3}
SCREEN = 1000  # → 500 px max, 480 for text: 48 characters a line


def lay(text: str, stab: Stabilizer, first: int = 1) -> tuple[float, float, list[str], list[str]]:
    lt = compose(LaneState(text=text, first=first), STYLE, SCREEN, mono, stab=stab)
    main = next(b for b in lt.blocks if b.kind == "main")
    return lt.width, lt.height, ["".join(s.text for s in ln.segments) for ln in main.lines], [main.align]


def test_box_only_grows_within_a_turn_and_wrapped_text_is_left_aligned() -> None:
    st = Stabilizer()
    words = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
             "thirteen", "fourteen"]
    widths, heights = [], []
    for i in range(1, len(words) + 1):
        w, h, _, align = lay(" ".join(words[:i]), st)
        widths.append(w)
        heights.append(h)
    assert widths == sorted(widths) and heights == sorted(heights)  # never shrinks
    assert len(set(widths[:5])) <= 2  # a single line widens in steps, not with every word
    assert align == ["left"] and widths[-1] == 500  # wrapped: the full width, left-aligned
    # a revision that loses a line keeps the height (room below the text) …
    w, h, lines, _ = lay("one two three", st)
    assert h == heights[-1] and lines[0] == "one two three" and lines[-1] == ""
    # … and a new turn starts over
    w2, h2, _, align2 = lay("Hi.", st, first=2)
    assert w2 < w and h2 < h and align2 == ["center"]


def test_off_and_without_a_stabilizer_it_is_as_before() -> None:
    a = compose(LaneState(text="short"), STYLE, SCREEN, mono)
    b = compose(LaneState(text="short", first=1), {**STYLE, "stable": False}, SCREEN, mono, stab=Stabilizer())
    assert a.width == b.width < 200


def test_speaker_tag_is_repeated_when_it_scrolls_away() -> None:
    text = "● " + " ".join(f"w{i:02d}" for i in range(60))  # far more than 3 lines
    lt = compose(LaneState(text=text, spans=[(0, 1, "#F00")]), STYLE, SCREEN, mono)
    first = next(b for b in lt.blocks if b.kind == "main").lines[0].segments[0]
    assert first.text == "● " and first.color == "#F00"
    lt = compose(LaneState(text="● short text", spans=[(0, 1, "#F00")]), STYLE, SCREEN, mono)
    segs = next(b for b in lt.blocks if b.kind == "main").lines[0].segments
    assert segs[0].text == "●"  # not cut: no extra tag


def test_live_rewrites_wait_but_new_words_and_finals_do_not() -> None:
    from typing import Any

    from callsubs.bus import MtResult
    from callsubs.config import Config
    from callsubs.subtitles import SubtitleStore
    from tests.unit.test_questions import Clock

    out: list[dict[str, Any]] = []
    clock = Clock()
    st = SubtitleStore(Config(session={"their": "ru", "mine": "en"}), out.append, clock)  # type: ignore[arg-type]

    def mt(rev: int, text: str, final: bool = False) -> str:
        st.on_mt(MtResult("incoming", 1, rev, text, final, "local"))  # type: ignore[arg-type]
        return str([x for x in out if x["t"] == "sub"][-1]["text"])

    assert mt(1, "I was") == "I was"
    assert mt(2, "I was at home") == "I was at home"  # new words: at once
    assert mt(3, "I stayed at home") == "I stayed at home"  # the first rewrite: at once
    clock.t += 0.2
    assert mt(4, "I remained at home") == "I stayed at home"  # another one 0.2 s later waits
    clock.t += 0.5
    assert mt(5, "I remained home") == "I remained home"  # settled long enough
    clock.t += 0.1
    assert mt(6, "I was at home all day.", final=True) == "I was at home all day."  # finals always


def test_roll_up_is_detected_for_the_slide() -> None:
    from callsubs.overlay.layout import main_starts, scrolled_lines

    assert scrolled_lines([0, 40, 80], [40, 80, 120]) == 1  # one line rolled up
    assert scrolled_lines([0, 40, 80], [80, 120, 160]) == 2
    assert scrolled_lines([0, 40, 80], [0, 40, 80]) == 0  # words added to the last line
    assert scrolled_lines([0, 40, 80], [0, 42, 85]) == 0  # re-wrapped (a rewrite): no slide
    assert scrolled_lines([0, 40, 80], [41, 80, 120]) == 0
    assert scrolled_lines([], [0]) == 0
    st = Stabilizer()
    text = " ".join(f"w{i:02d}" for i in range(40))
    a = compose(LaneState(text=text, first=1), STYLE, SCREEN, mono, stab=st)
    b = compose(LaneState(text=text + " " + " ".join(f"x{i:02d}" for i in range(10)), first=1), STYLE, SCREEN,
                mono, stab=st)
    assert scrolled_lines(main_starts(a), main_starts(b)) == 1 and a.height == b.height
