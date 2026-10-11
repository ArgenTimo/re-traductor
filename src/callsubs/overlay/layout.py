"""Toolkit-agnostic subtitle layout (OVERLAY §3). Backends only measure and paint.

Top → bottom: optional label ("EN ⟵ RU"), previous final (1 line, elided on the left, 70 %
opacity), current translation (word-wrapped, last ``max_lines`` lines, unstable tail in
italics, bold for 400 ms after the final; words inside ``refined`` ranges — re-translated by the
careful pass — in ``refined_color``), source line (1 line, elided on the left, grey).
When the translation failed (``untranslated``) the source text takes the main slot with a marker.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

Measure = Callable[[str, int, bool, bool], float]  # (text, px, bold, italic) -> width in logical px

PAD_X = 12
PAD_Y = 8
LINE_GAP = 1.22
BOLD_FINAL_SEC = 0.4
UNTRANSLATED_MARK = ""  # untranslated text is told apart by its muted colour, not by a symbol (DL-88)
SPEAKER_MARK = "●"  # where the speaker changes; painted as a circle by the overlay, never as a font glyph


@dataclass(slots=True)
class Segment:
    text: str
    italic: bool = False
    color: str | None = None  # None = the block colour


@dataclass(slots=True)
class Line:
    segments: list[Segment]
    width: float
    start: int = 0  # offset of its first word in the text


@dataclass(slots=True)
class Block:
    kind: str  # label | prev | main | src
    lines: list[Line]
    px: int
    bold: bool
    color: str
    opacity: float = 1.0
    align: str = "center"  # "left": the separate original plate

    @property
    def height(self) -> float:
        return len(self.lines) * self.px * LINE_GAP


@dataclass(slots=True)
class Layout:
    blocks: list[Block] = field(default_factory=list)
    width: float = 0.0
    height: float = 0.0

    @property
    def empty(self) -> bool:
        return not self.blocks


@dataclass(slots=True)
class LaneState:
    text: str = ""
    src: str = ""
    final: bool = False
    unstable_from: int | None = None
    prev: str | None = None
    untranslated: bool = False
    label: str | None = None
    final_since: float | None = None  # monotonic time the translation became final
    max_lines: int | None = None  # per-message override (scope "turn" shows more lines)
    refined: list[tuple[int, int]] = field(default_factory=list)  # char ranges of careful text
    questions: list[tuple[int, int]] = field(default_factory=list)  # char ranges of questions (DL-68)
    spans: list[tuple[int, int, str]] = field(default_factory=list)  # (start, end, colour): speakers (DL-69)
    first: int | None = None  # id of the first phrase shown: the turn the steady box belongs to (DL-83)
    scope: str = ""  # display mode of the lane (the broadcast picks its own number of lines by it)


def _words_with_offsets(text: str) -> list[tuple[str, int]]:
    return [(m.group(), m.start()) for m in re.finditer(r"\S+", text)]


def wrap(text: str, max_w: float, px: int, bold: bool, measure: Measure,
         unstable_from: int | None = None, refined: list[tuple[int, int]] | None = None,
         refined_color: str | None = None, questions: list[tuple[int, int]] | None = None,
         question_color: str | None = None, spans: list[tuple[int, int, str]] | None = None) -> list[Line]:
    """Greedy word wrap; words starting at/after ``unstable_from`` are italic, words inside a
    ``refined`` range get ``refined_color``."""
    lines: list[Line] = []
    cur: list[tuple[str, bool, str | None]] = []
    cur_start = 0
    cur_w = 0.0
    space = measure(" ", px, bold, False)
    ranges = refined or []
    for word, off in _words_with_offsets(text):
        italic = unstable_from is not None and off >= unstable_from
        color = refined_color if any(a <= off < b for a, b in ranges) else None
        if questions and any(a <= off < b for a, b in questions):
            color = question_color or color
        for a, b, c in spans or ():
            if a <= off < b:
                color = c
                break
        w = measure(word, px, bold, italic)
        add = w if not cur else space + w
        if cur and cur_w + add > max_w:
            lines.append(_mk_line(cur, cur_w, cur_start))
            cur, cur_w = [], 0.0
            add = w
        if not cur:
            cur_start = off
        cur.append((word, italic, color))
        cur_w += add
    if cur:
        lines.append(_mk_line(cur, cur_w, cur_start))
    return lines


def _mk_line(words: list[tuple[str, bool, str | None]], width: float, start: int = 0) -> Line:
    segs: list[Segment] = []
    for i, (w, it, color) in enumerate(words):
        piece = w if i == 0 else " " + w
        if segs and segs[-1].italic == it and segs[-1].color == color:
            segs[-1].text += piece
        else:
            segs.append(Segment(piece, it, color))
    return Line(segs, width, start)


def main_starts(lay: Layout) -> list[int]:
    """Where each visible line of the main text starts (padding lines excluded)."""
    main = next((b for b in lay.blocks if b.kind == "main"), None)
    return [ln.start for ln in main.lines if ln.start >= 0] if main is not None else []


def scrolled_lines(prev: list[int], cur: list[int]) -> int:
    """How many lines the text rolled up: the new first line was the k-th one before (0 = no roll)."""
    if not prev or not cur or len(cur) < len(prev):
        return 0
    try:
        k = prev.index(cur[0])
    except ValueError:
        return 0
    return k if prev[k:] == cur[:len(prev) - k] else 0


class Stabilizer:
    """Steady live subtitles (DL-83): within one turn the box only grows — wider in coarse steps while
    it is one line, the full width once it wraps — and never loses height, and wrapped text is
    left-aligned, so lines already read stay where they are and new words appear to the right. A new turn
    (the text no longer starts the same way) or an empty lane starts over."""

    STEPS = 4  # a single line widens in quarters of the maximum width, not word by word

    def __init__(self) -> None:
        self.key = ""
        self.width = 0.0
        self.lines = 0

    def reset(self) -> None:
        self.key, self.width, self.lines = "", 0.0, 0

    def apply(self, lay: Layout, key: str, max_w: float) -> Layout:
        """``key``: what the shown text starts with (the first phrase's id) — another key = another turn."""
        main = next((b for b in lay.blocks if b.kind == "main"), None)
        if main is None or not key:
            self.reset()
            return lay
        if key != self.key:
            self.width, self.lines = 0.0, 0
            self.key = key
        content = max((ln.width for ln in main.lines), default=0.0)
        if len(main.lines) > 1 or self.lines > 1:
            want = max_w
            main.align = "left"
        else:
            step = max_w / self.STEPS
            want = min(max_w, math.ceil(max(content, 1.0) / step) * step)
        self.width = max(self.width, want)
        if len(main.lines) < self.lines:  # keep the height: the empty room is below the text, nothing moves
            main.lines = main.lines + [Line([], 0.0, -1) for _ in range(self.lines - len(main.lines))]
        self.lines = max(self.lines, len(main.lines))
        width = max(lay.width, min(self.width, max_w) + 2 * PAD_X)
        height = sum(b.height for b in lay.blocks) + 2 * PAD_Y
        return Layout(lay.blocks, width, height)


def elide_left(text: str, max_w: float, px: int, measure: Measure) -> str:
    """Keep the END of the text (the freshest words): "…how was your weekend"."""
    if measure(text, px, False, False) <= max_w:
        return text
    words = text.split()
    for i in range(1, len(words)):
        cand = "…" + " ".join(words[i:])
        if measure(cand, px, False, False) <= max_w:
            return cand
    last = words[-1] if words else ""
    while last and measure("…" + last, px, False, False) > max_w:
        last = last[1:]
    return "…" + last


def compose(state: LaneState, style: dict[str, Any], screen_w: float, measure: Measure,
            now: float | None = None, stab: Stabilizer | None = None) -> Layout:
    max_text_w = max(50.0, screen_w * float(style.get("max_width_pct", 70)) / 100 - 2 * PAD_X)
    px = int(style.get("font_px", 30))
    src_px = int(style.get("source_font_px", 18))
    color = str(style.get("color", "#FFFFFF"))
    show_source = bool(style.get("show_source", False))
    show_prev = bool(style.get("show_previous", False))
    max_lines = state.max_lines or int(style.get("max_lines", 2))
    blocks: list[Block] = []

    main_text, main_unstable, main_color = state.text, state.unstable_from, color
    src_text = state.src if show_source else ""
    if state.untranslated and state.src:
        main_text, main_unstable, main_color = UNTRANSLATED_MARK + state.src, None, "#D0D0D0"
        src_text = ""
    if not main_text and not src_text:
        return Layout()

    if state.label:
        lpx = max(10, int(px * 0.45))
        blocks.append(Block("label", [Line([Segment(state.label)], measure(state.label, lpx, True, False))],
                            lpx, True, "#BBBBBB", 0.9))
    if show_prev and state.prev:
        ppx = max(10, int(px * 0.8))
        t = elide_left(state.prev, max_text_w, ppx, measure)
        blocks.append(Block("prev", [Line([Segment(t)], measure(t, ppx, False, False))], ppx, False, color,
                            float(style.get("previous_opacity", 0.7))))
    if main_text:
        bold = bool(state.final and state.final_since is not None and now is not None
                    and now - state.final_since < BOLD_FINAL_SEC)
        refined = state.refined if main_text is state.text else []
        asks = state.questions if main_text is state.text else []
        spans = state.spans if main_text is state.text else []
        lines = wrap(main_text, max_text_w, px, bold, measure, main_unstable, refined,
                     str(style.get("refined_color") or color), asks, str(style.get("question_color") or "#8FD3FF"),
                     spans)
        shown = lines[-max_lines:]
        if spans and len(lines) > len(shown) and shown and shown[0].segments:
            # the speaker's ● scrolled away: repeat it at the start of the visible text (DL-83)
            first = shown[0].start
            tag = [c for a, _b, c in spans if a < first and main_text[a:a + 1] == "●"]
            if tag and not shown[0].segments[0].text.lstrip().startswith("●"):
                seg = Segment("● ", False, tag[-1])
                shown[0] = Line([seg, *shown[0].segments], shown[0].width + measure("● ", px, bold, False),
                                shown[0].start)
        blocks.append(Block("main", shown, px, bold, main_color))
    if src_text:
        t = elide_left(src_text, max_text_w, src_px, measure)
        blocks.append(Block("src", [Line([Segment(t)], measure(t, src_px, False, False))], src_px, False,
                            str(style.get("source_color") or "#C8C8C8"), 0.85))
    width = max((ln.width for b in blocks for ln in b.lines), default=0.0) + 2 * PAD_X
    height = sum(b.height for b in blocks) + 2 * PAD_Y
    lay = Layout(blocks, min(width, max_text_w + 2 * PAD_X), height)
    if stab is not None and bool(style.get("stable", True)):
        key = str(state.first) if state.first is not None else main_text[:24]
        lay = stab.apply(lay, key if main_text else "", max_text_w)
    return lay


def parse_rgba(value: str) -> tuple[float, float, float, float]:
    """"#RRGGBB", "#RRGGBBAA" or "rgba(r,g,b,a)" → floats 0..1."""
    v = value.strip()
    m = re.fullmatch(r"rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*(?:,\s*([\d.]+)\s*)?\)", v)
    if m:
        r, g, b = (float(m.group(i)) / 255 for i in (1, 2, 3))
        a = float(m.group(4)) if m.group(4) is not None else 1.0
        return r, g, b, a
    if v.startswith("#") and len(v) in (7, 9):
        r, g, b = (int(v[i:i + 2], 16) / 255 for i in (1, 3, 5))
        a = int(v[7:9], 16) / 255 if len(v) == 9 else 1.0
        return r, g, b, a
    return 1.0, 1.0, 1.0, 1.0


# ---------------------------------------------------------------- placement (OVERLAY §4, DL-47)

Rect = tuple[float, float, float, float]  # x, y, w, h


def place(placement: dict[str, Any], screen: Rect, box_w: float, box_h: float) -> tuple[int, int]:
    """Top-left corner of a lane window. ``anchor``: centred at ``margin_pct`` from the top or bottom
    edge; ``free``: horizontal centre at ``x_pct``, bottom edge at ``y_pct`` (the plate grows upwards),
    kept on the screen."""
    sx, sy, sw, sh = screen
    if placement.get("position") == "free":
        x = sx + sw * float(placement.get("x_pct", 50)) / 100 - box_w / 2
        y = sy + sh * float(placement.get("y_pct", 90)) / 100 - box_h
    else:
        margin = sh * float(placement.get("margin_pct", 8)) / 100
        x = sx + (sw - box_w) / 2
        y = sy + sh - margin - box_h if placement.get("anchor", "bottom") == "bottom" else sy + margin
    x = min(max(x, sx), sx + sw - box_w) if box_w <= sw else sx
    y = min(max(y, sy), sy + sh - box_h) if box_h <= sh else sy
    return int(x), int(y)


def free_pct(screen: Rect, x: float, y: float, box_w: float, box_h: float) -> tuple[float, float]:
    """Inverse of ``place`` for a dragged window: (x_pct, y_pct) of its centre / bottom edge."""
    sx, sy, sw, sh = screen
    xp = (x + box_w / 2 - sx) / sw * 100
    yp = (y + box_h - sy) / sh * 100
    return round(min(max(xp, 0.0), 100.0), 2), round(min(max(yp, 0.0), 100.0), 2)


MOVE_HINT = {"incoming": "Their subtitles — drag me",  # English keys of callsubs/locales (DL-79)
             "outgoing": "My subtitles — drag me",
             "assist": "Suggestions — drag me"}


SOURCE_GAP = 6  # px between the original's plate and the translation above it


def compose_source(text: str, style: dict[str, Any], screen_w: float, measure: Measure) -> Layout:
    """The original in its own plate (DL-58): full lane width and a FIXED height of
    ``source_max_lines`` lines whatever the text, left-aligned, the newest lines kept — so neither it nor
    the translation resting on it jump while the text changes."""
    if not text.strip():
        return Layout()
    max_text_w = max(50.0, screen_w * float(style.get("max_width_pct", 70)) / 100 - 2 * PAD_X)
    px = int(style.get("source_font_px", 18))
    n = int(style.get("source_max_lines", 2))
    lines = wrap(text, max_text_w, px, False, measure)[-n:]
    block = Block("src", lines, px, False, str(style.get("source_color") or "#C8C8C8"), 0.9, align="left")
    return Layout([block], max_text_w + 2 * PAD_X, n * px * LINE_GAP + 2 * PAD_Y)
