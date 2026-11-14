"""Turn → rich text for the conversation panel (no Qt, testable).

Colours follow the overlay's legend (docs/UI.md §5): fast text yellow, refined light green, questions
light blue — on a light theme the same hues darkened so they stay readable on white.
"""

from __future__ import annotations

import colorsys
import html
import time
from dataclasses import dataclass

from callsubs.chat.model import Segment, Turn


def _hex(c: str) -> tuple[float, float, float]:
    c = c.lstrip("#")
    if len(c) != 6:
        return (1.0, 1.0, 1.0)
    return int(c[0:2], 16) / 255, int(c[2:4], 16) / 255, int(c[4:6], 16) / 255


def readable(colour: str, dark: bool) -> str:
    """The colour as is on a dark background; darkened (lightness ≤ 0.32) on a light one."""
    if dark:
        return colour
    h, lum, s = colorsys.rgb_to_hls(*_hex(colour))
    r, g, b = colorsys.hls_to_rgb(h, min(lum, 0.32), max(s, 0.55))
    return f"#{round(r * 255):02X}{round(g * 255):02X}{round(b * 255):02X}"


@dataclass(frozen=True)
class Palette:
    dark: bool
    text: str
    muted: str
    fast: str
    refined: str
    question: str

    @classmethod
    def of(cls, dark: bool, fast: str = "#FFE45C", refined: str = "#B9F5B0", question: str = "#8FD3FF") -> Palette:
        return cls(dark, "#ECEFF4" if dark else "#1B1F24", "#9AA4AF" if dark else "#5F6B76",
                   readable(fast, dark), readable(refined, dark), readable(question, dark))


def state_colour(state: str, pal: Palette) -> str:
    return pal.refined if state == "refined" else pal.fast


def _segment(seg: Segment, pal: Palette) -> str:
    colour = state_colour(seg.state, pal)
    text = seg.text
    marks = sorted(seg.questions)
    out: list[str] = []
    pos = 0
    for a, b in marks:
        if a < pos or a >= b:
            continue
        out.append(html.escape(text[pos:a]))
        out.append(f"<span style='color:{pal.question}; font-weight:600'>{html.escape(text[a:b])}</span>")
        pos = b
    out.append(html.escape(text[pos:]))
    body = "".join(out)
    if seg.state == "typing":
        body = f"<i>{body}</i>"
    return f"<span style='color:{colour}'>{body}</span>"


def turn_html(turn: Turn, pal: Palette) -> str:
    return " ".join(_segment(s, pal) for s in turn.segments)


def clock(at: float) -> str:
    return time.strftime("%H:%M", time.localtime(at)) if at > 0 else ""
