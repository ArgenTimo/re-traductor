"""Live preview of the subtitles' look (DL-90): every change on the Appearance page is visible at once,
without switching the subtitles on. Drawn by the overlay's own renderer (``compose`` + ``paint_layout``)
on a scaled 1920×1080 "screen", so size, position and colours are what the overlay will show."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QLinearGradient, QPainter, QPaintEvent
from PySide6.QtWidgets import QSizePolicy, QWidget

from callsubs.config import Config
from callsubs.overlay.layout import LaneState, compose, compose_source, place
from callsubs.overlay.x11_qt import paint_layout, qfont
from callsubs.subtitles import style_dict

SCREEN_W, SCREEN_H = 1920, 1080


def sample(tr: Callable[..., str], speaker_colour: str) -> LaneState:
    """Refined text, a question, the fast text still changing, a speaker marker, the original below."""
    done = tr("This is how refined text looks.")
    ask = tr("Is this a question?")
    fast = tr("And this is fast text, it may still change")
    text = f"● {done} {ask} {fast}"
    a = 2 + len(done) + 1
    return LaneState(text=text, src=tr("Original speech is shown here"), final=False,
                     unstable_from=text.rindex(" ") + 1, prev=tr("The previous sentence"),
                     refined=[(2, 2 + len(done))], questions=[(a, a + len(ask))], spans=[(0, 1, speaker_colour)],
                     scope="turn")


class SubtitlePreview(QWidget):
    def __init__(self, cfg: Config, tr: Callable[..., str], lane: str = "incoming",
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.tr_ = tr
        self.lane = lane
        self.setMinimumHeight(180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setToolTip(tr("This is how the subtitles look on a 1920×1080 screen"))

    def set_lane(self, lane: str) -> None:
        self.lane = lane
        self.update()

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, w: int) -> int:
        return max(170, min(270, int(w * SCREEN_H / SCREEN_W)))  # leaves the settings in view

    def sizeHint(self) -> QSize:
        return QSize(640, 360)

    def _style(self) -> dict[str, Any]:
        st = style_dict(self.cfg.overlay.lane(self.lane))  # type: ignore[arg-type]
        st.setdefault("max_lines", st.get("turn_max_lines", 3))
        return st

    def paintEvent(self, _e: QPaintEvent) -> None:
        w, h = self.width(), self.height()
        scale = min(w / SCREEN_W, h / SCREEN_H)
        vw, vh = SCREEN_W * scale, SCREEN_H * scale
        ox, oy = (w - vw) / 2, (h - vh) / 2
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        # a dim "film frame" behind, so plate, outline and colours are judged on a picture, not on white
        g = QLinearGradient(ox, oy, ox, oy + vh)
        g.setColorAt(0, QColor("#46607A"))
        g.setColorAt(0.6, QColor("#7A6A55"))
        g.setColorAt(1, QColor("#2E2A26"))
        p.fillRect(QRectF(ox, oy, vw, vh), g)
        p.translate(ox, oy)
        p.scale(scale, scale)
        style = self._style()
        families = tuple(f.strip() for f in self.cfg.overlay.font_family.split(",") if f.strip())
        own = tuple(f.strip() for f in str(style.get("font_family") or "").split(",") if f.strip())
        fams = own + families if own else families
        regular = not style.get("bold", True)

        def font(px: int, bold: bool, italic: bool) -> QFont:
            return qfont(fams, px, bold, italic, regular)

        def measure(text: str, px: int, bold: bool, italic: bool) -> float:
            return float(QFontMetricsF(font(px, bold, italic)).horizontalAdvance(text))

        pal = self.cfg.speakers.palette or ["#FFD166"]
        state = sample(self.tr_, pal[0])
        if not style.get("visible", True):
            p.setPen(QColor("#FFFFFF"))
            p.drawText(QRectF(0, 0, SCREEN_W, SCREEN_H), Qt.AlignmentFlag.AlignCenter, self.tr_("Hidden"))
            p.end()
            return
        separate = bool(style.get("source_separate", True) and style.get("show_source") and state.src)
        main_style = {**style, "show_source": False} if separate else style
        lay = compose(state, main_style, SCREEN_W, measure)
        src = compose_source(state.src, style, SCREEN_W, measure) if separate else None
        o = int(style.get("outline_px", 2))
        placement = {"anchor": style.get("anchor", "bottom"), "margin_pct": style.get("margin_pct", 8),
                     "position": style.get("position", "anchor"), "x_pct": style.get("x_pct", 50),
                     "y_pct": style.get("y_pct", 85)}
        screen = (0, 0, SCREEN_W, SCREEN_H)
        w_box, h_box = int(lay.width) + 2 * o, int(lay.height) + 2 * o
        if src is not None and not src.empty:
            sw, sh = int(src.width) + 2 * o, int(src.height) + 2 * o
            sx, sy = place(placement, screen, sw, sh)
            paint_layout(p, src, style, font, sx, sy)
            top = placement["anchor"] == "top" and placement["position"] != "free"
            x = sx + (sw - w_box) // 2
            y = sy + sh + 6 if top else sy - 6 - h_box
        else:
            x, y = place(placement, screen, w_box, h_box)
        paint_layout(p, lay, main_style, font, x, y)
        p.end()
