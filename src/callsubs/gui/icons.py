"""Small icons drawn by the app (DL-88) instead of emoji / pictographic characters: those come from
whatever font has them, so they look different on every system (or as colour emoji). These are plain
vector shapes in the theme's colours, crisp on HiDPI."""

from __future__ import annotations

import math
from collections.abc import Callable

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

SCALE = 2  # drawn at 2× and marked so: sharp on HiDPI screens


def _canvas(size: int) -> tuple[QPixmap, QPainter]:
    pm = QPixmap(size * SCALE, size * SCALE)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(SCALE, SCALE)
    return pm, p


def _done(pm: QPixmap, p: QPainter) -> QPixmap:
    p.end()
    pm.setDevicePixelRatio(SCALE)
    return pm


def status(kind: str, color: str, size: int = 14) -> QPixmap:
    """done (check) | running (ring) | error (cross) | skipped (dash) | pending (hollow dot) | warning."""
    pm, p = _canvas(size)
    c = QColor(color)
    s = float(size)
    pen = QPen(c, max(1.6, s / 7), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    if kind == "done":
        path = QPainterPath(QPointF(s * 0.2, s * 0.53))
        path.lineTo(s * 0.42, s * 0.74)
        path.lineTo(s * 0.8, s * 0.28)
        p.drawPath(path)
    elif kind == "error":
        p.drawLine(QPointF(s * 0.25, s * 0.25), QPointF(s * 0.75, s * 0.75))
        p.drawLine(QPointF(s * 0.75, s * 0.25), QPointF(s * 0.25, s * 0.75))
    elif kind == "running":
        p.drawArc(QRectF(s * 0.18, s * 0.18, s * 0.64, s * 0.64), 90 * 16, -270 * 16)
    elif kind == "skipped":
        p.drawLine(QPointF(s * 0.28, s * 0.5), QPointF(s * 0.72, s * 0.5))
    elif kind == "warning":
        tri = QPolygonF([QPointF(s * 0.5, s * 0.12), QPointF(s * 0.92, s * 0.86), QPointF(s * 0.08, s * 0.86)])
        p.setPen(QPen(c, max(1.4, s / 9), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                      Qt.PenJoinStyle.RoundJoin))
        p.drawPolygon(tri)
        p.drawLine(QPointF(s * 0.5, s * 0.4), QPointF(s * 0.5, s * 0.6))
        p.drawPoint(QPointF(s * 0.5, s * 0.74))
    else:  # pending
        p.setPen(QPen(c, max(1.2, s / 10)))
        p.drawEllipse(QPointF(s / 2, s / 2), s * 0.22, s * 0.22)
    return _done(pm, p)


def theme_text() -> str:
    """The theme's button text colour: drawn icons stay visible on light and dark themes alike."""
    from PySide6.QtGui import QGuiApplication, QPalette

    return QGuiApplication.palette().color(QPalette.ColorRole.ButtonText).name()


def swap_icon(color: str = "", size: int = 18) -> QIcon:
    """Two opposite arrows: swap the two languages."""
    pm, p = _canvas(size)
    s = float(size)
    pen = QPen(QColor(color or theme_text()), max(1.6, s / 10), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
               Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    for y, sign in ((s * 0.36, 1), (s * 0.64, -1)):
        a, b = (s * 0.18, s * 0.82) if sign > 0 else (s * 0.82, s * 0.18)
        p.drawLine(QPointF(a, y), QPointF(b, y))
        p.drawLine(QPointF(b, y), QPointF(b - sign * s * 0.16, y - s * 0.12))
        p.drawLine(QPointF(b, y), QPointF(b - sign * s * 0.16, y + s * 0.12))
    return QIcon(_done(pm, p))


def refresh_icon(color: str = "", size: int = 18) -> QIcon:
    """An open circle with an arrowhead: reload."""
    pm, p = _canvas(size)
    s = float(size)
    pen = QPen(QColor(color or theme_text()), max(1.6, s / 10), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
               Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    r = QRectF(s * 0.2, s * 0.2, s * 0.6, s * 0.6)
    p.drawArc(r, 60 * 16, 290 * 16)
    a = math.radians(60)
    tip = QPointF(s / 2 + s * 0.3 * math.cos(a), s / 2 - s * 0.3 * math.sin(a))
    p.drawLine(tip, QPointF(tip.x() - s * 0.2, tip.y() - s * 0.02))
    p.drawLine(tip, QPointF(tip.x() + s * 0.02, tip.y() + s * 0.2))
    return QIcon(_done(pm, p))


def swatch_html(color: str, size: int = 10) -> str:
    """A colour sample for rich text (no glyph): a small block with that background."""
    return (f"<span style='background-color:{color}; font-size:{size}px'>"
            "&nbsp;&nbsp;&nbsp;</span>")


# ---------------------------------------------------------------- navigation icons (DL-91)
# One line style for the whole sidebar instead of the theme's colourful pictures (which look like emoji,
# differ between desktops and are missing in some themes). Each is drawn on a 24×24 grid.


def _line_icon(draw: Callable[[QPainter], None], color: str = "", size: int = 20) -> QIcon:
    pm, p = _canvas(size)
    p.scale(size / 24, size / 24)
    pen = QPen(QColor(color or theme_text()), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
               Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    draw(p)
    return QIcon(_done(pm, p))


def _poly(p: QPainter, *pts: tuple[float, float], closed: bool = False) -> None:
    path = QPainterPath(QPointF(*pts[0]))
    for x, y in pts[1:]:
        path.lineTo(x, y)
    if closed:
        path.closeSubpath()
    p.drawPath(path)


def _home(p: QPainter) -> None:
    _poly(p, (3, 11), (12, 3.5), (21, 11))
    _poly(p, (5.5, 9.5), (5.5, 20), (18.5, 20), (18.5, 9.5))
    _poly(p, (10, 20), (10, 14), (14, 14), (14, 20))


def _console(p: QPainter) -> None:
    p.drawRoundedRect(QRectF(3, 4.5, 18, 15), 2.5, 2.5)
    _poly(p, (7, 9.5), (10, 12), (7, 14.5))
    p.drawLine(QPointF(12, 15), QPointF(16.5, 15))


def _text(p: QPainter) -> None:
    for y, x2 in ((6, 20), (10, 20), (14, 20), (18, 14)):
        p.drawLine(QPointF(4, y), QPointF(x2, y))


def _look(p: QPainter) -> None:  # "Aa": the look of the text
    _poly(p, (3, 19), (8, 5), (13, 19))
    p.drawLine(QPointF(5, 14), QPointF(11, 14))
    p.drawEllipse(QPointF(17.5, 15.5), 3, 3.5)
    p.drawLine(QPointF(20.5, 12), QPointF(20.5, 19))


def _eye(p: QPainter) -> None:
    path = QPainterPath(QPointF(2.5, 12))
    path.quadTo(12, 3, 21.5, 12)
    path.quadTo(12, 21, 2.5, 12)
    p.drawPath(path)
    p.drawEllipse(QPointF(12, 12), 3, 3)


def _screen(p: QPainter) -> None:
    p.drawRoundedRect(QRectF(3, 4, 18, 12.5), 1.8, 1.8)
    p.drawLine(QPointF(12, 16.5), QPointF(12, 20))
    p.drawLine(QPointF(8, 20), QPointF(16, 20))
    p.drawLine(QPointF(7, 12.5), QPointF(17, 12.5))  # a subtitle line on it


def _route(p: QPainter) -> None:  # input → output
    p.drawLine(QPointF(3, 8), QPointF(19, 8))
    _poly(p, (16, 5), (19, 8), (16, 11))
    p.drawLine(QPointF(21, 16), QPointF(5, 16))
    _poly(p, (8, 13), (5, 16), (8, 19))


def _wave(p: QPainter) -> None:  # recognition: a sound wave
    for x, h in ((4, 3), (8, 8), (12, 14), (16, 8), (20, 3)):
        p.drawLine(QPointF(x, 12 - h / 2), QPointF(x, 12 + h / 2))


def _mic(p: QPainter) -> None:
    p.drawRoundedRect(QRectF(9, 3, 6, 11), 3, 3)
    path = QPainterPath(QPointF(5.5, 11))
    path.quadTo(5.5, 17.5, 12, 17.5)
    path.quadTo(18.5, 17.5, 18.5, 11)
    p.drawPath(path)
    p.drawLine(QPointF(12, 17.5), QPointF(12, 21))


def _translate(p: QPainter) -> None:  # two speech bubbles
    p.drawRoundedRect(QRectF(2.5, 3.5, 11, 8.5), 2, 2)
    p.drawRoundedRect(QRectF(10.5, 11, 11, 8.5), 2, 2)
    _poly(p, (5, 12), (5, 15), (8, 12))


def _bulb(p: QPainter) -> None:  # suggestions
    path = QPainterPath(QPointF(9, 16))
    path.cubicTo(5, 13, 5, 3.5, 12, 3.5)
    path.cubicTo(19, 3.5, 19, 13, 15, 16)
    path.lineTo(9, 16)
    p.drawPath(path)
    p.drawLine(QPointF(9.5, 19), QPointF(14.5, 19))
    p.drawLine(QPointF(10.5, 21.5), QPointF(13.5, 21.5))


def _speaker(p: QPainter) -> None:  # dubbing
    _poly(p, (3, 9.5), (7, 9.5), (12, 5), (12, 19), (7, 14.5), (3, 14.5), closed=True)
    p.drawArc(QRectF(11, 8, 6, 8), -60 * 16, 120 * 16)
    p.drawArc(QRectF(11, 4.5, 10, 15), -60 * 16, 120 * 16)


def _tune(p: QPainter) -> None:  # calibration: sliders
    for y, x in ((6, 15), (12, 8), (18, 13)):
        p.drawLine(QPointF(3, y), QPointF(21, y))
        p.setBrush(QColor(p.pen().color()))
        p.drawEllipse(QPointF(x, y), 2, 2)
        p.setBrush(Qt.BrushStyle.NoBrush)


def _cloud(p: QPainter) -> None:  # services
    path = QPainterPath(QPointF(7, 18))
    path.cubicTo(2.5, 18, 2.5, 11.5, 7, 11.5)
    path.cubicTo(7.5, 6.5, 15, 5.5, 16.5, 10)
    path.cubicTo(21.5, 9.5, 22.5, 18, 17, 18)
    path.lineTo(7, 18)
    p.drawPath(path)


def _keys(p: QPainter) -> None:  # sharing & keys: a keyboard
    p.drawRoundedRect(QRectF(2.5, 6, 19, 12), 2, 2)
    for x in (6, 9.5, 13, 16.5):
        p.drawPoint(QPointF(x, 10))
    p.drawLine(QPointF(7, 14), QPointF(17, 14))


def _log(p: QPainter) -> None:  # session log: a clock
    p.drawEllipse(QPointF(12, 12), 8.5, 8.5)
    _poly(p, (12, 7), (12, 12), (15.5, 14))


def _gear(p: QPainter) -> None:
    p.drawEllipse(QPointF(12, 12), 3, 3)
    for i in range(8):
        a = math.radians(i * 45)
        p.drawLine(QPointF(12 + 6 * math.cos(a), 12 + 6 * math.sin(a)),
                   QPointF(12 + 8.5 * math.cos(a), 12 + 8.5 * math.sin(a)))
    p.drawEllipse(QPointF(12, 12), 6, 6)


NAV_ICONS: dict[str, Callable[[QPainter], None]] = {
    "home": _home, "console": _console, "text": _text, "look": _look, "visibility": _eye, "broadcast": _screen,
    "lanes": _route, "asr": _wave, "mic": _mic, "translation": _translate, "assist": _bulb, "dub": _speaker,
    "calibration": _tune, "providers": _cloud, "share": _keys, "log": _log, "system": _gear,
}


def nav_icon(name: str, color: str = "") -> QIcon:
    """The sidebar icon: the theme's text colour, and the highlighted-text colour when selected."""
    from PySide6.QtGui import QGuiApplication, QPalette

    draw = NAV_ICONS.get(name)
    if draw is None:
        return QIcon()
    icon = _line_icon(draw, color)
    sel = QGuiApplication.palette().color(QPalette.ColorRole.HighlightedText).name()
    for mode in (QIcon.Mode.Selected, QIcon.Mode.Active):
        icon.addPixmap(_line_icon(draw, sel).pixmap(20, 20), mode)
    return icon
