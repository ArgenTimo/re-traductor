"""Small icons drawn by the app (DL-88) instead of emoji / pictographic characters: those come from
whatever font has them, so they look different on every system (or as colour emoji). These are plain
vector shapes in the theme's colours, crisp on HiDPI."""

from __future__ import annotations

import math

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
