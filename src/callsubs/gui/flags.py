"""Small flags next to the interface languages (DL-79), drawn here rather than taken from emoji fonts:
emoji flags depend on the font, are missing on many Linux systems, and the user asked for specific ones —
Belarusian: the white-red-white flag; Russian: the white-blue-white flag. Arabic is spoken in many
countries: no flag. Indian languages share the Indian flag; pt = Brazil (Brazilian Portuguese is used).
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

W, H = 24, 16

# horizontal stripes top → bottom (weights optional) / vertical stripes left → right
H_STRIPES: dict[str, list[tuple[str, int]]] = {
    "ru": [("#FFFFFF", 1), ("#2B6CB8", 1), ("#FFFFFF", 1)],  # white-blue-white
    "be": [("#FFFFFF", 1), ("#C8313E", 1), ("#FFFFFF", 1)],  # white-red-white
    "uk": [("#0057B7", 1), ("#FFD700", 1)],
    "pl": [("#FFFFFF", 1), ("#DC143C", 1)],
    "de": [("#000000", 1), ("#DD0000", 1), ("#FFCE00", 1)],
    "es": [("#AA151B", 1), ("#F1BF00", 2), ("#AA151B", 1)],
    "id": [("#FF0000", 1), ("#FFFFFF", 1)],
    "fa": [("#239F40", 1), ("#FFFFFF", 1), ("#DA0000", 1)],
    "india": [("#FF9933", 1), ("#FFFFFF", 1), ("#138808", 1)],
}
V_STRIPES: dict[str, list[tuple[str, int]]] = {
    "fr": [("#0055A4", 1), ("#FFFFFF", 1), ("#EF4135", 1)],
    "it": [("#009246", 1), ("#FFFFFF", 1), ("#CE2B37", 1)],
}
INDIA = ("hi", "mr", "te", "ta")


def _stripes(p: QPainter, stripes: list[tuple[str, int]], vertical: bool) -> None:
    total = sum(w for _, w in stripes)
    pos = 0.0
    for color, w in stripes:
        size = (W if vertical else H) * w / total
        r = QRectF(pos, 0, size, H) if vertical else QRectF(0, pos, W, size)
        p.fillRect(r.adjusted(0, 0, 0.5, 0.5), QColor(color))
        pos += size


def _star(cx: float, cy: float, r: float, rot: float = -90.0) -> QPolygonF:
    pts = []
    for i in range(10):
        rad = r if i % 2 == 0 else r * 0.4
        a = math.radians(rot + i * 36)
        pts.append(QPointF(cx + rad * math.cos(a), cy + rad * math.sin(a)))
    return QPolygonF(pts)


def _crescent(p: QPainter, cx: float, cy: float, r: float, bg: str) -> None:
    p.setBrush(QColor("#FFFFFF"))
    p.drawEllipse(QPointF(cx, cy), r, r)
    p.setBrush(QColor(bg))
    p.drawEllipse(QPointF(cx + r * 0.3, cy), r * 0.8, r * 0.8)


def draw(p: QPainter, code: str) -> bool:
    """Paints the flag of ``code`` into a W×H area; False if the language has none."""
    p.setPen(Qt.PenStyle.NoPen)
    if code in INDIA:
        _stripes(p, H_STRIPES["india"], False)
        p.setPen(QPen(QColor("#000080"), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(W / 2, H / 2), 2.4, 2.4)
    elif code in H_STRIPES:
        _stripes(p, H_STRIPES[code], False)
    elif code in V_STRIPES:
        _stripes(p, V_STRIPES[code], True)
    elif code == "en":  # Union flag, simplified for 24×16
        p.fillRect(QRectF(0, 0, W, H), QColor("#012169"))
        for pen, width in ((QColor("#FFFFFF"), 3.2), (QColor("#C8102E"), 1.2)):
            p.setPen(QPen(pen, width))
            p.drawLine(QPointF(0, 0), QPointF(W, H))
            p.drawLine(QPointF(W, 0), QPointF(0, H))
        p.setPen(Qt.PenStyle.NoPen)
        p.fillRect(QRectF(W / 2 - 2.5, 0, 5, H), QColor("#FFFFFF"))
        p.fillRect(QRectF(0, H / 2 - 2.5, W, 5), QColor("#FFFFFF"))
        p.fillRect(QRectF(W / 2 - 1.5, 0, 3, H), QColor("#C8102E"))
        p.fillRect(QRectF(0, H / 2 - 1.5, W, 3), QColor("#C8102E"))
    elif code == "zh":
        p.fillRect(QRectF(0, 0, W, H), QColor("#EE1C25"))
        p.setBrush(QColor("#FFFF00"))
        p.drawPolygon(_star(4.5, 4.5, 3.0))
        for x, y in ((8.5, 1.8), (10, 3.6), (10, 6.0), (8.5, 7.8)):
            p.drawPolygon(_star(x, y, 0.9))
    elif code == "ja":
        p.fillRect(QRectF(0, 0, W, H), QColor("#FFFFFF"))
        p.setBrush(QColor("#BC002D"))
        p.drawEllipse(QPointF(W / 2, H / 2), 4.8, 4.8)
    elif code == "ko":
        p.fillRect(QRectF(0, 0, W, H), QColor("#FFFFFF"))
        c, r = QPointF(W / 2, H / 2), 4.0
        p.setBrush(QColor("#CD2E3A"))
        p.drawPie(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), 0, 180 * 16)
        p.setBrush(QColor("#0047A0"))
        p.drawPie(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), 180 * 16, 180 * 16)
        p.setPen(QPen(QColor("#000000"), 1.0))
        for x, y in ((3.5, 3.0), (20.5, 3.0), (3.5, 13.0), (20.5, 13.0)):  # the four trigrams, as marks
            p.drawLine(QPointF(x - 1.5, y), QPointF(x + 1.5, y))
    elif code == "vi":
        p.fillRect(QRectF(0, 0, W, H), QColor("#DA251D"))
        p.setBrush(QColor("#FFFF00"))
        p.drawPolygon(_star(W / 2, H / 2 + 0.4, 5.0))
    elif code == "tr":
        p.fillRect(QRectF(0, 0, W, H), QColor("#E30A17"))
        _crescent(p, 8.5, H / 2, 4.2, "#E30A17")
        p.setBrush(QColor("#FFFFFF"))
        p.drawPolygon(_star(14.0, H / 2, 2.0, rot=-162))
    elif code == "ur":  # Pakistan
        p.fillRect(QRectF(0, 0, W, H), QColor("#01411C"))
        p.fillRect(QRectF(0, 0, W / 4, H), QColor("#FFFFFF"))
        _crescent(p, 14.5, H / 2, 4.0, "#01411C")
        p.setBrush(QColor("#FFFFFF"))
        p.drawPolygon(_star(17.5, 5.5, 1.6, rot=-30))
    elif code == "bn":  # Bangladesh
        p.fillRect(QRectF(0, 0, W, H), QColor("#006A4E"))
        p.setBrush(QColor("#F42A41"))
        p.drawEllipse(QPointF(W * 0.45, H / 2), 4.8, 4.8)
    elif code == "pt":  # Brazil
        p.fillRect(QRectF(0, 0, W, H), QColor("#009C3B"))
        p.setBrush(QColor("#FFDF00"))
        p.drawPolygon(QPolygonF([QPointF(W / 2, 1.6), QPointF(W - 2, H / 2), QPointF(W / 2, H - 1.6),
                                 QPointF(2, H / 2)]))
        p.setBrush(QColor("#002776"))
        p.drawEllipse(QPointF(W / 2, H / 2), 3.6, 3.6)
    else:
        return False
    return True


def flag_icon(code: str) -> QIcon:
    """The flag as an icon (with a thin frame so white stripes show on a light theme); empty if none."""
    scale = 2  # sharp on HiDPI
    pm = QPixmap(W * scale, H * scale)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(scale, scale)
    clip = QPainterPath()
    clip.addRoundedRect(QRectF(0, 0, W, H), 1.5, 1.5)
    p.setClipPath(clip)
    ok = draw(p, code)
    p.setClipping(False)
    if ok:
        p.setPen(QPen(QColor(0, 0, 0, 90), 0.6))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(0.3, 0.3, W - 0.6, H - 0.6), 1.5, 1.5)
    p.end()
    pm.setDevicePixelRatio(scale)
    return QIcon(pm) if ok else QIcon()
