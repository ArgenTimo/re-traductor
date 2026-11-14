"""``x11`` overlay backend: PySide6 on xcb (X11 or XWayland on GNOME) — OVERLAY §2.2.

One frameless, translucent, click-through, never-focused window per lane, sized to the plate.
In move mode (``{"t":"move_mode","on":true}``, DL-47) the windows take the mouse, show a dashed
frame (and a hint when empty) and can be dragged; on release the overlay reports
``{"t":"moved","lane":…,"monitor":…,"x_pct":…,"y_pct":…}`` and core remembers the position.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QEasingCurve,
    QObject,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
)
from PySide6.QtWidgets import QApplication, QWidget

from callsubs.i18n import Tr
from callsubs.overlay import native
from callsubs.overlay.layout import (
    LINE_GAP,
    MOVE_HINT,
    PAD_X,
    PAD_Y,
    SOURCE_GAP,
    SPEAKER_MARK,
    LaneState,
    Layout,
    Stabilizer,
    compose,
    compose_source,
    free_pct,
    main_starts,
    parse_rgba,
    place,
    scrolled_lines,
)
from callsubs.overlay.protocol import Message, OverlayClient

LANES = ("incoming", "outgoing", "assist", "notice")
OUTLINE_PX = 2
SCROLL_MS = 220  # roll-up slide (DL-84)
ANIM_MS = 120
BOLD_MS = 400
FADE_MS = 400


@lru_cache(maxsize=128)
def qfont(families: tuple[str, ...], px: int, bold: bool, italic: bool, regular: bool = False) -> QFont:
    """``bold``: the 400 ms flash after a final; ``regular``: the lane style has ``bold = false``."""
    f = QFont()
    f.setFamilies(list(families))
    f.setPixelSize(px)
    f.setWeight(QFont.Weight.Bold if bold else QFont.Weight.Normal if regular else QFont.Weight.DemiBold)
    f.setItalic(italic)
    return f


def paint_layout(p: QPainter, lay: Layout, style: dict[str, Any], font: Callable[[int, bool, bool], QFont],
                 ox: float, oy: float, movable: bool = False) -> None:
    """Plate + text of one lane at (ox, oy): shared by the screen overlay and the broadcast window."""
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    o = int(style.get("outline_px", OUTLINE_PX))
    radius = float(style.get("corner_radius", 10))
    r, g, b, a = parse_rgba(str(style.get("background", "rgba(0,0,0,0.55)")))
    p.setOpacity(1.0)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor.fromRgbF(r, g, b, max(a, 0.35) if movable else a))
    plate = QRectF(ox + o, oy + o, lay.width, lay.height)
    p.drawRoundedRect(plate, radius, radius)
    if movable:
        p.setPen(QPen(QColor("#4FA3FF"), 2, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(plate.adjusted(1, 1, -1, -1), radius, radius)
    oc = parse_rgba(str(style.get("outline_color") or "#000000"))
    outline = QColor.fromRgbF(oc[0], oc[1], oc[2], 0.9 * oc[3])
    # outline = the text drawn in the outline colour around itself: glyph-cached drawText is ~50× cheaper
    # than stroking QPainterPaths with a wide pen (that took ~10 ms per line on a 2560-px screen)
    ring = _ring(o)
    y: float = oy + o + PAD_Y
    for block in lay.blocks:
        line_h = block.px * 1.22
        for line in block.lines:
            x = ox + o + (PAD_X if block.align == "left" else (lay.width - line.width) / 2)
            baseline = y + block.px * 0.95
            p.setOpacity(block.opacity)
            runs: list[tuple[QFont, float, str, str]] = []
            dots: list[tuple[float, float, str]] = []  # (centre x, radius, colour): speaker markers (DL-88)
            cx = x
            for seg in line.segments:
                f = font(block.px, block.bold, seg.italic)
                fm = QFontMetricsF(f)
                text = seg.text
                lead = text[:len(text) - len(text.lstrip())]
                if text.lstrip().startswith(SPEAKER_MARK):
                    # the speaker marker is drawn as a circle, not taken from a font (it would render
                    # differently everywhere, sometimes as a colour emoji)
                    cx += fm.horizontalAdvance(lead)
                    w = fm.horizontalAdvance(SPEAKER_MARK)
                    dots.append((cx + w / 2, block.px * 0.23, seg.color or block.color))
                    cx += w
                    text = text.lstrip()[len(SPEAKER_MARK):]
                runs.append((f, cx, text, seg.color or block.color))
                cx += fm.horizontalAdvance(text)
            mid = baseline - block.px * 0.33
            for dcx, r, c in dots:
                cr, cg, cb, ca = parse_rgba(c)
                p.setPen(QPen(outline, 2.0) if ring else Qt.PenStyle.NoPen)  # the same outline as the text
                p.setBrush(QColor.fromRgbF(cr, cg, cb, ca))
                p.drawEllipse(QPointF(dcx, mid), r, r)
            p.setBrush(Qt.BrushStyle.NoBrush)
            if ring:
                p.setPen(outline)
                for f, sx, text, _c in runs:
                    p.setFont(f)
                    for dx, dy in ring:
                        p.drawText(QPointF(sx + dx, baseline + dy), text)
            for f, sx, text, c in runs:
                cr, cg, cb, ca = parse_rgba(c)
                p.setPen(QColor.fromRgbF(cr, cg, cb, ca))
                p.setFont(f)
                p.drawText(QPointF(sx, baseline), text)
            y += line_h
    p.setOpacity(1.0)


@lru_cache(maxsize=16)
def _ring(o: int) -> tuple[tuple[float, float], ...]:
    """Offsets for an outline of ``o`` px: 8 directions per ring, rings 1..o px."""
    if o <= 0:
        return ()
    import math

    pts: list[tuple[float, float]] = []
    for r in range(1, o + 1):
        n = 8 if r <= 2 else 12
        pts += [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    return tuple(pts)


class SourceWindow(QWidget):
    """The original of a lane in its own fixed plate (DL-58): click-through, never focused."""

    def __init__(self, lane: str) -> None:
        flags = (Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool
                 | Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowDoesNotAcceptFocus)
        super().__init__(None, flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)  # macOS: stay when another app is active
        self.setWindowTitle(f"callsubs-{lane}-source")
        self._img: QImage | None = None
        self._ready = False
        self._key: Any = None

    def show_layout(self, lay: Layout, style: dict[str, Any], font: Callable[[int, bool, bool], QFont],
                    rect: QRect, is_xcb: bool) -> None:
        key = (tuple("".join(sg.text for sg in ln.segments) for b in lay.blocks for ln in b.lines),
               repr(sorted(style.items())), rect.width(), rect.height())
        if key != self._key:
            self._key = key
            img = QImage(rect.width(), rect.height(), QImage.Format.Format_ARGB32_Premultiplied)
            img.fill(Qt.GlobalColor.transparent)
            p = QPainter(img)
            paint_layout(p, lay, {**style, "background": style.get("source_background", "rgba(0,0,0,0.45)")},
                         font, 0, 0)
            p.end()
            self._img = img
            self.update()
        if self.geometry() != rect:
            self.setGeometry(rect)
        if not self.isVisible():
            if not self._ready and is_xcb:
                self.winId()
                x11_prepare(int(self.winId()))
            self.show()
            if not self._ready and is_xcb:
                QTimer.singleShot(50, lambda: x11_after_map(int(self.winId())))
                self._ready = True
            elif not self._ready and not sys.platform.startswith("linux"):
                native.prepare(int(self.winId()), not style.get("in_screen_share"))  # out of sharing (DL-95)
                self._ready = True

    def paintEvent(self, _e: object) -> None:
        if self._img is not None:
            p = QPainter(self)
            p.drawImage(0, 0, self._img)
            p.end()


class LaneWindow(QWidget):
    def __init__(self, lane: str, owner: QtOverlay) -> None:
        flags = (Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool
                 | Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowDoesNotAcceptFocus)
        if owner.bypass_wm:
            flags |= Qt.WindowType.X11BypassWindowManagerHint
        super().__init__(None, flags)
        self.lane = lane
        self.owner = owner
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)  # macOS: stay when another app is active
        self.setWindowTitle(f"callsubs-{lane}")
        self.state = LaneState()
        self.style_: dict[str, Any] = {}
        self.placement: dict[str, Any] = {"monitor": "focused", "anchor": "bottom", "margin_pct": 8}
        self.lane_visible = True
        self.layout_ = Layout()
        self._x11_ready = False
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(ANIM_MS)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(lambda r: self.setGeometry(r))
        self._fade = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade.setDuration(FADE_MS)
        self._fade.finished.connect(self._fade_done)
        self._unbold = QTimer(self)
        self._unbold.setSingleShot(True)
        self._unbold.timeout.connect(self.relayout)
        self._screen_name: str | None = None
        self.movable = False
        self._img: QImage | None = None  # the rendered plate + text of the current layout
        self.src_win: SourceWindow | None = None
        self._src_h = 0  # height of the separate original's plate below/above the translation
        self._drag: tuple[int, int] | None = None  # cursor offset inside the window while dragging
        self._stab = Stabilizer()  # steady box within a turn (DL-83)
        self._scroll_old: QImage | None = None  # the text before a roll-up, while it slides away (DL-84)
        self._scroll_px = 0.0
        self._scroll_p = 1.0
        self._scroll = QVariantAnimation(self)
        self._scroll.setDuration(SCROLL_MS)
        self._scroll.setStartValue(0.0)
        self._scroll.setEndValue(1.0)
        self._scroll.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._scroll.valueChanged.connect(self._scroll_step)

    def _scroll_step(self, v: Any) -> None:
        self._scroll_p = float(v)
        if self._scroll_p >= 1.0:
            self._scroll_old = None
        self.update()

    # -------------------------------------------------------------- measuring / layout

    def families(self) -> tuple[str, ...]:
        own = [f.strip() for f in str(self.style_.get("font_family") or "").split(",") if f.strip()]
        return tuple(own) + self.owner.families if own else self.owner.families

    def lane_font(self, px: int, bold: bool, italic: bool) -> QFont:
        return qfont(self.families(), px, bold, italic, not self.style_.get("bold", True))

    def measure(self, text: str, px: int, bold: bool, italic: bool) -> float:
        return float(QFontMetricsF(self.lane_font(px, bold, italic)).horizontalAdvance(text))

    def outline(self) -> int:
        return int(self.style_.get("outline_px", OUTLINE_PX))

    def screen_for(self) -> Any:
        mon = str(self.placement.get("monitor") or "focused")
        screens = QGuiApplication.screens()
        if mon == "primary":
            return QGuiApplication.primaryScreen()
        if mon == "focused":
            if self._screen_name is None:
                s = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
                self._screen_name = s.name()
            mon = self._screen_name
        for s in screens:
            if s.name() == mon:
                return s
        return QGuiApplication.primaryScreen()

    def relayout(self, animate: bool = True) -> None:
        if self._drag is not None:
            return  # the user is dragging this window
        scr = self.screen_for()
        g = scr.geometry()
        state = self.state
        if self.movable and self.lane_visible and not state.text and not state.src and self.lane in MOVE_HINT:
            state = LaneState(text=self.owner.tr_(MOVE_HINT[self.lane]))
        style = self.style_
        separate = bool(style.get("source_separate", True) and style.get("show_source") and state.src
                        and not state.untranslated)
        src_lay = compose_source(state.src, style, g.width(), self.measure) if separate else Layout()
        main_style = {**style, "show_source": False} if separate else style
        old_lay, old_img, old_key = self.layout_, self._img, self._stab.key
        self.layout_ = compose(state, main_style, g.width(), self.measure, time.monotonic(), self._stab)
        self._img = None
        rolled = scrolled_lines(main_starts(old_lay), main_starts(self.layout_)) \
            if old_key == self._stab.key and style.get("stable", True) else 0
        first = self.layout_.blocks[0] if self.layout_.blocks else None
        if rolled and old_img is not None and first is not None and first.kind == "main" \
                and abs(old_lay.height - self.layout_.height) < 1:
            # the text rolls up a line: slide it instead of jumping (DL-84)
            self._scroll.stop()
            self._scroll_old, self._scroll_px, self._scroll_p = old_img, rolled * first.px * LINE_GAP, 0.0
            self._scroll.start()
        if (self.layout_.empty and src_lay.empty) or not self.lane_visible:
            self._hide_source()
            if self.isVisible() and self._fade.state() != QPropertyAnimation.State.Running:
                self.hide()
            return
        o = self.outline()
        screen = (g.x(), g.y(), g.width(), g.height())
        if not src_lay.empty:
            sw, sh = int(src_lay.width) + 2 * o, int(src_lay.height) + 2 * o
            sx, sy = place(self.placement, screen, sw, sh)  # the original holds the lane's place
            if self.src_win is None:
                self.src_win = SourceWindow(self.lane)
            self.src_win.show_layout(src_lay, style, self.lane_font, QRect(sx, sy, sw, sh), self.owner.is_xcb)
            self._src_h = sh
        else:
            self._hide_source()
        if self.layout_.empty:
            if self.isVisible():
                self.hide()
            return
        w = int(self.layout_.width) + 2 * o
        h = int(self.layout_.height) + 2 * o
        if not src_lay.empty:
            # the translation rests on the original's plate and grows away from the screen edge
            x = sx + (sw - w) // 2
            top = self.placement.get("anchor", "bottom") == "top" and self.placement.get("position") != "free"
            y = sy + sh + SOURCE_GAP if top else sy - SOURCE_GAP - h
        else:
            x, y = place(self.placement, screen, w, h)
        target = QRect(x, y, w, h)
        if self._fade.state() == QPropertyAnimation.State.Running:
            self._fade.stop()
        self.setWindowOpacity(1.0)
        if not self.isVisible():
            self.setGeometry(target)
            self._show_native()
        elif animate and target != self.geometry():
            self._anim.stop()
            self._anim.setStartValue(self.geometry())
            self._anim.setEndValue(target)
            self._anim.start()
        self.update()

    def _show_native(self) -> None:
        if not self._x11_ready and self.owner.is_xcb:
            self.winId()  # create the native window before map
            x11_prepare(int(self.winId()))
        self.show()
        if not self._x11_ready and self.owner.is_xcb:
            QTimer.singleShot(50, lambda: x11_after_map(int(self.winId()), clickable=self.movable))
            self._x11_ready = True
        elif not self._x11_ready and not sys.platform.startswith("linux"):
            native.prepare(int(self.winId()), not self.style_.get("in_screen_share"))  # out of sharing (DL-95)
            self._x11_ready = True

    def _hide_source(self) -> None:
        self._src_h = 0
        if self.src_win is not None and self.src_win.isVisible():
            self.src_win.hide()

    def fade_out(self) -> None:
        self.state = LaneState(label=self.state.label)
        self._hide_source()
        if not self.isVisible():
            return
        self._anim.stop()
        self._fade.stop()
        self._fade.setStartValue(self.windowOpacity())
        self._fade.setEndValue(0.0)
        self._fade.start()

    def _fade_done(self) -> None:
        if self.windowOpacity() <= 0.01:
            self.hide()
            self.setWindowOpacity(1.0)

    # -------------------------------------------------------------- painting

    def paintEvent(self, _ev: object) -> None:
        lay = self.layout_
        if lay.empty:
            return
        if self._img is None:
            # rendered once per layout: geometry animation frames and expose events only blit it
            o = self.outline()
            img = QImage(int(lay.width) + 2 * o + 2, int(lay.height) + 2 * o + 2,
                         QImage.Format.Format_ARGB32_Premultiplied)
            img.fill(Qt.GlobalColor.transparent)
            ip = QPainter(img)
            paint_layout(ip, lay, self.style_, self.lane_font, 0, 0, self.movable)
            ip.end()
            self._img = img
        p = QPainter(self)
        if self._scroll_old is not None and self._scroll_p < 1.0:
            paint_roll(p, 0, 0, self._img, self._scroll_old, self._scroll_p, self._scroll_px)
        else:
            p.drawImage(0, 0, self._img)
        p.end()

    # -------------------------------------------------------------- move mode (DL-47)

    def set_movable(self, on: bool) -> None:
        if on == self.movable:
            return
        self.movable = on
        self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, not on)
        if not self.owner.is_xcb:
            self._x11_ready = False  # Qt made a new native window: its flags again on the next show
        self.setCursor(Qt.CursorShape.SizeAllCursor if on else Qt.CursorShape.ArrowCursor)
        if self.owner.is_xcb and self._x11_ready:
            x11_input(int(self.winId()), on)
        self.relayout(animate=False)
        if self.isVisible() and self.owner.is_xcb:
            QTimer.singleShot(50, lambda: x11_after_map(int(self.winId()), clickable=self.movable))

    def mousePressEvent(self, e: QMouseEvent) -> None:
        if self.movable and e.button() == Qt.MouseButton.LeftButton:
            pos = e.globalPosition().toPoint()
            self._drag = (pos.x() - self.x(), pos.y() - self.y())
            self._anim.stop()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if self._drag is not None:
            pos = e.globalPosition().toPoint()
            self.move(pos.x() - self._drag[0], pos.y() - self._drag[1])

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        if self._drag is None:
            return
        self._drag = None
        center = self.geometry().center()
        scr = QGuiApplication.screenAt(center) or self.screen_for()
        g = scr.geometry()
        box_y, box_h = self.y(), self.height()
        if self._src_h:  # the lane's place is the original's plate under the translation
            box_y, box_h = self.y() + self.height() + SOURCE_GAP, self._src_h
        xp, yp = free_pct((g.x(), g.y(), g.width(), g.height()), self.x(), box_y, self.width(), box_h)
        self.placement = {**self.placement, "position": "free", "x_pct": xp, "y_pct": yp, "monitor": scr.name()}
        self._screen_name = None
        self.owner.client.send({"t": "moved", "lane": self.lane, "monitor": scr.name(), "x_pct": xp, "y_pct": yp})
        self.relayout(animate=False)

    # -------------------------------------------------------------- state updates

    def apply_sub(self, m: Message) -> None:
        was_final = self.state.final
        final = bool(m.get("final"))
        self.state = LaneState(
            text=str(m.get("text") or ""), src=str(m.get("src") or ""), final=final,
            unstable_from=m.get("unstable_from"), prev=m.get("prev"), untranslated=bool(m.get("untranslated")),
            label=m.get("label"), max_lines=m.get("max_lines"),
            refined=[(int(r[0]), int(r[1])) for r in (m.get("refined") or [])],
            scope=str(m.get("scope") or ""),
            questions=[(int(r[0]), int(r[1])) for r in (m.get("questions") or [])],
            spans=[(int(r[0]), int(r[1]), str(r[2])) for r in (m.get("spans") or []) if len(r) >= 3],
            first=int(m["first"]) if isinstance(m.get("first"), int) else None,
            final_since=(time.monotonic() if final and not was_final else self.state.final_since if final else None),
        )
        if final and not was_final:
            self._unbold.start(420)
        self.relayout()


def paint_roll(p: QPainter, x: int, y: int, new: QImage, old: QImage, q: float, d: float) -> None:
    """A roll-up in progress (DL-84), ``q`` 0→1: the new text comes up from ``d`` px below, the old top
    line slides out above and fades."""
    top = int((1 - q) * d)
    p.save()
    p.setClipRect(x, y, new.width(), top + PAD_Y)
    p.setOpacity(1 - q)
    p.drawImage(x, y + int(-q * d), old)
    p.restore()
    p.save()
    p.setClipRect(x, y, new.width(), new.height())
    p.drawImage(x, y + top, new)
    p.restore()


def x11_prepare(wid: int) -> None:
    """Window type NOTIFICATION before map (Mutter otherwise sets DEMANDS_ATTENTION, DL-10)."""
    try:
        from Xlib import Xatom, display

        d = display.Display()
        w = d.create_resource_object("window", wid)
        w.change_property(d.intern_atom("_NET_WM_WINDOW_TYPE"), Xatom.ATOM, 32,
                          [d.intern_atom("_NET_WM_WINDOW_TYPE_NOTIFICATION")])
        d.flush()
        d.close()
    except Exception:
        pass


def x11_input(wid: int, clickable: bool) -> None:
    """Input shape: empty (click-through) or the whole window (move mode)."""
    try:
        from Xlib import X, display
        from Xlib.ext import shape

        d = display.Display()
        w = d.create_resource_object("window", wid)
        if d.has_extension("SHAPE"):
            if clickable:
                w.shape_mask(shape.SO.Set, shape.SK.Input, 0, 0, X.NONE)
            else:
                w.shape_rectangles(shape.SO.Set, shape.SK.Input, X.Unsorted, 0, 0, [])
        d.flush()
        d.close()
    except Exception:
        pass


def x11_after_map(wid: int, clickable: bool = False) -> None:
    """ABOVE / SKIP_TASKBAR / SKIP_PAGER and an empty input shape (click-through even on XWayland)."""
    try:
        from Xlib import X, display
        from Xlib.ext import shape
        from Xlib.protocol import event

        d = display.Display()
        root = d.screen().root
        w = d.create_resource_object("window", wid)
        state = d.intern_atom("_NET_WM_STATE")
        for name in ("_NET_WM_STATE_ABOVE", "_NET_WM_STATE_SKIP_TASKBAR", "_NET_WM_STATE_SKIP_PAGER"):
            ev = event.ClientMessage(window=w, client_type=state, data=(32, [1, d.intern_atom(name), 0, 1, 0]))
            root.send_event(ev, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
        # Qt sets its own type (UTILITY/NORMAL) on its connection while showing; under load that can land
        # after x11_prepare's NOTIFICATION — put it back (the WM re-reads the type on change)
        wtype = d.intern_atom("_NET_WM_WINDOW_TYPE")
        note = d.intern_atom("_NET_WM_WINDOW_TYPE_NOTIFICATION")
        cur = w.get_full_property(wtype, X.AnyPropertyType)
        if cur is None or list(cur.value) != [note]:
            from Xlib import Xatom

            w.change_property(wtype, Xatom.ATOM, 32, [note])
        if d.has_extension("SHAPE"):
            if clickable:
                w.shape_mask(shape.SO.Set, shape.SK.Input, 0, 0, X.NONE)
            else:
                w.shape_rectangles(shape.SO.Set, shape.SK.Input, X.Unsorted, 0, 0, [])
        d.flush()
        d.close()
    except Exception:
        pass


class BroadcastWindow(QWidget):
    """A live copy of one window with chosen subtitles burnt in (DL-51). Share THIS window in the call
    app: the viewers get their subtitles while the lanes drawn on my screen stay mine.

    Copies the source window's own content (X11 compositing keeps every window's picture apart), so
    the screen overlays lying above it are not in the copy."""

    def __init__(self, owner: QtOverlay) -> None:
        super().__init__(None, Qt.WindowType.Window)
        self.owner = owner
        self.cfg: dict[str, Any] = {}
        self.setWindowTitle(owner.tr_("CallSubs — broadcast"))
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.frame: Any = None  # QImage of the last grab (cropped, scaled)
        self._frame_size: Any = None
        self._layers: dict[str, tuple[Any, Any, int, int]] = {}  # lane → (cache key, QImage, x, y)
        self._stabs: dict[str, Stabilizer] = {}
        self._lays: dict[str, tuple[str, Layout]] = {}  # lane → (turn key, last layout)
        self._rolls: dict[str, tuple[QImage, float, float]] = {}  # lane → (old image, slide px, start)
        self.wid: int | None = None
        self.lost = False  # the source window disappeared: show nothing until the user chooses again
        self._layers_at = 0.0
        self._screen_layers: list[Any] = []  # screen mode: windows to paint, bottom → top
        self._resolve_at = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.tick)
        self.resize(1280, 720)

    def configure(self, cfg: dict[str, Any]) -> None:
        old = self.cfg
        self.cfg = dict(cfg)
        source = ("source", "monitor", "window_class", "window_title", "window_id")
        switched_on = bool(cfg.get("enabled")) and not old.get("enabled")
        if [old.get(k) for k in source] != [cfg.get(k) for k in source] or switched_on:
            # a new choice (or switched on again): look for the source once more
            self.wid, self._resolve_at, self.lost, self.frame = None, 0.0, False, None
        self.setWindowTitle(self.owner.tr_("CallSubs — broadcast"))
        below = bool(cfg.get("keep_below"))
        if bool(self.windowFlags() & Qt.WindowType.WindowStaysOnBottomHint) != below:
            self.setWindowFlag(Qt.WindowType.WindowStaysOnBottomHint, below)
        if cfg.get("enabled"):
            self._timer.start(max(16, int(1000 / max(1, int(cfg.get("fps", 24))))))
            if not self.isVisible():
                self.show()
        else:
            self._timer.stop()
            self.hide()

    def closeEvent(self, e: Any) -> None:
        e.accept()
        self._timer.stop()
        self.owner.client.send({"t": "broadcast_closed"})

    # -------------------------------------------------------------- source

    def _resolve(self) -> None:
        from callsubs.overlay.windows import list_windows, resolve_source

        w = resolve_source(list_windows(), int(self.cfg.get("window_id") or 0),
                           str(self.cfg.get("window_class") or ""), str(self.cfg.get("window_title") or ""))
        self.wid = w.wid if w is not None else None

    def _monitor(self) -> Any:
        want = str(self.cfg.get("monitor") or "primary")
        for scr in QGuiApplication.screens():
            if scr.name() == want:
                return scr
        return QGuiApplication.primaryScreen()

    def _grab_screen(self) -> QImage | None:
        """The monitor as a screen share would show it, minus CallSubs' own windows: the visible windows
        painted bottom → top (with compositing each window's own picture can be copied, DL-54).
        GNOME Shell's top bar and dock are drawn by the compositor itself and are not in the copy."""
        from callsubs.overlay.windows import stacked_windows, visible_layers

        now = time.monotonic()
        scr = self._monitor()
        g = scr.geometry()
        area = (g.x(), g.y(), g.width(), g.height())
        if now >= self._layers_at:
            self._layers_at = now + 0.5  # window positions are re-read twice a second, the pictures every frame
            try:
                # ours meant for the other side (their copy of the conversation panel, DL-99) on top, as
                # mine is on my screen; their copy lies under everything, so it is never seen here
                shared = stacked_windows(shared=True)
                self._screen_layers = visible_layers(stacked_windows() + shared, area)
            except Exception:
                self._screen_layers = []
        max_w = int(self.cfg.get("max_width", 1920))
        f = min(1.0, max_w / max(1, g.width()))
        canvas = QImage(max(1, round(g.width() * f)), max(1, round(g.height() * f)), QImage.Format.Format_RGB32)
        canvas.fill(QColor("#000000"))
        p = QPainter(canvas)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.scale(f, f)
        for w in self._screen_layers:
            pm = scr.grabWindow(w.wid)
            if not pm.isNull() and pm.width() > 1:
                p.drawPixmap(w.x - g.x(), w.y - g.y(), pm)
        p.end()
        return canvas

    def tick(self) -> None:
        now = time.monotonic()
        if self.cfg.get("source", "window") == "screen":  # an older core without the key meant one window
            self._show(self._grab_screen())
            return
        if self.wid is None and not self.lost and now >= self._resolve_at:
            self._resolve_at = now + 2.0
            self._resolve()
        img = None
        if self.wid is not None:
            pm = QGuiApplication.primaryScreen().grabWindow(self.wid)
            if pm.isNull() or pm.width() <= 1:
                # the window was closed: never switch to another one on our own (privacy) and do not keep
                # showing its last frame; the user picks the source again in the panel
                self.wid, self.lost, self.frame = None, True, None
                self.owner.client.send({"t": "broadcast_lost"})
            else:
                img = pm.toImage()
        self._show(img)

    def _show(self, img: QImage | None) -> None:
        if img is not None:
            w, h = img.width(), img.height()
            c = self.cfg
            x0 = int(w * float(c.get("crop_left_pct", 0)) / 100)
            y0 = int(h * float(c.get("crop_top_pct", 0)) / 100)
            x1 = w - int(w * float(c.get("crop_right_pct", 0)) / 100)
            y1 = h - int(h * float(c.get("crop_bottom_pct", 0)) / 100)
            if x1 - x0 > 16 and y1 - y0 > 16 and (x0, y0, x1, y1) != (0, 0, w, h):
                img = img.copy(x0, y0, x1 - x0, y1 - y0)
            max_w = int(c.get("max_width", 1920))
            if img.width() > max_w:
                img = img.scaledToWidth(max_w, Qt.TransformationMode.SmoothTransformation)
            self.frame = img
            if img.size() != self._frame_size:
                # only when the picture itself changes size: the window manager may keep its own size
                self._frame_size = img.size()
                if not self.isMaximized() and not self.isFullScreen():
                    self.resize(img.size())
        self.update()

    # -------------------------------------------------------------- painting

    def paintEvent(self, _e: object) -> None:
        p = QPainter(self)
        fw, fh = self.width(), self.height()
        if self.frame is not None:
            p.drawImage(QRectF(0, 0, fw, fh), self.frame)
        else:
            p.fillRect(0, 0, fw, fh, QColor("#101010"))
            p.setPen(QColor("#BBBBBB"))
            if self.lost:
                hint = self.owner.tr_("The source window was closed. Choose it again in the control panel (Broadcast)")
            else:
                hint = self.owner.tr_("Source window not found: choose it in the control panel (Broadcast)")
            p.drawText(QRect(0, 0, fw, fh), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, hint)
        for lane in ("incoming", "outgoing"):
            layer = self._layer(lane, fw, fh)
            if layer is not None:
                img, x, y = layer
                roll = self._rolls.get(lane)
                age = time.monotonic() - roll[2] if roll is not None else 1e9
                if roll is not None and age < SCROLL_MS / 1000:
                    q = 1 - (1 - age / (SCROLL_MS / 1000)) ** 3  # ease-out like the screen overlay
                    paint_roll(p, x, y, img, roll[0], q, roll[1])
                else:
                    self._rolls.pop(lane, None)
                    p.drawImage(x, y, img)
        p.end()

    def _layer(self, lane: str, fw: int, fh: int) -> tuple[Any, int, int] | None:
        """The lane's subtitles rendered once per change (text, style, size), not every frame."""
        base = dict((self.cfg.get("lanes") or {}).get(lane) or {})
        win = self.owner.windows.get(lane)
        if not base.get("visible") or win is None:
            return None
        state = win.state
        key = (id(state), state.text, state.src, state.unstable_from, state.prev, tuple(state.refined),
               tuple(state.questions), tuple(state.spans),
               repr(sorted(base.items())), fw, fh,
               state.final_since is not None and time.monotonic() - state.final_since < BOLD_MS / 1000)
        cached = self._layers.get(lane)
        if cached is not None and cached[0] == key:
            return None if cached[1] is None else (cached[1], cached[2], cached[3])
        style = dict(base)
        scale = fh / 1080.0
        for k in ("font_px", "source_font_px", "outline_px", "corner_radius"):
            if k in style:
                style[k] = max(1 if k.endswith("px") else 0, round(float(style[k]) * scale))
        fams = [f.strip() for f in str(style.get("font_family") or "").split(",") if f.strip()]
        families = tuple(fams) + self.owner.families if fams else self.owner.families
        regular = not style.get("bold", True)

        def font(px: int, bold: bool, italic: bool) -> QFont:
            return qfont(families, px, bold, italic, regular)

        def measure(text: str, px: int, bold: bool, italic: bool) -> float:
            return float(QFontMetricsF(font(px, bold, italic)).horizontalAdvance(text))

        lines = 1 if state.scope == "line" else int(style.get("turn_max_lines", 5)) \
            if state.scope in ("turn", "all") else int(style.get("max_lines", 2))
        fields = {f: getattr(state, f) for f in LaneState.__dataclass_fields__}
        state = LaneState(**{**fields, "max_lines": lines, "label": state.label if style.get("label") else None})
        stab = self._stabs.setdefault(lane, Stabilizer())
        prev_key, prev_lay = self._lays.get(lane, ("", Layout()))
        lay = compose(state, style, fw, measure, time.monotonic(), stab)
        self._lays[lane] = (stab.key, lay)
        rolled = scrolled_lines(main_starts(prev_lay), main_starts(lay)) \
            if prev_key == stab.key and style.get("stable", True) else 0
        if rolled and cached is not None and cached[1] is not None and lay.blocks \
                and lay.blocks[0].kind == "main" and abs(prev_lay.height - lay.height) < 1:
            self._rolls[lane] = (cached[1], rolled * lay.blocks[0].px * LINE_GAP, time.monotonic())
        if lay.empty:
            self._layers[lane] = (key, None, 0, 0)
            return None
        o = int(style.get("outline_px", OUTLINE_PX))
        w, h = int(lay.width) + 2 * o + 2, int(lay.height) + 2 * o + 2
        img = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        lp = QPainter(img)
        paint_layout(lp, lay, style, font, 0, 0)
        lp.end()
        x, y = place(style, (0, 0, fw, fh), w, h)
        self._layers[lane] = (key, img, x, y)
        return img, x, y


class QtOverlay(QObject):
    message = Signal(dict)

    def __init__(self, app: QApplication, socket_path: Path) -> None:
        super().__init__()
        self.app = app
        self.is_xcb = app.platformName() == "xcb"
        self.families: tuple[str, ...] = ("Inter", "Noto Sans", "sans-serif")
        self.bypass_wm = False
        self.ru = False
        self.tr_ = Tr("en")
        self.move_mode = False
        self.windows: dict[str, LaneWindow] = {}
        self.broadcast: BroadcastWindow | None = None
        self.message.connect(self.handle)
        self.client = OverlayClient(socket_path, self.message.emit, self.ready_msg)

    def ready_msg(self) -> Message:
        mons = []
        prim = QGuiApplication.primaryScreen()
        for s in QGuiApplication.screens():
            g = s.geometry()
            mons.append({"name": s.name(), "w": g.width(), "h": g.height(), "scale": s.devicePixelRatio(),
                         "primary": s is prim, "x": g.x(), "y": g.y()})
        return {"t": "ready", "backend": "x11", "monitors": mons, "pid": os.getpid()}

    def _broadcast(self, cfg: dict[str, Any]) -> None:
        if not cfg.get("enabled") and self.broadcast is None:
            return
        if not self.is_xcb:
            return  # Wayland: no access to other windows
        if self.broadcast is None:
            self.broadcast = BroadcastWindow(self)
        self.broadcast.configure(cfg)

    def _hotkeys(self, bindings: dict[str, str]) -> None:
        """macOS (DL-95): global hotkeys need an app event loop — this process has one, the core has not."""
        if sys.platform != "darwin" or not bindings or bindings == getattr(self, "_hk_bindings", None):
            return
        old = getattr(self, "_hk", None)
        if old is not None:
            old.close()
        from callsubs.hotkeys import MacHotkeys

        try:
            self._hk = MacHotkeys(bindings, lambda a: self.client.send({"t": "hotkey", "action": a}))
            self._hk_bindings = bindings
        except Exception as e:
            self.client.send({"t": "error", "msg": f"hotkeys: {e}"})

    def win(self, lane: str) -> LaneWindow:
        if lane not in self.windows:
            self.windows[lane] = LaneWindow(lane, self)
            if self.move_mode and lane != "notice":
                self.windows[lane].set_movable(True)
        return self.windows[lane]

    def handle(self, m: Message) -> None:
        t = m.get("t")
        lane = str(m.get("lane", ""))
        if t == "hello":
            fams = [f.strip() for f in str(m.get("font_family", "")).split(",") if f.strip()]
            if fams:
                self.families = tuple(fams)
            self.bypass_wm = bool(m.get("x11_bypass_wm"))
            self.ru = bool(m.get("ru"))
            self.tr_ = Tr(str(m.get("lang") or ("ru" if self.ru else "en")))
            for ln, st in (m.get("lanes") or {}).items():
                w = self.win(ln)
                w.style_ = dict(st)
            self._broadcast(m.get("broadcast") or {})
            self._hotkeys(dict(m.get("hotkeys") or {}))
            return
        if t == "broadcast":
            self._broadcast(m.get("config") or {})
            return
        if t == "move_mode":
            self.move_mode = bool(m.get("on"))
            for ln in ("incoming", "outgoing", "assist"):
                self.win(ln).set_movable(self.move_mode)
            return
        if t == "quit":
            self.app.quit()
            return
        if t == "disconnected":
            for w in self.windows.values():
                w.fade_out()
            return
        if lane not in LANES:
            return
        w = self.win(lane)
        if t == "sub":
            w.apply_sub(m)
        elif t == "clear":
            w.fade_out()
        elif t == "visibility":
            w.lane_visible = bool(m.get("visible"))
            w.relayout(animate=False)
        elif t == "placement":
            w.placement = {k: m.get(k) for k in ("monitor", "anchor", "margin_pct", "position", "x_pct", "y_pct")}
            w._screen_name = None
            w.relayout(animate=False)
        elif t == "style":
            shared = w.style_.get("in_screen_share")
            w.style_ = dict(m.get("style") or {})
            if w.style_.get("in_screen_share") != shared and not self.is_xcb:
                w._x11_ready = False  # the capture flag again (DL-95)
                if w.src_win is not None:
                    w.src_win._ready = False
                if w.isVisible():
                    w._show_native()
            w.relayout()


def run(socket_path: Path) -> int:
    if sys.platform.startswith("linux"):
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    app = QApplication.instance() or QApplication(sys.argv[:1])
    assert isinstance(app, QApplication)
    app.setQuitOnLastWindowClosed(False)
    native.hide_from_dock()
    ov = QtOverlay(app, socket_path)
    ov.client.start()
    code = app.exec()
    ov.client.stop()
    return int(code)

