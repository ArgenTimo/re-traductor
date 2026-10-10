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
from functools import lru_cache
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QEasingCurve,
    QObject,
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
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QApplication, QWidget

from callsubs.overlay.layout import MOVE_HINT, PAD_Y, LaneState, Layout, compose, free_pct, parse_rgba, place
from callsubs.overlay.protocol import Message, OverlayClient

LANES = ("incoming", "outgoing", "assist", "notice")
OUTLINE_PX = 2
ANIM_MS = 120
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
        self._drag: tuple[int, int] | None = None  # cursor offset inside the window while dragging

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
            ru, en = MOVE_HINT[self.lane]
            state = LaneState(text=ru if self.owner.ru else en)
        self.layout_ = compose(state, self.style_, g.width(), self.measure, time.monotonic())
        if self.layout_.empty or not self.lane_visible:
            if self.isVisible() and self._fade.state() != QPropertyAnimation.State.Running:
                self.hide()
            return
        o = self.outline()
        w = int(self.layout_.width) + 2 * o
        h = int(self.layout_.height) + 2 * o
        x, y = place(self.placement, (g.x(), g.y(), g.width(), g.height()), w, h)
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

    def fade_out(self) -> None:
        self.state = LaneState(label=self.state.label)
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
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        o = self.outline()
        radius = float(self.style_.get("corner_radius", 10))
        r, g, b, a = parse_rgba(str(self.style_.get("background", "rgba(0,0,0,0.55)")))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor.fromRgbF(r, g, b, max(a, 0.35) if self.movable else a))
        plate = QRectF(o, o, lay.width, lay.height)
        p.drawRoundedRect(plate, radius, radius)
        if self.movable:
            pen = QPen(QColor("#4FA3FF"), 2, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(plate.adjusted(1, 1, -1, -1), radius, radius)
        oc = parse_rgba(str(self.style_.get("outline_color") or "#000000"))
        y: float = o + PAD_Y
        for block in lay.blocks:
            line_h = block.px * 1.22
            for line in block.lines:
                x = o + (lay.width - line.width) / 2
                baseline = y + block.px * 0.95
                paths: list[tuple[QPainterPath, str]] = []
                cx = x
                for seg in line.segments:
                    f = self.lane_font(block.px, block.bold, seg.italic)
                    path = QPainterPath()
                    path.addText(cx, baseline, f, seg.text)
                    paths.append((path, seg.color or block.color))
                    cx += QFontMetricsF(f).horizontalAdvance(seg.text)
                p.setOpacity(block.opacity)
                if o > 0:
                    p.setPen(QPen(QColor.fromRgbF(oc[0], oc[1], oc[2], 0.9 * oc[3]), o * 2, Qt.PenStyle.SolidLine,
                                  Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    for path, _c in paths:
                        p.drawPath(path)
                p.setPen(Qt.PenStyle.NoPen)
                for path, c in paths:
                    cr, cg, cb, ca = parse_rgba(c)
                    p.setBrush(QColor.fromRgbF(cr, cg, cb, ca))
                    p.drawPath(path)
                y += line_h
        p.end()

    # -------------------------------------------------------------- move mode (DL-47)

    def set_movable(self, on: bool) -> None:
        if on == self.movable:
            return
        self.movable = on
        self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, not on)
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
        xp, yp = free_pct((g.x(), g.y(), g.width(), g.height()), self.x(), self.y(), self.width(), self.height())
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
            final_since=(time.monotonic() if final and not was_final else self.state.final_since if final else None),
        )
        if final and not was_final:
            self._unbold.start(420)
        self.relayout()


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
        if d.has_extension("SHAPE"):
            if clickable:
                w.shape_mask(shape.SO.Set, shape.SK.Input, 0, 0, X.NONE)
            else:
                w.shape_rectangles(shape.SO.Set, shape.SK.Input, X.Unsorted, 0, 0, [])
        d.flush()
        d.close()
    except Exception:
        pass


class QtOverlay(QObject):
    message = Signal(dict)

    def __init__(self, app: QApplication, socket_path: Path) -> None:
        super().__init__()
        self.app = app
        self.is_xcb = app.platformName() == "xcb"
        self.families: tuple[str, ...] = ("Inter", "Noto Sans", "sans-serif")
        self.bypass_wm = False
        self.ru = False
        self.move_mode = False
        self.windows: dict[str, LaneWindow] = {}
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
            for ln, st in (m.get("lanes") or {}).items():
                w = self.win(ln)
                w.style_ = dict(st)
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
            w.style_ = dict(m.get("style") or {})
            w.relayout()


def run(socket_path: Path) -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    app = QApplication.instance() or QApplication(sys.argv[:1])
    assert isinstance(app, QApplication)
    app.setQuitOnLastWindowClosed(False)
    ov = QtOverlay(app, socket_path)
    ov.client.start()
    code = app.exec()
    ov.client.stop()
    return int(code)

