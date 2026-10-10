"""``x11`` overlay backend: PySide6 on xcb (X11 or XWayland on GNOME) — OVERLAY §2.2.

One frameless, translucent, click-through, never-focused window per lane, sized to the plate.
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
from PySide6.QtGui import QColor, QCursor, QFont, QFontMetricsF, QGuiApplication, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QApplication, QWidget

from callsubs.overlay.layout import PAD_Y, LaneState, Layout, compose, parse_rgba
from callsubs.overlay.protocol import Message, OverlayClient

LANES = ("incoming", "outgoing", "assist", "notice")
OUTLINE_PX = 2
ANIM_MS = 120
FADE_MS = 400


@lru_cache(maxsize=64)
def qfont(families: tuple[str, ...], px: int, bold: bool, italic: bool) -> QFont:
    f = QFont()
    f.setFamilies(list(families))
    f.setPixelSize(px)
    f.setWeight(QFont.Weight.Bold if bold else QFont.Weight.DemiBold)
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

    # -------------------------------------------------------------- measuring / layout

    def measure(self, text: str, px: int, bold: bool, italic: bool) -> float:
        return float(QFontMetricsF(qfont(self.owner.families, px, bold, italic)).horizontalAdvance(text))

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
        scr = self.screen_for()
        g = scr.geometry()
        self.layout_ = compose(self.state, self.style_, g.width(), self.measure, time.monotonic())
        if self.layout_.empty or not self.lane_visible:
            if self.isVisible() and self._fade.state() != QPropertyAnimation.State.Running:
                self.hide()
            return
        w = int(self.layout_.width) + 2 * OUTLINE_PX
        h = int(self.layout_.height) + 2 * OUTLINE_PX
        margin = g.height() * float(self.placement.get("margin_pct", 8)) / 100
        x = g.x() + (g.width() - w) // 2
        y = int(g.y() + g.height() - margin - h) if self.placement.get("anchor", "bottom") == "bottom" \
            else int(g.y() + margin)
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
            QTimer.singleShot(50, lambda: x11_after_map(int(self.winId())))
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
        r, g, b, a = parse_rgba(str(self.style_.get("background", "rgba(0,0,0,0.55)")))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor.fromRgbF(r, g, b, a))
        p.drawRoundedRect(QRectF(OUTLINE_PX, OUTLINE_PX, lay.width, lay.height), 10, 10)
        y: float = OUTLINE_PX + PAD_Y
        for block in lay.blocks:
            line_h = block.px * 1.22
            for line in block.lines:
                x = OUTLINE_PX + (lay.width - line.width) / 2
                baseline = y + block.px * 0.95
                paths: list[tuple[QPainterPath, str]] = []
                cx = x
                for seg in line.segments:
                    f = qfont(self.owner.families, block.px, block.bold, seg.italic)
                    path = QPainterPath()
                    path.addText(cx, baseline, f, seg.text)
                    paths.append((path, seg.color or block.color))
                    cx += QFontMetricsF(f).horizontalAdvance(seg.text)
                p.setOpacity(block.opacity)
                p.setPen(QPen(QColor(0, 0, 0, 230), OUTLINE_PX * 2, Qt.PenStyle.SolidLine,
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


def x11_after_map(wid: int) -> None:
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
        return self.windows[lane]

    def handle(self, m: Message) -> None:
        t = m.get("t")
        lane = str(m.get("lane", ""))
        if t == "hello":
            fams = [f.strip() for f in str(m.get("font_family", "")).split(",") if f.strip()]
            if fams:
                self.families = tuple(fams)
            self.bypass_wm = bool(m.get("x11_bypass_wm"))
            for ln, st in (m.get("lanes") or {}).items():
                w = self.win(ln)
                w.style_ = dict(st)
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
            w.placement = {k: m.get(k) for k in ("monitor", "anchor", "margin_pct")}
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

