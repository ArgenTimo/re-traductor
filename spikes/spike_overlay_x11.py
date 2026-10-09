"""Spike 5: transparent click-through always-on-top subtitle window, PySide6 (xcb).

Shows a subtitle at the bottom of the primary screen for --seconds, then checks:
- _NET_ACTIVE_WINDOW unchanged (focus not stolen),
- the overlay's input shape is empty (clicks pass through),
- the window under the overlay's centre is NOT the overlay (xdotool-free check via
  XQueryPointer is not possible without moving the mouse, so we query the input shape),
- _NET_WM_STATE contains ABOVE / SKIP_TASKBAR,
- devicePixelRatio of the screen (HiDPI),
and saves a screenshot to spikes/out/overlay.png.

Usage: uv run python spikes/spike_overlay_x11.py [--seconds 4]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

from PySide6.QtCore import QRectF, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402
from Xlib import X, display  # noqa: E402
from Xlib.ext import shape  # noqa: E402

TEXT = "Привет, как прошли выходные? Мы ходили в горы, было здорово."


class Overlay(QWidget):
    def __init__(self) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool | Qt.WindowType.WindowTransparentForInput
                         | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.font_ = QFont("Inter", 30, QFont.Weight.DemiBold)
        self.font_.setPixelSize(30)

    def paintEvent(self, _ev: object) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect())
        p.setBrush(QColor(0, 0, 0, 140))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(r, 10, 10)
        path = QPainterPath()
        fm = p.fontMetrics() if False else None  # noqa: F841
        p.setFont(self.font_)
        w = p.fontMetrics().horizontalAdvance(TEXT)
        path.addText((r.width() - w) / 2, r.height() / 2 + 10, self.font_, TEXT)
        p.setPen(QPen(QColor(0, 0, 0), 4))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#FFE45C"))
        p.drawPath(path)


def xprops(d: display.Display, wid: int) -> dict[str, object]:
    w = d.create_resource_object("window", wid)
    out: dict[str, object] = {}
    st = w.get_full_property(d.intern_atom("_NET_WM_STATE"), X.AnyPropertyType)
    out["_NET_WM_STATE"] = [d.get_atom_name(a) for a in st.value] if st else []
    wt = w.get_full_property(d.intern_atom("_NET_WM_WINDOW_TYPE"), X.AnyPropertyType)
    out["_NET_WM_WINDOW_TYPE"] = [d.get_atom_name(a) for a in wt.value] if wt else []
    rects = w.shape_get_rectangles(shape.SK.Input)
    out["input_shape_rects"] = len(rects.rectangles)
    return out


def active(d: display.Display) -> int:
    v = d.screen().root.get_full_property(d.intern_atom("_NET_ACTIVE_WINDOW"), X.AnyPropertyType)
    return int(v.value[0]) if v else 0


def set_state(d: display.Display, wid: int) -> None:
    """Add _NET_WM_STATE_ABOVE/SKIP_* via client message, window type NOTIFICATION, empty input shape."""
    from Xlib.protocol import event

    root = d.screen().root
    w = d.create_resource_object("window", wid)
    for atom in ("_NET_WM_STATE_ABOVE", "_NET_WM_STATE_SKIP_TASKBAR", "_NET_WM_STATE_SKIP_PAGER"):
        ev = event.ClientMessage(window=w, client_type=d.intern_atom("_NET_WM_STATE"),
                                 data=(32, [1, d.intern_atom(atom), 0, 1, 0]))
        root.send_event(ev, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
    w.shape_rectangles(shape.SO.Set, shape.SK.Input, X.Unsorted, 0, 0, [])
    d.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=4.0)
    args = ap.parse_args()
    app = QApplication(sys.argv)
    scr = app.primaryScreen()
    g = scr.geometry()
    print(f"screen {scr.name()} {g.width()}x{g.height()} dpr={scr.devicePixelRatio()} "
          f"logicalDpi={scr.logicalDotsPerInch():.0f} platform={app.platformName()}")
    d = display.Display()
    before = active(d)
    ov = Overlay()
    w, h = int(g.width() * 0.6), 70
    ov.setGeometry(g.x() + (g.width() - w) // 2, g.y() + int(g.height() * 0.92) - h, w, h)
    ov.show()
    wid = int(ov.winId())
    QTimer.singleShot(300, lambda: set_state(d, wid))

    def check() -> None:
        after = active(d)
        info = xprops(d, wid)
        out = Path(__file__).parent / "out"
        out.mkdir(exist_ok=True)
        scr.grabWindow(0).save(str(out / "overlay.png"))
        print(f"active window before=0x{before:x} after=0x{after:x} focus_kept={before == after}")
        print(f"props: {info}")
        print(f"click-through (empty input shape): {info['input_shape_rects'] == 0}")
        app.quit()

    QTimer.singleShot(int(args.seconds * 1000), check)
    app.exec()


if __name__ == "__main__":
    main()
