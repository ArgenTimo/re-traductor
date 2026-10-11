"""Tray icon (FR-14): ``python -m callsubs.tray``, a separate small Qt process.

Uses the control socket for actions and polls ``status`` every 2 s; the icon colour shows the
state (green ok / yellow degraded / red error / grey paused). Separate from the overlay so it
works with either overlay backend. GNOME needs the AppIndicator extension (doctor warns).
"""

from __future__ import annotations

import contextlib
import sys
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from callsubs.ipc import ControlError, control_request

COLORS = {"ok": "#3CB371", "degraded": "#E0B000", "error": "#D03030", "paused": "#909090", "down": "#606060"}


def dot_icon(color: str) -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(color))
    p.setPen(QColor("#202020"))
    p.drawEllipse(6, 6, 52, 52)
    p.setPen(QColor("#FFFFFF"))
    f = p.font()
    f.setPixelSize(30)
    f.setBold(True)
    p.setFont(f)
    p.drawText(pm.rect(), Qt.AlignmentFlag.AlignCenter, "S")
    p.end()
    return QIcon(pm)


class Tray:
    def __init__(self, app: QApplication) -> None:
        self.app = app
        self.icon = QSystemTrayIcon(dot_icon(COLORS["down"]))
        self.menu = QMenu()
        self.a_in = self._action("Incoming subtitles", {"cmd": "toggle", "lane": "incoming"}, checkable=True)
        self.a_out = self._action("Outgoing subtitles", {"cmd": "toggle", "lane": "outgoing"}, checkable=True)
        self.a_share = self._action("Screen-sharing preset", {"cmd": "share_mode", "arg": "toggle"}, checkable=True)
        self.a_hide = self._action("Hide everything", {"cmd": "hide_all", "arg": "toggle"}, checkable=True)
        self.a_scope = self._action("Show: next scope (sentence / utterance / turn)", {"cmd": "scope", "arg": "next"})
        self.a_assist = self._action("Reply suggestions", {"cmd": "assist", "arg": "toggle"}, checkable=True)
        self.a_pause = self._action("Pause", {"cmd": "pause"}, checkable=True)
        self.menu.addSeparator()
        self._action("Quit CallSubs", {"cmd": "quit"})
        self.icon.setContextMenu(self.menu)
        self.icon.setToolTip("CallSubs")
        self.icon.show()
        self.timer = QTimer()
        self.timer.timeout.connect(self.poll)
        self.timer.start(2000)
        self.misses = 0
        self.poll()

    def _action(self, title: str, msg: dict[str, Any], checkable: bool = False) -> QAction:
        a = QAction(title, self.menu)
        a.setCheckable(checkable)
        a.triggered.connect(lambda _c=False, m=msg: self.send(m))
        self.menu.addAction(a)
        return a

    def send(self, msg: dict[str, Any]) -> None:
        if msg.get("cmd") == "pause" and self.a_pause.isChecked() is False:
            msg = {"cmd": "resume"}
        with contextlib.suppress(ControlError):
            control_request(msg, timeout=1.0)
        self.poll()

    def poll(self) -> None:
        try:
            st = control_request({"cmd": "status"}, timeout=1.0)
        except ControlError:
            self.misses += 1
            self.icon.setIcon(dot_icon(COLORS["down"]))
            if self.misses > 5:  # the core is gone
                self.app.quit()
            return
        self.misses = 0
        lanes = st.get("lanes", {})
        for a, ln in ((self.a_in, "incoming"), (self.a_out, "outgoing")):
            a.setChecked(bool(lanes.get(ln, {}).get("visible")))
            a.setEnabled(bool(lanes.get(ln, {}).get("enabled")))
        self.a_share.setChecked(bool(st.get("share_mode")))
        self.a_hide.setChecked(bool(st.get("hidden_all")))
        self.a_assist.setChecked(bool(st.get("assist")))
        scope = st.get("scope", {}).get("incoming", "?")
        self.a_scope.setText(f"Show: {scope} (click for next)")
        paused = bool(st.get("paused"))
        self.a_pause.setChecked(paused)
        state = "paused" if paused else str(st.get("status", {}).get("state", "ok"))
        self.icon.setIcon(dot_icon(COLORS.get(state, COLORS["ok"])))
        msg = st.get("status", {}).get("msg") or state
        self.icon.setToolTip(f"CallSubs — {msg}")


def main() -> int:
    from callsubs.proc import exit_with_parent

    exit_with_parent()
    app = QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(False)
    from callsubs.overlay.native import hide_from_dock

    hide_from_dock()
    if not QSystemTrayIcon.isSystemTrayAvailable():
        print("callsubs tray: no system tray available", file=sys.stderr)
        return 1
    _tray = Tray(app)
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
