"""Claude bar at the bottom of the panel (DL-89, DL-92): a chat where Claude changes the settings, switches
things on and opens the right section — on every page.

The request goes to ``callsubs.agent`` in a background thread; the answer (a validated plan) is applied by
the panel itself: sensitive changes (sound interception, saving speech, cloud services, big downloads) are
confirmed first, every applied plan can be undone, and actions run through the panel's own controls.
"""

from __future__ import annotations

import asyncio
import html
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from callsubs.config import Config
from callsubs.gui.widgets import BAD, MUTED, OK

if TYPE_CHECKING:
    from callsubs.agent import Result


class _Bridge(QObject):
    done = Signal(object)  # agent.Result
    failed = Signal(str)


class ConsolePage(QWidget):
    def __init__(self, panel: Any, tr: Callable[..., str]) -> None:
        super().__init__()
        self.panel = panel
        self.t = tr
        self.history: list[tuple[str, str]] = []
        self.undo_cfg: Config | None = None
        self.busy = False
        self.b = _Bridge()
        self.b.done.connect(self._done)
        self.b.failed.connect(self._failed)
        # a bar at the bottom of the window (DL-92): one line to type in, the conversation unfolds above it
        self.setObjectName("claudeBar")
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 6, 12, 8)
        v.setSpacing(6)
        self.log = QTextBrowser()
        self.log.setOpenLinks(False)
        self.log.setFixedHeight(170)
        self.log.hide()
        v.addWidget(self.log)
        row = QHBoxLayout()
        title = QLabel("Claude")
        title.setObjectName("cardTitle")
        self.input = QLineEdit()
        self.input.setPlaceholderText(tr("Tell Claude what to set up — for example: subtitles bigger, film with a "
                                         "friend in Spanish…"))
        self.input.setToolTip(tr("Claude receives your request and the current settings — never your speech or "
                                 "keys. It runs through your own claude CLI or your Anthropic API key."))
        self.input.returnPressed.connect(self.send)
        self.send_btn = QPushButton(tr("Send"))
        self.send_btn.clicked.connect(self.send)
        self.undo_btn = QPushButton(tr("Undo"))
        self.undo_btn.setEnabled(False)
        self.undo_btn.clicked.connect(self.undo)
        self.fold_btn = QPushButton(tr("Conversation"))
        self.fold_btn.setCheckable(True)
        self.fold_btn.toggled.connect(self.log.setVisible)
        self.status = QLabel()
        self.status.setStyleSheet(f"color:{MUTED}")
        row.addWidget(title)
        row.addWidget(self.input, 1)
        row.addWidget(self.status)
        row.addWidget(self.send_btn)
        row.addWidget(self.undo_btn)
        row.addWidget(self.fold_btn)
        v.addLayout(row)

    def unfold(self) -> None:
        self.fold_btn.setChecked(True)

    # ---------------------------------------------------------------- chat

    def _say(self, who: str, text: str, color: str = "") -> None:
        style = f" style='color:{color}'" if color else ""
        self.log.append(f"<p><b>{html.escape(who)}</b><br><span{style}>{text}</span></p>")

    def send(self) -> None:
        text = self.input.text().strip()
        if not text or self.busy:
            return
        self.input.clear()
        self.unfold()
        self._say(self.t("You"), html.escape(text))
        self.busy = True
        self.send_btn.setEnabled(False)
        self.status.setText(self.t("Claude is thinking…"))
        cfg = self.panel.cfg.model_copy(deep=True)
        history = list(self.history)
        status = self.panel.core.status if self.panel.core.running else None
        stats = self.panel.core.send({"cmd": "stats"}, 0.5) if status else None

        def work() -> None:
            from callsubs import agent

            try:
                diag = agent.diagnostics(cfg, status, stats, agent.system_check(cfg))
                res = asyncio.run(agent.ask(text, cfg, history, diag=diag))
            except Exception as e:  # shown in the chat, never crashes the panel
                self.b.failed.emit(str(e)[:400])
                return
            self.b.done.emit(res)

        self.history.append(("USER", text))
        threading.Thread(target=work, name="claude-console", daemon=True).start()

    def _failed(self, msg: str) -> None:
        self.busy = False
        self.send_btn.setEnabled(True)
        self.status.setText("")
        self._say("Claude", html.escape(msg), BAD)

    def _done(self, res: Result) -> None:
        from callsubs import agent

        self.busy = False
        self.send_btn.setEnabled(True)
        self.status.setText("")
        self.history.append(("ASSISTANT", res.plan.reply))
        details = agent.describe(res.changes) + [f"{self.t('action')}: {a['name']}" for a in res.plan.actions]
        body = html.escape(res.plan.reply)
        if details:
            lines = "<br>".join(html.escape(d) for d in details)
            body += f"<br><span style='color:{MUTED}; font-size:11px'>{lines}</span>"
        self._say("Claude", body)
        if not res.changes and not res.plan.actions:
            return
        if res.sensitive and not self._confirm(res.sensitive):
            self._say("", self.t("Not applied."), MUTED)
            return
        self.apply(res)

    def _confirm(self, items: list[str]) -> bool:
        box = QMessageBox(self)
        box.setWindowTitle(self.t("Claude console"))
        box.setText(self.t("These changes need your confirmation:") + "\n\n" + "\n".join(f"– {i}" for i in items))
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        return box.exec() == QMessageBox.StandardButton.Yes

    # ---------------------------------------------------------------- applying

    def apply(self, res: Result) -> None:
        if res.changes:
            self.undo_cfg = self.panel.cfg.model_copy(deep=True)
            self.panel._switch_settings(res.config)
            self.undo_btn.setEnabled(True)
        for a in res.plan.actions:
            self.run_action(a["name"], a.get("args") or {})
        self._say("", self.t("Applied."), OK)

    def undo(self) -> None:
        if self.undo_cfg is None:
            return
        self.panel._switch_settings(self.undo_cfg)
        self.undo_cfg = None
        self.undo_btn.setEnabled(False)
        self._say("", self.t("The previous settings are back."), OK)

    def run_action(self, name: str, args: dict[str, Any], tries: int = 0) -> None:
        p = self.panel
        needs_core = name not in ("subtitles_on", "subtitles_off", "apply_recommended", "download_model",
                                  "move_mode_on", "move_mode_off", "open_page", "chat_on", "chat_off")
        if needs_core and p.core.state != "on":
            if tries < 120:  # the subtitles are still starting: try again in a moment (up to a minute)
                QTimer.singleShot(500, lambda: self.run_action(name, args, tries + 1))
            return
        if name == "subtitles_on":
            p.switch.setChecked(True)
        elif name == "subtitles_off":
            p.switch.setChecked(False)
        elif name in ("broadcast_on", "broadcast_off"):
            p._toggle_broadcast(name == "broadcast_on")
        elif name in ("chat_on", "chat_off"):
            p._toggle_chat(name == "chat_on")
        elif name in ("move_mode_on", "move_mode_off"):
            p._toggle_move(name == "move_mode_on")
        elif name in ("share_mode_on", "share_mode_off"):
            p.core.send({"cmd": "share_mode", "arg": "on" if name == "share_mode_on" else "off"})
        elif name == "preview":
            p.core.send({"cmd": "preview"})
        elif name == "dub_test":
            p.core.send({"cmd": "dub_test", "lane": str(args.get("lane") or "incoming")})
        elif name == "apply_recommended":
            from callsubs import hardware as hwm

            hwm.apply(p.cfg, hwm.recommend(hwm.tier(hwm.detect())))
            p._sync_all()
            p.save_timer.start(100)
        elif name == "open_page":  # Claude shows the user the right section (DL-92)
            p.go(p._page_index(str(args.get("page") or "home")))
        elif name == "download_model":
            from callsubs import models

            model = str(args.get("name") or "")
            if model in models.REGISTRY:
                threading.Thread(target=models.download, args=(model,), daemon=True).start()
                self._say("", self.t("Downloading {name}…", name=model), MUTED)
