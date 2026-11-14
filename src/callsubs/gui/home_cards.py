"""Home page pieces (DL-90): what a user needs first — get ready, see what will happen, pick a scenario.

- ``SetupCard``: before the first start, the models the settings need, with one download button and progress
  (instead of an error that says to run a terminal command);
- ``summary``: what switching on will do, in plain words (lanes, languages, translation, dubbing);
- ``SCENARIOS``: one-click setups for the common situations (a call, a video, a film together, subtitles
  only) on top of the user's own settings — languages and look stay theirs.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QSizePolicy, QVBoxLayout

from callsubs import prepare
from callsubs.config import Config
from callsubs.gui.widgets import BAD, MUTED, OK, Card


class _Bridge(QObject):
    progress = Signal(str, float)
    finished = Signal(str)  # "" = ok, else the error


class Tile(QFrame):
    """A big clickable choice: a bold title and a wrapped description (a push button cannot wrap)."""

    clicked = Signal()

    def __init__(self, title: str, hint: str) -> None:
        super().__init__()
        self.setObjectName("tile")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 9, 12, 10)
        v.setSpacing(2)
        head = QLabel(title)
        head.setObjectName("tileTitle")
        body = QLabel(hint)
        body.setWordWrap(True)
        body.setObjectName("hint")
        v.addWidget(head)
        v.addWidget(body)
        self.setToolTip(hint)

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        if e.button() == Qt.MouseButton.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit()

    def keyPressEvent(self, e: object) -> None:
        from PySide6.QtGui import QKeyEvent

        if isinstance(e, QKeyEvent) and e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
        elif isinstance(e, QKeyEvent):
            super().keyPressEvent(e)


class SetupCard(Card):
    """Shown only while something must be downloaded; hides itself when everything is there."""

    def __init__(self, cfg: Config, tr: Callable[..., str]) -> None:
        super().__init__(tr("Get ready for the first start"))
        self.cfg = cfg
        self.t = tr
        self.after: Callable[[], None] | None = None  # e.g. switch the subtitles on once it is done
        self.busy = False
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.add(self.text)
        row = QHBoxLayout()
        self.btn = QPushButton()
        self.btn.clicked.connect(lambda: self.start())
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.hide()
        row.addWidget(self.btn)
        row.addWidget(self.bar, 1)
        self.add(row)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setStyleSheet(f"color:{MUTED}")
        self.add(self.status)
        self.b = _Bridge()
        self.b.progress.connect(self._progress)
        self.b.finished.connect(self._finished)
        self.refresh()

    def needs(self) -> list[prepare.Need]:
        return prepare.missing(self.cfg)

    def refresh(self) -> None:
        if self.busy:
            return
        needs = self.needs()
        self.setVisible(bool(needs))
        if not needs:
            return
        t = self.t
        items = ", ".join(f"{t(n.purpose)} ({prepare.size_text(n.size_mb)})" for n in needs)
        self.text.setText(t("Before the first start, CallSubs downloads what it needs to work on this computer "
                            "(once; everything then runs locally): {items}.", items=items))
        self.btn.setText(t("Download ({size})", size=prepare.size_text(prepare.total_mb(needs))))
        self.btn.setEnabled(True)

    def start(self, after: Callable[[], None] | None = None) -> None:
        if self.busy:
            return
        needs = self.needs()
        if not needs:
            if after is not None:
                after()
            return
        self.after = after
        self.busy = True
        self.btn.setEnabled(False)
        self.bar.setValue(0)
        self.bar.show()
        self.status.setStyleSheet(f"color:{MUTED}")
        self.status.setText(self.t("Downloading…"))

        def work() -> None:
            try:
                prepare.download(needs, lambda name, share: self.b.progress.emit(name, share))
            except Exception as e:  # the network, the disk: shown, never a crash
                self.b.finished.emit(str(e)[:300] or e.__class__.__name__)
                return
            self.b.finished.emit("")

        threading.Thread(target=work, name="prepare", daemon=True).start()

    def _progress(self, name: str, share: float) -> None:
        self.bar.setValue(int(share * 1000))
        self.status.setText(self.t("Downloading {name}… {pct}%", name=name, pct=int(share * 100)))

    def _finished(self, error: str) -> None:
        self.busy = False
        self.bar.hide()
        if error:
            self.status.setStyleSheet(f"color:{BAD}")
            self.status.setText(self.t("The download failed: {error}. Check the connection and try again — "
                                       "what is already downloaded is kept.", error=error))
            self.btn.setEnabled(True)
            self.after = None
            return
        self.status.setStyleSheet(f"color:{OK}")
        self.status.setText(self.t("Ready."))
        self.refresh()
        after, self.after = self.after, None
        if after is not None:
            after()


# ---------------------------------------------------------------- what switching on will do


def summary(cfg: Config, tr: Callable[..., str], native: Callable[[str], str]) -> str:
    """"What I hear: English → Russian · My microphone: off · Translation: local · Dubbing: off"."""
    def lang(code: str) -> str:
        return tr("auto-detect") if code == "auto" else native(code)

    parts = []
    if cfg.lane_enabled("incoming"):
        src, dst = cfg.lane_langs("incoming")
        parts.append(f"{tr('What I hear')}: {lang(src)} → {lang(dst)}")
    if cfg.lane_enabled("outgoing"):
        src, dst = cfg.lane_langs("outgoing")
        who = tr("Second language for a viewer") if cfg.mirrored("outgoing") else tr("My microphone")
        parts.append(f"{who}: {lang(src)} → {lang(dst)}")
    else:
        parts.append(f"{tr('My microphone')}: {tr('off')}")
    parts.append(f"{tr('Translation')}: " + (tr("off (subtitles only)") if cfg.mt.backend == "none"
                                              else tr("local, private") if cfg.mt.backend == "local"
                                              else cfg.mt.backend))
    dubbed = [ln for ln in ("incoming", "outgoing") if cfg.dub.lane(ln).enabled and cfg.lane_enabled(ln)]
    parts.append(f"{tr('Dubbing')}: " + (tr("on") if dubbed else tr("off")))
    return " · ".join(parts)


# ---------------------------------------------------------------- one-click scenarios


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str  # English keys of the locales
    hint: str
    apply: Callable[[Config, str], Config]  # (my settings, the viewer's language) → new settings
    needs_viewer_language: bool = False


def _call(c: Config, _v: str) -> Config:
    n = c.model_copy(deep=True)
    n.session.incoming_enabled = n.session.outgoing_enabled = True
    n.lanes.outgoing.source = "own"
    n.mt.backend = "local" if n.mt.backend == "none" else n.mt.backend
    n.broadcast.enabled = False
    n.share_mode.auto_detect = True
    return n


def _interview(c: Config, _v: str) -> Config:
    """Interview / work call (DL-98): the conversation panel at full speed — everyone in my language, my own
    words translated back; I may speak their language or switch to mine (recognised either way). This
    computer's recommended performance settings, the careful pass, questions and voices on; reply
    suggestions off: the panel only translates and shows speech."""
    from callsubs import hardware

    n = c.model_copy(deep=True)
    rec = hardware.recommend(hardware.tier(hardware.detect()))
    hardware.apply(n, {k: v for k, v in rec.items() if k.startswith(("asr.", "mt."))})
    n.session.incoming_enabled = n.session.outgoing_enabled = True
    n.lanes.outgoing.source = "own"
    n.lanes.outgoing.src = "auto"  # their language, or mine when it is easier to explain
    n.lanes.outgoing.dst = ""  # into their language (shown to them only on request)
    n.mt.backend = "local" if n.mt.backend == "none" else n.mt.backend
    n.mt.translate_outgoing_partials = True
    r = n.mt.refine
    r.enabled = r.questions = r.questions_fast = True
    r.settle_sec = min(r.settle_sec, 0.8)  # the careful text sooner
    n.speakers.enabled = n.speakers.incoming = True
    n.assist.enabled = False
    n.chat.enabled = True
    n.chat.assist = False
    n.broadcast.enabled = False
    n.share_mode.auto_detect = True
    return n


def _video(c: Config, _v: str) -> Config:
    n = c.model_copy(deep=True)
    n.session.incoming_enabled, n.session.outgoing_enabled = True, False
    n.mt.backend = "local" if n.mt.backend == "none" else n.mt.backend
    n.broadcast.enabled = False
    return n


def _together(c: Config, viewer: str) -> Config:
    import sys

    n = c.model_copy(deep=True)
    n.session.incoming_enabled = n.session.outgoing_enabled = True
    n.lanes.outgoing.source = "incoming"  # the same sound, a second language
    n.lanes.outgoing.dst = viewer
    n.mt.backend = "local" if n.mt.backend == "none" else n.mt.backend
    if not sys.platform.startswith("linux"):
        # Windows / macOS (DL-95): my subtitles are left out of the shared picture, the viewer's are in it
        n.overlay.incoming.in_screen_share = False
        n.overlay.outgoing.visible = n.overlay.outgoing.in_screen_share = True
        n.broadcast.enabled = False
        return n
    n.overlay.outgoing.visible = False  # the viewer's subtitles are not on my screen …
    n.broadcast.enabled = True  # … but in the broadcast window, which I share
    n.broadcast.incoming.visible = False
    n.broadcast.outgoing.visible = True
    return n


def _subs_only(c: Config, _v: str) -> Config:
    n = c.model_copy(deep=True)
    n.session.incoming_enabled, n.session.outgoing_enabled = True, False
    n.mt.backend = "none"
    n.broadcast.enabled = False
    return n


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("call", "Call", "Their speech in my language, mine in theirs", _call),
    Scenario("interview", "Interview or work call",
             "Everyone's speech in my language in a side window; my own words translated back to check them",
             _interview),
    Scenario("video", "Video or stream", "Everything the computer plays, in my language", _video),
    Scenario("together", "Film with a friend",
             "Subtitles for me; for the viewer of my shared screen in their language (the broadcast window)"
             if sys.platform.startswith("linux") else
             "Subtitles for me; the viewer's language is shown in my shared screen, mine is not", _together, True),
    Scenario("subs", "Subtitles only", "No translation: what is said, as text", _subs_only),
)
