"""Control panel (DESIGN §8, docs/UI.md): one window with a big on/off switch, the start-up
progress, the session text and every setting from the look of the subtitles to the engines.

- The pipeline runs in a separate core process (``gui/core.py``); the panel talks to it over the
  control socket. Settings are saved to config.toml at once (only changed values); the core
  re-reads what can change live (``ctl reload``), the rest is offered as "Restart now".
- One panel per user: a second launch brings the existing window to the front.
- The tray icon (if the desktop has one) keeps subtitles running when the window is closed.
"""

from __future__ import annotations

import contextlib
import html
import os
import shlex
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFont, QGuiApplication, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFontComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QSystemTrayIcon,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from callsubs import models
from callsubs.config import SCOPES, Config, load_config, save_config
from callsubs.gui.core import CoreController, core_log_path
from callsubs.gui.i18n import Tr, ui_lang
from callsubs.gui.icons import nav_icon, refresh_icon, swap_icon
from callsubs.gui.providers_page import ProvidersPage, engine_items
from callsubs.gui.widgets import (
    BAD,
    MUTED,
    OK,
    WARN,
    Card,
    ColorButton,
    LevelMeter,
    Segmented,
    StepList,
    Switch,
    WrapCheckBox,
    dot,
)
from callsubs.langdata import native_name

# session languages; their own names come from the language data
SESSION_LANGS = ("en", "ru", "uk", "de", "fr", "es", "it", "pt", "pl", "cs", "nl", "tr", "ar", "hi", "ja", "ko", "zh",
                 "vi", "kk", "he")
LANGS = [(c, native_name(c)) for c in SESSION_LANGS]
HOTKEY_LABELS = {"toggle_incoming": "Toggle their lane", "toggle_outgoing": "Toggle my lane",
                 "share_mode": "Sharing preset", "hide_all": "Hide all", "scope": "Next display mode",
                 "assist": "Suggestions on/off", "move": "Move subtitles", "chat": "Conversation panel",
                 "pause": "Pause", "quit": "Quit"}
FADES = [0.0, 30.0, 15.0, 6.0, 3.0]
SCOPE_TEXT = {"line": ("One line", "one live line, constantly updated"),
              "sentence": ("Sentence", "the last sentence"),
              "utterance": ("Phrase", "everything since the last pause"),
              "turn": ("Turn", "everything until I answer"),
              "all": ("Everything", "everything from the start")}
LINUX = sys.platform.startswith("linux")  # Windows / macOS hide what needs PipeWire or X11 (DL-94, DL-95)
PANEL_KEY = f"callsubs-panel-{os.getuid() if hasattr(os, 'getuid') else os.environ.get('USERNAME', 'me')}"


def get_path(cfg: BaseModel, path: str) -> Any:
    obj: Any = cfg
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def set_path(cfg: BaseModel, path: str, value: Any) -> None:
    """Assign with validation (pydantic ``validate_assignment``); raises ValidationError."""
    *parents, leaf = path.split(".")
    obj: Any = cfg
    for part in parents:
        obj = getattr(obj, part)
    setattr(obj, leaf, value)


def bg_alpha(rgba: str) -> float:
    from callsubs.overlay.layout import parse_rgba

    return parse_rgba(rgba)[3]


def with_alpha(rgba: str, a: float) -> str:
    from callsubs.overlay.layout import parse_rgba

    r, g, b, _ = parse_rgba(rgba)
    return f"rgba({round(r * 255)},{round(g * 255)},{round(b * 255)},{a:.2f})"


def relaunch_panel() -> None:
    """Start a new panel (it waits until this one is gone) and quit this one; the core keeps running."""
    from PySide6.QtCore import QProcess

    env = dict(os.environ, CALLSUBS_PANEL_RELAUNCH="1")
    from callsubs.proc import module_argv

    argv = module_argv("callsubs", "gui", *(sys.argv[sys.argv.index("gui") + 1:] if "gui" in sys.argv else []))
    proc = QProcess()
    proc.setProgram(argv[0])
    proc.setArguments(argv[1:])
    from PySide6.QtCore import QProcessEnvironment

    pe = QProcessEnvironment()
    for k, v in env.items():
        pe.insert(k, v)
    proc.setProcessEnvironment(pe)
    proc.startDetached()
    QApplication.quit()


def run_panel(config_path: Path | None) -> int:
    from PySide6.QtNetwork import QLocalServer, QLocalSocket

    QGuiApplication.setApplicationName("callsubs")
    QGuiApplication.setDesktopFileName("callsubs")  # WM_CLASS / app id → matches callsubs.desktop for docks
    app = QApplication.instance() or QApplication(["callsubs"])
    assert isinstance(app, QApplication)
    QApplication.setWindowIcon(QIcon.fromTheme("callsubs"))

    # one panel per user: a second launch raises the first window (a relaunch waits for the old one to go)
    sock = QLocalSocket()
    sock.connectToServer(PANEL_KEY)
    waits = 30 if os.environ.pop("CALLSUBS_PANEL_RELAUNCH", "") else 0
    while waits and sock.waitForConnected(300):
        sock.disconnectFromServer()
        time.sleep(0.2)
        waits -= 1
        sock = QLocalSocket()
        sock.connectToServer(PANEL_KEY)
    if sock.waitForConnected(300):
        sock.write(b"show\n")
        sock.waitForBytesWritten(300)
        sock.disconnectFromServer()
        return 0
    QLocalServer.removeServer(PANEL_KEY)
    server = QLocalServer()
    server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
    server.listen(PANEL_KEY)

    try:
        cfg = load_config(config_path)
    except Exception as e:  # broken config: show defaults, do not overwrite until a change
        print(f"callsubs: config error, using defaults: {e}", file=sys.stderr)
        cfg = Config()
    win = Panel(cfg, config_path)
    def on_second_launch() -> None:
        server.nextPendingConnection()
        win.bring_up()

    server.newConnection.connect(on_second_launch)
    app.setQuitOnLastWindowClosed(False)
    win.show()
    QTimer.singleShot(0, win.first_poll)
    code = app.exec()
    server.close()
    return int(code)


TRANSLATOR_TEXT = {"none": "no translation", "local": "local translation", "hybrid": "local + Claude",
                   "claude-cli": "Claude session", "claude-api": "Claude API"}
STATE_COLORS = {"off": MUTED, "starting": WARN, "on": OK, "paused": MUTED, "stopping": WARN, "error": BAD}
STATE_TEXT = {"off": "Off", "starting": "Starting…", "on": "On", "paused": "Paused (models stay loaded)",
              "stopping": "Stopping…", "error": "Error"}


def tray_icon(color: str) -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(color))
    p.setPen(QColor("#202020"))
    p.drawRoundedRect(4, 10, 56, 44, 10, 10)
    p.setPen(QColor("#FFFFFF"))
    f = p.font()
    f.setPixelSize(24)
    f.setBold(True)
    p.setFont(f)
    p.drawText(pm.rect(), Qt.AlignmentFlag.AlignCenter, "CC")
    p.end()
    return QIcon(pm)


STYLE = """
QMainWindow, #page { background: palette(window); }
#sidebar { background: palette(base); border: none; outline: 0; }
#sidebarBox { background: palette(base); border-right: 1px solid palette(mid); }
#sidebar::item { padding: 9px 14px; border-radius: 8px; margin: 2px 8px; }
#sidebar::item:selected { background: palette(highlight); color: palette(highlighted-text); }
#header { background: palette(base); border-bottom: 1px solid palette(mid); }
#title { font-size: 20px; font-weight: 600; }
#state { font-size: 13px; }
#card { background: palette(base); border: 1px solid palette(mid); border-radius: 12px; }
#cardTitle { font-size: 14px; font-weight: 600; }
QPushButton#cardToggle { font-size: 14px; font-weight: 600; text-align: left; border: none; padding: 0; }
#hint { color: palette(placeholder-text); }
#banner { background: #FFF4D6; border: 1px solid #E9C46A; border-radius: 10px; color: #4A3B00; }
#sidebar::item:disabled { color: palette(placeholder-text); font-size: 11px; font-weight: 600;
  padding: 14px 14px 3px 14px; margin: 0 8px; background: transparent; }
QPushButton#headerToggle { padding: 5px 10px; }
QPushButton#headerToggle:checked { background: palette(highlight); color: palette(highlighted-text);
  border: 1px solid palette(highlight); border-radius: 4px; }
#claudeBar { background: palette(base); border-top: 1px solid palette(mid); }
#tile { border: 1px solid palette(mid); border-radius: 10px; background: palette(button); }
#tile:hover, #tile:focus { border-color: palette(highlight); }
#tileTitle { font-weight: 600; }
QPushButton#segFirst, QPushButton#segMid, QPushButton#segLast {
  padding: 7px 10px; border: 1px solid palette(mid); background: palette(button); }
QPushButton#segFirst { border-top-left-radius: 8px; border-bottom-left-radius: 8px; }
QPushButton#segLast { border-top-right-radius: 8px; border-bottom-right-radius: 8px; }
QPushButton#segFirst:checked, QPushButton#segMid:checked, QPushButton#segLast:checked {
  background: palette(highlight); color: palette(highlighted-text); border-color: palette(highlight); }
"""


class Panel(QMainWindow):
    def __init__(self, cfg: Config, config_path: Path | None) -> None:
        super().__init__()
        self.cfg = cfg
        self.config_path = config_path
        self.tr_ = Tr(ui_lang(cfg.ui.language, cfg.session.mine))
        if self.tr_.rtl:  # Arabic, Urdu, Persian
            QApplication.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.core = CoreController(config_path)
        self.restart_needed: list[str] = []
        self._syncers: list[Callable[[], None]] = []
        self._hist_ver = 0
        self._hist: dict[int, dict[str, Any]] = {}
        self._speaker_names: dict[str, str] = {}
        self._hist_open: dict[str, Any] | None = None
        self._hist_out: dict[int, dict[str, Any]] = {}  # my lane's pieces (the dialogue view)
        self._last_backend = cfg.mt.backend if cfg.mt.backend != "none" else "local"
        self._quitting = False
        self._engine_combos: list[tuple[QComboBox, str, str]] = []  # (combo, config path, stage)
        self._placement_ver = 0
        self._auto_hidden = False  # the panel hid itself for screen sharing / hide-all
        self.setWindowTitle("CallSubs")
        self.setMinimumSize(860, 600)
        self.resize(980, 700)
        self.setStyleSheet(STYLE)
        self._build()
        self._build_tray()
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.timeout.connect(self._save_now)
        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self.poll)
        self.poll_timer.start(500)

    # ================================================================== layout

    def _build(self) -> None:
        t = self.tr_
        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        # ---- header: switch + state
        header = QFrame()
        header.setObjectName("header")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(20, 14, 20, 14)
        self.switch = Switch(w=72, h=38)
        self.switch.setToolTip(t("Switch subtitles on or off"))
        self.switch.toggled.connect(self._on_switch)
        hl.addWidget(self.switch)
        col = QVBoxLayout()
        col.setSpacing(2)
        title = QLabel(t("Subtitles"))
        title.setObjectName("title")
        self.state_label = QLabel()
        self.state_label.setObjectName("state")
        self.state_label.setTextFormat(Qt.TextFormat.RichText)
        col.addWidget(title)
        col.addWidget(self.state_label)
        hl.addLayout(col, 1)
        self.move_btn = QPushButton(t("Move subtitles"))
        self.move_btn.setCheckable(True)
        self.move_btn.setObjectName("headerToggle")
        self.move_btn.setToolTip(t("Drag the subtitles with the mouse; press again to lock them"))
        self.move_btn.setProperty("tip", self.move_btn.toolTip())
        self.move_btn.clicked.connect(self._toggle_move)
        hl.addWidget(self.move_btn)
        self.share_btn = QPushButton(t("Screen sharing"))
        self.share_btn.setCheckable(True)
        self.share_btn.setObjectName("headerToggle")
        self.share_btn.setToolTip(t("Apply the screen-sharing visibility (section «Visibility»)"))
        self.share_btn.setProperty("tip", self.share_btn.toolTip())
        self.share_btn.clicked.connect(lambda on: self.core.send({"cmd": "share_mode", "arg": "on" if on else "off"}))
        hl.addWidget(self.share_btn)
        self.bc_btn = QPushButton(t("Broadcast"))
        self.bc_btn.setCheckable(True)
        self.bc_btn.setObjectName("headerToggle")
        self.bc_btn.setToolTip(t("The window to share: a copy of the film window with the viewers' subtitles"))
        self.bc_btn.clicked.connect(self._toggle_broadcast)
        hl.addWidget(self.bc_btn)
        self.bc_btn.setVisible(LINUX)  # elsewhere a lane is simply shown in screen sharing (DL-95)
        self.chat_btn = QPushButton(t("Conversation panel"))
        self.chat_btn.setCheckable(True)
        self.chat_btn.setObjectName("headerToggle")
        self.chat_btn.setToolTip(t("Everyone's speech in my language in a side window, like a messenger; the "
                                   "subtitles at the bottom hide meanwhile"))
        self.chat_btn.setProperty("tip", self.chat_btn.toolTip())
        self.chat_btn.clicked.connect(self._toggle_chat)
        hl.addWidget(self.chat_btn)
        self.hide_btn = QPushButton(t("Hide everything"))
        self.hide_btn.setCheckable(True)
        self.hide_btn.setObjectName("headerToggle")
        self.hide_btn.setToolTip(t("Hide everything (screen sharing, screenshots)"))
        self.hide_btn.setProperty("tip", self.hide_btn.toolTip())
        self.hide_btn.clicked.connect(lambda on: self.core.send({"cmd": "hide_all", "arg": "on" if on else "off"}))
        hl.addWidget(self.hide_btn)
        outer.addWidget(header)
        # ---- restart banner
        self.banner = QFrame()
        self.banner.setObjectName("banner")
        bl = QHBoxLayout(self.banner)
        bl.setContentsMargins(14, 8, 10, 8)
        self.banner_text = QLabel()
        self.banner_text.setWordWrap(True)
        bl.addWidget(self.banner_text, 1)
        rb = QPushButton(t("Restart now"))
        rb.clicked.connect(self._restart)
        bl.addWidget(rb)
        wrap = QWidget()
        wl = QVBoxLayout(wrap)
        wl.setContentsMargins(16, 10, 16, 0)
        wl.addWidget(self.banner)
        self.banner_wrap = wrap
        wrap.hide()
        outer.addWidget(wrap)
        # ---- body: sidebar + pages
        body = QHBoxLayout()
        body.setSpacing(0)
        self.nav = QListWidget()
        self.nav.setObjectName("sidebar")
        self.nav.setFixedWidth(224)
        self.nav.setWordWrap(True)  # long names wrap instead of a sideways scrollbar (DL-90)
        self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.nav.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.pages = QStackedWidget()
        side = QWidget()  # search above the menu (DL-91)
        side.setObjectName("sidebarBox")
        side.setFixedWidth(224)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(8, 8, 8, 0)
        sv.setSpacing(6)
        self.search = QLineEdit()
        self.search.setPlaceholderText(self.tr_("Find a setting…"))
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._search_changed)
        self.search_results = QListWidget()
        self.search_results.setObjectName("sidebar")
        self.search_results.setWordWrap(True)
        self.search_results.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.search_results.itemClicked.connect(self._search_go)
        self.search_results.itemActivated.connect(self._search_go)
        self.search_results.hide()
        self.nav.setFixedWidth(216)
        sv.addWidget(self.search)
        sv.addWidget(self.nav, 1)
        sv.addWidget(self.search_results, 1)
        body.addWidget(side)
        body.addWidget(self.pages, 1)
        from callsubs.gui.console_page import ConsolePage

        self.console = ConsolePage(self, self.tr_)  # Claude at the bottom, on every page (DL-92)
        outer.addLayout(body, 1)
        outer.addWidget(self.console)
        self.setCentralWidget(root)
        groups: list[tuple[str, list[tuple[str, Callable[[], QWidget]]]]] = [
            ("", [("Home", self._page_home),
                  ("Session text", self._page_text)]),
            ("Subtitles", [("Appearance", self._page_look),
                           ("Visibility", self._page_visibility),
                           *([("Broadcast", self._page_broadcast)] if LINUX else [])]),
            ("Speech and translation", [("Input & output", self._page_lanes),
                                        ("Recognition", self._page_asr),
                                        ("My speech", self._page_mic),
                                        ("Translation", self._page_translation),
                                        ("Suggestions", self._page_assist)]),
            ("Voice", [("Dubbing", self._page_dub),
                       ("Voice calibration", self._page_calibration)]),
            ("System", [("Services (API)", self._page_providers),
                        ("Sharing & keys", self._page_share),
                        ("Session log", self._page_log),
                        ("System", self._page_system)]),
        ]
        self._row_page: dict[int, int] = {}  # sidebar row → page (group headings have none, DL-90)
        self._page_builders: list[Callable[[], QWidget]] = []
        self._search_hits: dict[int, QWidget] = {}
        self._index: list[tuple[int, str, QWidget]] | None = None
        for heading, items in groups:
            if heading:
                head = QListWidgetItem(t(heading).upper())
                head.setFlags(Qt.ItemFlag.NoItemFlags)
                self.nav.addItem(head)
            for name, build in items:
                self._page_builders.append(build)
                self._row_page[self.nav.count()] = self.pages.count()
                # the app's own line icons, one style (DL-91): the theme's colourful pictures looked like emoji
                ico = nav_icon(build.__name__.removeprefix("_page_"))
                self.nav.addItem(QListWidgetItem(ico, t(name)))
                self.pages.addWidget(self._scroll(build()))
        self.nav.currentRowChanged.connect(self._nav_changed)
        for combo in self.findChildren(QComboBox):  # long entries must not widen the page (DL-90)
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(10)
        self.nav.setCurrentRow(0)
        self._sync_all()

    # ---------------------------------------------------------------- settings search (DL-91)

    def _search_index(self) -> list[tuple[int, str, QWidget]]:
        """(page, text, widget) for every label, checkbox, button and card title of every page."""
        if self._index is None:
            idx: list[tuple[int, str, QWidget]] = []
            for page in range(self.pages.count()):
                root = self.pages.widget(page)
                if root is None:
                    continue
                for wdg in root.findChildren(QWidget):
                    if isinstance(wdg, QLabel):
                        raw = "" if wdg.text().startswith("<") else wdg.text()
                    elif isinstance(wdg, QCheckBox | QPushButton):
                        raw = wdg.text()
                    else:
                        continue
                    text = " ".join(raw.split())
                    if 2 < len(text) < 160:
                        idx.append((page, text, wdg))
            self._index = idx
        return self._index

    def _search_changed(self, query: str) -> None:
        q = query.strip().lower()
        self.nav.setVisible(not q)
        self.search_results.setVisible(bool(q))
        if not q:
            return
        self.search_results.clear()
        names = {p: self.nav.item(r).text() for r, p in self._row_page.items()}
        seen: set[tuple[int, str]] = set()
        for page, text, wdg in self._search_index():
            if q in text.lower() and (page, text) not in seen:
                seen.add((page, text))
                it = QListWidgetItem(f"{text}\n{names.get(page, '')}")
                it.setData(Qt.ItemDataRole.UserRole, (page, len(seen) - 1))
                self._search_hits[len(seen) - 1] = wdg
                self.search_results.addItem(it)
            if len(seen) >= 40:
                break
        if not seen:
            empty = QListWidgetItem(self.tr_("Nothing found"))
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            self.search_results.addItem(empty)

    def _search_go(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if not data:
            return
        page, hit = data
        wdg = self._search_hits.get(hit)
        self.go(page)
        if wdg is None:
            return
        area = self.pages.widget(page)
        if isinstance(area, QScrollArea):
            area.ensureWidgetVisible(wdg, 40, 80)
        old = wdg.styleSheet()  # a short highlight, so the eye finds it
        wdg.setStyleSheet(old + "; background: palette(highlight); color: palette(highlighted-text);"
                                "border-radius: 4px;")
        QTimer.singleShot(1500, lambda: wdg.setStyleSheet(old))

    def _nav_changed(self, row: int) -> None:
        if row in self._row_page:
            self.pages.setCurrentIndex(self._row_page[row])

    def go(self, page: int) -> None:
        """Show page number ``page`` (as built, without the headings)."""
        row = next((r for r, p in self._row_page.items() if p == page), 0)
        self.nav.setCurrentRow(row)

    def _scroll(self, w: QWidget) -> QScrollArea:
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setFrameShape(QFrame.Shape.NoFrame)
        w.setObjectName("page")
        sa.setWidget(w)
        return sa

    def _page(self) -> tuple[QWidget, QVBoxLayout]:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(20, 16, 20, 20)
        v.setSpacing(14)
        return w, v

    def _hint(self, text: str) -> QLabel:
        lab = QLabel(text)
        lab.setObjectName("hint")
        lab.setWordWrap(True)
        return lab

    # ================================================================== bound controls

    def _changed(self, path: str, value: Any) -> bool:
        try:
            set_path(self.cfg, path, value)
        except ValidationError:
            self.statusBar().showMessage(self.tr_("Invalid value") + f": {path}", 4000)
            return False
        self.save_timer.start(350)
        if getattr(self, "preview", None) is not None and path.startswith(("overlay.", "speakers.")):
            self.preview.update()
        return True

    def check(self, path: str, text: str) -> QCheckBox:
        cb = WrapCheckBox(self.tr_(text))
        cb.toggled.connect(lambda on: self._changed(path, on))
        self._syncers.append(lambda: self._quiet(cb, lambda: cb.setChecked(bool(get_path(self.cfg, path)))))
        return cb

    def combo(self, path: str, items: list[tuple[Any, str]],
              on_change: Callable[[Any], None] | None = None) -> QComboBox:
        c = QComboBox()
        c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)  # before the items
        c.setMinimumContentsLength(10)
        for value, text in items:
            c.addItem(self.tr_(text), value)

        def sync() -> None:
            v = get_path(self.cfg, path)
            if c.findData(v) < 0:
                c.addItem(str(v), v)
            c.setCurrentIndex(c.findData(v))

        def changed(_i: int) -> None:
            if self._changed(path, c.currentData()) and on_change is not None:
                on_change(c.currentData())

        c.currentIndexChanged.connect(changed)
        self._syncers.append(lambda: self._quiet(c, sync))
        return c

    def _language_combo(self) -> QComboBox:
        """24 interface languages with their own names and flags (DL-79); applied by reopening the panel."""
        from callsubs.gui.flags import flag_icon
        from callsubs.i18n import LANGUAGES

        c = self.combo("ui.language", [("auto", "Auto")], on_change=lambda _v: self._offer_relaunch())
        for lang in LANGUAGES:
            c.addItem(flag_icon(lang.code), lang.native if lang.native == lang.english
                      else f"{lang.native} — {lang.english}", lang.code)
        c.setMaxVisibleItems(25)
        return c

    def _offer_relaunch(self) -> None:
        t = self.tr_
        box = QMessageBox(self)
        box.setWindowTitle(t("Interface language"))
        box.setText(t("The new language is used after the panel is reopened. Reopen it now? "
                      "(the subtitles keep running)"))
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if box.exec() == QMessageBox.StandardButton.Yes:
            if self.save_timer.isActive():  # the new language must be on disk for the new panel
                self.save_timer.stop()
                self._save_now()
            self._quitting = True
            if self.tray is not None:
                self.tray.hide()
            relaunch_panel()

    def spin(self, path: str, lo: float, hi: float, step: float = 1, decimals: int = 0,
             suffix: str = "") -> QSpinBox | QDoubleSpinBox:
        s: QSpinBox | QDoubleSpinBox
        if decimals:
            s = QDoubleSpinBox()
            s.setDecimals(decimals)
        else:
            s = QSpinBox()
        s.setRange(lo, hi)  # type: ignore[arg-type]
        s.setSingleStep(step)  # type: ignore[arg-type]
        if suffix:
            s.setSuffix(suffix)
        s.setKeyboardTracking(False)
        s.valueChanged.connect(lambda v: self._changed(path, float(v) if decimals else int(v)))
        self._syncers.append(lambda: self._quiet(s, lambda: s.setValue(get_path(self.cfg, path))))
        return s

    def color(self, path: str) -> ColorButton:
        b = ColorButton(str(get_path(self.cfg, path)))
        b.changed.connect(lambda c: self._changed(path, c))
        self._syncers.append(lambda: b.set_color(str(get_path(self.cfg, path))))
        return b

    def _hotkey(self, key: str) -> QWidget:
        from callsubs.gui.widgets import HotkeyEdit

        ed = HotkeyEdit(self.tr_)

        def changed(accel: str) -> None:
            other = next((k for k in type(self.cfg.hotkeys).model_fields
                          if k != key and accel and str(getattr(self.cfg.hotkeys, k)) == accel), None)
            if other is not None:  # the same keys for two actions: say which one
                self.statusBar().showMessage(self.tr_("These keys are already used: {name}",
                                                      name=self.tr_(HOTKEY_LABELS.get(other, other))), 6000)
                ed.set_value(str(get_path(self.cfg, f"hotkeys.{key}")))
                return
            self._changed(f"hotkeys.{key}", accel)

        ed.changed.connect(changed)
        self._syncers.append(lambda: ed.set_value(str(get_path(self.cfg, f"hotkeys.{key}"))))
        return ed

    def line(self, path: str) -> QLineEdit:
        e = QLineEdit()
        e.editingFinished.connect(lambda: self._changed(path, e.text().strip()))
        self._syncers.append(lambda: self._quiet(e, lambda: e.setText(str(get_path(self.cfg, path)))))
        return e

    def _bg_color_button(self, path: str) -> ColorButton:
        """Colour of the plate (the opacity slider keeps its alpha)."""
        from callsubs.overlay.layout import parse_rgba

        def hex_of(rgba: str) -> str:
            r, g, b, _a = parse_rgba(rgba)
            return f"#{round(r * 255):02X}{round(g * 255):02X}{round(b * 255):02X}"

        b = ColorButton(hex_of(str(get_path(self.cfg, path))))

        def changed(c: str) -> None:
            col = QColor(c)
            a = bg_alpha(str(get_path(self.cfg, path)))
            self._changed(path, f"rgba({col.red()},{col.green()},{col.blue()},{a:.2f})")

        b.changed.connect(changed)
        self._syncers.append(lambda: b.set_color(hex_of(str(get_path(self.cfg, path)))))
        return b

    def _reset_position(self, prefix: str) -> None:
        self._changed(f"{prefix}.position", "anchor")
        self._sync_all()

    def _toggle_broadcast(self, on: bool) -> None:
        self._changed("broadcast.enabled", on)
        self._sync_all()
        if self.core.send({"cmd": "broadcast", "arg": "on" if on else "off"}) is None and on:
            self.statusBar().showMessage(self.tr_("Switch the subtitles on first"), 3000)

    def _toggle_chat(self, on: bool) -> None:
        """Conversation panel (DL-98): remembered in the settings; a running session switches at once."""
        self._changed("chat.enabled", on)
        self._sync_all()
        if self.core.send({"cmd": "chat", "arg": "on" if on else "off"}) is None and on:
            self.statusBar().showMessage(self.tr_("The conversation panel opens when the subtitles start"), 5000)

    def _reload_chat(self) -> None:
        """The core saved chat settings (the window was moved, its view changed): take them over."""
        try:
            disk = load_config(self.config_path)
        except Exception:
            return
        self.cfg.chat = disk.chat
        self._sync_all()

    def _toggle_move(self, on: bool) -> None:
        r = self.core.send({"cmd": "move_mode", "arg": "on" if on else "off"})
        if r is None:
            self.move_btn.setChecked(False)
            self.statusBar().showMessage(self.tr_("Switch the subtitles on first"), 3000)

    def _engine_combo(self, path: str, stage: str) -> QComboBox:
        c = self.combo(path, engine_items(self.cfg, stage, self.tr_))
        self._engine_combos.append((c, path, stage))
        return c

    def _rebuild_engines(self) -> None:
        for c, _path, stage in self._engine_combos:
            items = engine_items(self.cfg, stage, self.tr_)
            c.blockSignals(True)
            try:
                self._refill(c, items)
            finally:
                c.blockSignals(False)
        self._sync_all()

    @staticmethod
    def _refill(c: QComboBox, items: list[tuple[Any, str]]) -> None:
        c.clear()
        for value, text in items:
            c.addItem(text, value)

    def _bind_opacity(self, slider: QSlider, path: str) -> None:
        def changed(val: int) -> None:
            self._changed(path, with_alpha(str(get_path(self.cfg, path)), val / 100))

        def sync() -> None:
            slider.setValue(round(bg_alpha(str(get_path(self.cfg, path))) * 100))

        slider.valueChanged.connect(changed)
        self._syncers.append(lambda: self._quiet(slider, sync))

    @staticmethod
    def _quiet(w: QWidget, fn: Callable[[], None]) -> None:
        w.blockSignals(True)
        try:
            fn()
        finally:
            w.blockSignals(False)

    def _sync_all(self) -> None:
        for s in self._syncers:
            s()

    def _form(self, card: Card) -> QFormLayout:
        f = QFormLayout()
        f.setHorizontalSpacing(18)
        f.setVerticalSpacing(10)
        f.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        # a long label goes above its field when the row does not fit, instead of widening the page (DL-90)
        f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        card.add(f)
        return f

    # ================================================================== pages

    def _page_home(self) -> QWidget:
        from callsubs.gui.home_cards import SetupCard

        t = self.tr_
        w, v = self._page()
        # --- before the first start: what has to be downloaded (DL-90)
        self.setup_card = SetupCard(self.cfg, t)
        self._syncers.append(self.setup_card.refresh)
        v.addWidget(self.setup_card)
        if sys.platform == "darwin":  # without BlackHole macOS cannot hear the computer's sound (DL-94)
            note = self._cable_note(only_missing=True)
            if not note.property("ok"):
                v.addWidget(note)
        # --- status
        st = Card(t("Status"))
        self.summary_label = QLabel()
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextFormat(Qt.TextFormat.RichText)
        st.add(self.summary_label)
        self.steps = StepList(t)
        st.add(self.steps)
        row = QHBoxLayout()
        self.sound_label = QLabel(t("Sound"))
        self.meter = LevelMeter()
        self.speech_label = QLabel("")
        self.speech_label.setObjectName("hint")
        row.addWidget(self.sound_label)
        row.addWidget(self.meter, 1)
        row.addWidget(self.speech_label)
        st.add(row)
        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(f"color: {BAD}")
        self.error_label.hide()
        st.add(self.error_label)
        self.fix_btn = QPushButton(self.tr_("Help me fix it"))  # → the Claude console with the error (DL-90)
        self.fix_btn.setToolTip(self.tr_("Claude looks at the error, the session and this computer, then fixes "
                                         "the settings or says what to do"))
        self.fix_btn.clicked.connect(self._ask_about_error)
        self.fix_btn.hide()
        st.add(self.fix_btn)
        v.addWidget(st)
        # --- languages and mode
        lang = Card(t("Languages"))
        f = self._form(lang)
        their_items: list[tuple[Any, str]] = [("auto", t("Auto-detect"))] + [(c, f"{n} ({c})") for c, n in LANGS]
        mine_items: list[tuple[Any, str]] = [(c, f"{n} ({c})") for c, n in LANGS]
        self.their_combo = self.combo("session.their", their_items)
        self.mine_combo = self.combo("session.mine", mine_items)
        swap = QPushButton()
        swap.setIcon(swap_icon())
        swap.setFixedWidth(44)
        swap.setToolTip(t("swap languages"))
        swap.clicked.connect(self._swap_langs)
        lr = QHBoxLayout()
        lr.addWidget(self.their_combo, 1)
        lr.addWidget(swap)
        lr.addWidget(self.mine_combo, 1)
        lab = QLabel(f"{t('They speak')}  →  {t('I read')}")
        f.addRow(lab)
        f.addRow(lr)
        self.mode = Segmented([("translate", t("Translate"), ""), ("none", t("Subtitles only (no translation)"), "")])
        self.mode.changed.connect(self._set_mode)
        self._syncers.append(lambda: self.mode.set_value("none" if self.cfg.mt.backend == "none" else "translate"))
        f.addRow(t("Mode"), self.mode)
        v.addWidget(lang)
        # --- one-click scenarios (DL-90)
        v.addWidget(self._scenarios_card())
        # --- display
        disp = Card(t("Show on screen"))
        self.scope_seg = Segmented([(s, t(SCOPE_TEXT[s][0]), t(SCOPE_TEXT[s][1])) for s in SCOPES])
        self.scope_seg.changed.connect(self._set_scope)
        self._syncers.append(lambda: self.scope_seg.set_value(self.cfg.overlay.incoming.scope))
        disp.add(self.scope_seg)
        self.scope_hint = self._hint(t(SCOPE_TEXT[self.cfg.overlay.incoming.scope][1]))
        disp.add(self.scope_hint)
        f = self._form(disp)
        fades: list[tuple[Any, str]] = [(x, t("Never") if x == 0 else t("after {n} s of silence", n=int(x)))
                                        for x in FADES]
        f.addRow(t("Subtitles disappear"), self.combo("segment.fade_after_sec", fades))
        legend = QLabel()
        legend.setTextFormat(Qt.TextFormat.RichText)
        self._syncers.append(lambda: legend.setText(self._legend()))
        f.addRow(t("Colours"), legend)
        ex = QPushButton(t("Show example"))
        ex.clicked.connect(lambda: self.core.send({"cmd": "preview"}))
        f.addRow("", ex)
        v.addWidget(disp)
        # --- source
        src = Card(t("Their voice from"))
        f = self._form(src)
        f.addRow(self.combo("audio.incoming_source", self._sources()))
        v.addWidget(src)
        v.addStretch(1)
        return w

    def _page_text(self) -> QWidget:
        t = self.tr_
        w, v = self._page()
        txt = Card(t("Current session"))
        legend = QLabel()
        legend.setTextFormat(Qt.TextFormat.RichText)
        self._syncers.append(lambda: legend.setText(self._legend()))
        txt.add(legend)
        tools = QHBoxLayout()  # find, copy, export (DL-90)
        self.find_box = QLineEdit()
        self.find_box.setPlaceholderText(t("Find in the text…"))
        self.find_box.setClearButtonEnabled(True)
        self.find_box.textChanged.connect(lambda _q: self._render_history())
        self.find_count = QLabel()
        self.find_count.setObjectName("hint")
        copy_btn = QPushButton(t("Copy all"))
        copy_btn.clicked.connect(self._copy_transcript)
        export_btn = QPushButton(t("Export…"))
        export_btn.setToolTip(t("Subtitles or a transcript of a saved session (Session log)"))
        export_btn.clicked.connect(lambda: self.go(self._page_index("log")))
        tools.addWidget(self.find_box, 1)
        tools.addWidget(self.find_count)
        tools.addWidget(copy_btn)
        tools.addWidget(export_btn)
        txt.add(tools)
        self.transcript = QTextBrowser()
        self.transcript.setMinimumHeight(460)
        self.transcript.setOpenLinks(False)
        self.transcript.anchorClicked.connect(self._rename_speaker)
        self.transcript.setStyleSheet("QTextBrowser { background: #1E1F22; color: #E8E8E8; border-radius: 8px;"
                                      " padding: 6px; font-size: 15px; }")
        txt.add(self.transcript, stretch=1)
        v.addWidget(txt, 1)
        qc = Card(t("Questions"))  # the session's questions, newest first (DL-80)
        self.questions_card = qc
        self.questions = QListWidget()
        self.questions.setMaximumHeight(150)
        self.questions.itemClicked.connect(
            lambda it: self.transcript.scrollToAnchor(str(it.data(Qt.ItemDataRole.UserRole))))
        qc.add(self.questions)
        qc.add(self._hint(t("Click a question to find it in the text.")))
        v.addWidget(qc)
        qc.setVisible(False)  # shown once there is a question
        return w

    def _scenarios_card(self) -> Card:
        """A call, a video, a film together, subtitles only — on top of my languages and look (DL-90)."""
        from PySide6.QtWidgets import QGridLayout

        from callsubs.gui.home_cards import SCENARIOS, Tile

        t = self.tr_
        c = Card(t("Quick setup"))
        grid = QGridLayout()
        grid.setSpacing(8)
        for i, sc in enumerate(SCENARIOS):
            tile = Tile(t(sc.title), t(sc.hint))
            tile.clicked.connect(lambda s=sc: self._apply_scenario(s))
            grid.addWidget(tile, i // 2, i % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        c.add(grid)
        c.add(self._hint(t("Your languages, look and services stay as they are; the previous settings are kept "
                           "as a profile (System → Profiles).")))
        return c

    def _apply_scenario(self, sc: Any) -> None:
        from PySide6.QtWidgets import QInputDialog

        t = self.tr_
        viewer = ""
        if sc.needs_viewer_language:
            names = [n for _c, n in LANGS]
            cur = next((i for i, (c, _n) in enumerate(LANGS) if c == (self.cfg.lanes.outgoing.dst or "es")), 0)
            name, ok = QInputDialog.getItem(self, t(sc.title), t("The viewer's language"), names, cur, False)
            if not ok:
                return
            viewer = next(c for c, n in LANGS if n == name)
        self._switch_settings(sc.apply(self.cfg, viewer))
        self.statusBar().showMessage(t("Set up: {name}", name=t(sc.title)), 6000)

    def _profiles_card(self) -> Card:
        t = self.tr_
        c = Card(t("Profiles"))
        row = QHBoxLayout()
        self.profile_combo = QComboBox()
        row.addWidget(self.profile_combo, 1)
        apply_btn = QPushButton(t("Apply"))
        apply_btn.clicked.connect(self._apply_profile)
        row.addWidget(apply_btn)
        save_btn = QPushButton(t("Save current as…"))
        save_btn.clicked.connect(self._save_profile)
        row.addWidget(save_btn)
        del_btn = QPushButton(t("Delete"))
        del_btn.clicked.connect(self._delete_profile)
        row.addWidget(del_btn)
        c.add(row)
        demo = QHBoxLayout()
        demo_label = QLabel(t("Feature demo while sharing the screen — dub:"))
        demo_label.setWordWrap(True)
        demo.addWidget(demo_label, 1)
        self.demo_dub = QComboBox()
        for value, text in (("incoming", "the computer's sound (lane 1)"), ("outgoing", "my speech (lane 2)"),
                            ("none", "nothing")):
            self.demo_dub.addItem(t(text), value)
        demo.addWidget(self.demo_dub, 1)
        demo_btn = QPushButton(t("Apply the demo"))
        demo_btn.clicked.connect(self._apply_demo)
        demo.addWidget(demo_btn)
        c.add(demo)
        c.add(self._hint(t("A profile is a full set of settings. Applying one keeps the settings in use as "
                           "«previous-settings», so you can always go back. The demo shows everything on the shared "
                           "screen (both lanes, the original, refined text, suggestions) and dubs one lane; "
                           "adjust it and save it as your own.")))
        self._fill_profiles()
        return c

    def _fill_profiles(self, select: str | None = None) -> None:
        from callsubs.gui.profiles import list_profiles

        self.profile_combo.clear()
        for name in list_profiles():
            self.profile_combo.addItem(name, name)
        if select is not None and self.profile_combo.findData(select) >= 0:
            self.profile_combo.setCurrentIndex(self.profile_combo.findData(select))

    def _switch_settings(self, new: Config) -> None:
        """Take over a whole new set of settings (a profile): save, refresh the window, restart if on."""
        from callsubs.gui.profiles import apply_profile

        if self.save_timer.isActive():
            self.save_timer.stop()
            save_config(self.cfg, self.config_path)
        applied = apply_profile(new, self.config_path)
        for name in type(applied).model_fields:  # keep the object the widgets are bound to
            setattr(self.cfg, name, getattr(applied, name))
        self._rebuild_engines()
        self._sync_all()
        self._fill_profiles()
        if self.core.running:
            self._restart()
        self.statusBar().showMessage(self.tr_("Profile applied"), 4000)

    def _apply_profile(self) -> None:
        from callsubs.gui.profiles import load_profile

        name = self.profile_combo.currentData()
        if not name:
            return
        try:
            self._switch_settings(load_profile(str(name)))
        except Exception as e:
            self.statusBar().showMessage(f"{self.tr_('Invalid value')}: {e}"[:200], 8000)

    def _save_profile(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        from callsubs.gui.profiles import clean_name, save_profile

        name, ok = QInputDialog.getText(self, self.tr_("Save current as…"), self.tr_("Name"))
        if not ok or not name.strip():
            return
        try:
            save_profile(clean_name(name), self.cfg)
        except ValueError:
            return
        self._fill_profiles(clean_name(name))
        self.statusBar().showMessage(self.tr_("Saved"), 3000)

    def _delete_profile(self) -> None:
        from callsubs.gui.profiles import delete_profile

        name = self.profile_combo.currentData()
        if name:
            delete_profile(str(name))
            self._fill_profiles()

    def _apply_demo(self) -> None:
        from callsubs.gui.profiles import demo_config

        self._switch_settings(demo_config(self.cfg, self.demo_dub.currentData()))

    def _legend(self) -> str:
        t = self.tr_
        s = self.cfg.overlay.incoming
        def item(color: str, label: str, italic: bool = False) -> str:
            text = f"<i>{label}</i>" if italic else label
            return (f"<span style='background:#202020; padding:2px 6px; color:{color}'>{text}</span>")

        return "&nbsp;&nbsp;".join((item(s.question_color, t("question")), item(s.refined_color, t("refined text")),
                                    item(s.color, t("fast text")), item(s.color, t("still changing"), True)))

    def _sources(self) -> list[tuple[Any, str]]:
        t = self.tr_
        items: list[tuple[Any, str]] = [("default", t("Default output"))]
        try:
            from callsubs.audio.devices import list_devices_sync

            devs = list_devices_sync()
            items += [(d.name, f"{t('Sound')}: {d.description}") for d in devs.sinks]
            items += [(f"app:{a.app_name}", f"{t('Only this app')}: {a.app_name}") for a in devs.apps]
        except Exception:
            pass
        return items

    def _mics(self) -> list[tuple[Any, str]]:
        items: list[tuple[Any, str]] = [("default", self.tr_("Default microphone"))]
        try:
            from callsubs.audio.devices import list_devices_sync

            items += [(d.name, d.description) for d in list_devices_sync().sources
                      if not d.name.endswith(".monitor")]
        except Exception:
            pass
        return items

    @staticmethod
    def _top(card: QWidget) -> QWidget:
        """A card for a stacked page: kept at its own height at the top instead of stretched to the tallest."""
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(card)
        lay.addStretch(1)
        return box

    def _page_look(self) -> QWidget:
        t = self.tr_
        w, v = self._page()
        gen = Card(t("Font"))
        f = self._form(gen)
        fc = QFontComboBox()
        fc.setCurrentFont(QFont(self.cfg.overlay.font_family.split(",")[0].strip()))
        fc.currentFontChanged.connect(
            lambda font: self._changed("overlay.font_family", f"{font.family()}, Noto Sans, sans-serif"))
        f.addRow(t("Font"), fc)
        v.addWidget(gen)
        from callsubs.gui.preview import SubtitlePreview

        prev_card = Card(t("Preview"))  # every change is visible here at once (DL-90)
        self.preview = SubtitlePreview(self.cfg, t)
        prev_card.add(self.preview)
        v.addWidget(prev_card)
        lanes = [("incoming", "Their speech (my language)"), ("outgoing", "My speech (their language)"),
                 ("assist", "Reply suggestions")]
        sel = Segmented([(ln, t(title), "") for ln, title in lanes])
        sel.changed.connect(self.preview.set_lane)
        v.addWidget(sel)
        stack = QStackedWidget()
        for lane, title in lanes:
            stack.addWidget(self._top(self._lane_card(lane, title)))
        sel.changed.connect(lambda ln: stack.setCurrentIndex([x for x, _ in lanes].index(ln)))
        sel.set_value("incoming")
        v.addWidget(stack)
        v.addWidget(self._chat_card())
        v.addStretch(1)
        return w

    def _chat_card(self) -> Card:
        """Conversation panel (DL-98): a side window instead of the subtitles at the bottom."""
        t = self.tr_
        c = Card(t("Conversation panel"))
        c.add(self._hint(t("A side window like a messenger: what the other side says and what I say, all in my "
                           "language — my own words translated back, to check that I said what I meant. The "
                           "subtitles at the bottom hide while it is on; recognition, translation, dubbing and "
                           "the session log work as usual. The text is kept only in the window and is gone when "
                           "it closes.")))
        f = self._form(c)
        f.addRow(self.check("chat.enabled", "Conversation panel instead of the subtitles"))
        f.addRow(t("Translate my speech into"), self.combo(
            "chat.selfcheck_lang", [("auto", "Auto: the interface language / my language"), *LANGS]))
        f.addRow(t("Text size"), self.spin("chat.font_px", 9, 40, suffix=" px"))
        f.addRow(t("Theme"), self.combo("chat.theme", [("system", "As the system"), ("light", "Light"),
                                                        ("dark", "Dark")]))
        f.addRow(t("Background opacity"), self.spin("chat.opacity", 0.3, 1.0, 0.05, 2))
        f.addRow(t("Density"), self.combo("chat.density", [("comfortable", "Comfortable"), ("compact", "Compact")]))
        f.addRow(self.check("chat.show_originals", "Show the original under every message"))
        f.addRow(t("A new message of the same person after silence, s"), self.spin("chat.turn_gap_sec", 2, 600))
        f.addRow(self.check("chat.assist", "Reply suggestions while the panel is on"))
        c.add(self._hint(t("Linux cannot leave this window out of a screen share: it hides or moves to another "
                           "monitor with the share preset and when sharing is detected — check before sharing.")
                         if LINUX else
                         t("Left out of screen sharing; some capture apps on macOS 15+ ignore this — check "
                           "before sharing.") if sys.platform == "darwin" else
                         t("Left out of screen sharing and screenshots (Windows 10 version 2004 and newer).")))
        return c

    def _lane_card(self, lane: str, title: str, prefix: str = "overlay") -> Card:
        t = self.tr_
        p = f"{prefix}.{lane}"
        broadcast = prefix == "broadcast"
        c = Card(t(title))
        f = self._form(c)
        f.addRow(self.check(f"{p}.visible", "Show in the broadcast" if broadcast else "Visible"))
        if broadcast:
            f.addRow("", self._hint(t("Sizes are for a 1080-pixel-high picture and scale with it.")))
        f.addRow(t("Font size"), self.spin(f"{p}.font_px", 10, 120, 1, suffix=" px"))
        fam = QFontComboBox()
        fam.setEditable(False)
        fam.insertItem(0, t("Same as all lanes"))
        own = str(get_path(self.cfg, f"{p}.font_family"))
        if own:
            fam.setCurrentFont(QFont(own.split(",")[0].strip()))
        else:
            fam.setCurrentIndex(0)
        fam.currentIndexChanged.connect(lambda i, box=fam, pp=p: self._changed(
            f"{pp}.font_family", "" if i == 0 else box.currentFont().family()))
        f.addRow(t("Font"), fam)
        f.addRow(self.check(f"{p}.bold", "Bold text"))
        colors = QHBoxLayout()
        colors.addWidget(self.color(f"{p}.color"))
        if lane != "assist":
            colors.addSpacing(10)
            colors.addWidget(QLabel(t("Refined text colour")))
            colors.addWidget(self.color(f"{p}.refined_color"))
            colors.addSpacing(10)
            colors.addWidget(QLabel(t("Questions")))
            colors.addWidget(self.color(f"{p}.question_color"))
        colors.addStretch(1)
        f.addRow(t("Fast text colour"), colors)
        op = QSlider(Qt.Orientation.Horizontal)
        op.setRange(0, 100)
        self._bind_opacity(op, f"{p}.background")
        f.addRow(t("Background opacity"), op)
        bg = QHBoxLayout()
        bg.addWidget(self._bg_color_button(f"{p}.background"))
        bg.addStretch(1)
        f.addRow(t("Background"), bg)
        f.addRow(t("Rounded corners, px"), self.spin(f"{p}.corner_radius", 0, 40))
        outline = QHBoxLayout()
        outline.addWidget(self.spin(f"{p}.outline_px", 0, 8, suffix=" px"))
        outline.addWidget(self.color(f"{p}.outline_color"))
        outline.addStretch(1)
        f.addRow(t("Text outline"), outline)
        if lane != "assist":
            f.addRow(self.check(f"{p}.show_source", "Show the original under the translation"))
            f.addRow(t("How much of the original"), self.combo(f"{p}.source_scope", [
                ("sentence", "The last sentence"), ("utterance", "The current phrase"),
                ("same", "As much as the translation")]))
            f.addRow(t("Original lines"), self.spin(f"{p}.source_max_lines", 1, 6))
            src = QHBoxLayout()
            src.addWidget(self.spin(f"{p}.source_font_px", 8, 80, 1, suffix=" px"))
            src.addWidget(self.color(f"{p}.source_color"))
            src.addStretch(1)
            f.addRow(t("Original: size and colour"), src)
            f.addRow(self.check(f"{p}.stable", "Steady text: the box does not jump, new words appear on the right"))
            f.addRow(self.check(f"{p}.show_previous", "Show the previous phrase (dimmed)"))
            f.addRow(t("Previous phrase opacity"), self.spin(f"{p}.previous_opacity", 0.1, 1.0, 0.05, 2))
        f.addRow(self.check(f"{p}.label", "Language tag (EN ⟵ RU)"))
        pos = QHBoxLayout()
        if broadcast:
            pos.addWidget(self.combo(f"{p}.position", [("anchor", "At the edge"), ("free", "At a point")]))
            pos.addWidget(QLabel("X %"))
            pos.addWidget(self.spin(f"{p}.x_pct", 0, 100, 1, 1))
            pos.addWidget(QLabel("Y %"))
            pos.addWidget(self.spin(f"{p}.y_pct", 0, 100, 1, 1))
        else:
            pos.addWidget(self.combo(f"{p}.position", [("anchor", "At the edge"), ("free", "Where I dragged it")]))
            reset = QPushButton(t("Reset position"))
            reset.clicked.connect(lambda _c=False, pp=p: self._reset_position(pp))
            pos.addWidget(reset)
        f.addRow(t("Placement"), pos)
        f.addRow(t("Position"), self.combo(f"{p}.anchor", [("bottom", "Bottom"), ("top", "Top")]))
        f.addRow(t("Distance from the edge, %"), self.spin(f"{p}.margin_pct", 0, 90, 1, 0, " %"))
        f.addRow(t("Width, % of the screen"), self.spin(f"{p}.max_width_pct", 20, 100, 5, 0, " %"))
        if not broadcast:
            mons: list[tuple[Any, str]] = [("focused", "Where the mouse is"), ("primary", "Primary")]
            mons += [(scr.name(), scr.name()) for scr in QGuiApplication.screens()]
            f.addRow(t("Monitor"), self.combo(f"{p}.monitor", mons))
        f.addRow(t("Lines (phrase / sentence)"), self.spin(f"{p}.max_lines", 1, 10))
        if lane != "assist":
            f.addRow(t("Lines (turn / everything)"), self.spin(f"{p}.turn_max_lines", 1, 30))
            if not broadcast:
                f.addRow(t("A turn ends after silence, s"), self.spin(f"{p}.turn_gap_sec", 1, 600, 1, 1))
            ex = QPushButton(t("Show example"))
            ex.clicked.connect(lambda _c=False, ln=lane: self.core.send({"cmd": "preview", "lane": ln}))
            f.addRow("", ex)
        return c

    def _page_lanes(self) -> QWidget:
        t = self.tr_
        w, v = self._page()
        v.addWidget(self._hint(t("Each direction has its own languages and engines. Example: they speak English → "
                                 "I read Russian; I speak English → they read Spanish. Empty language = as on Home.")))
        langs: list[tuple[Any, str]] = [("", t("As on Home"))] + [(c, f"{n} ({c})") for c, n in LANGS]
        for lane, title, enable_path in (("incoming", "Lane 1: the computer's sound", "session.incoming_enabled"),
                                         ("outgoing", "Lane 2: my microphone or a second language",
                                          "session.outgoing_enabled")):
            c = Card(t(title))
            f = self._form(c)
            f.addRow(self.check(enable_path, "Enabled"))
            if lane == "outgoing":
                f.addRow(t("Listens to"), self.combo("lanes.outgoing.source", [
                    ("own", "My microphone (my speech for the other side)"),
                    ("incoming", "The same sound as lane 1 — subtitles in a second language")]))
            p = f"lanes.{lane}"
            src_items = [langs[0], ("auto", t("Auto-detect")), *langs[1:]]
            lr = QHBoxLayout()
            lr.addWidget(self.combo(f"{p}.src", src_items), 1)
            lr.addWidget(QLabel("→"))
            lr.addWidget(self.combo(f"{p}.dst", langs), 1)
            f.addRow(t("Speech → subtitles"), lr)
            f.addRow(t("Speech recognition"), self._engine_combo(f"{p}.asr", "asr"))
            f.addRow(t("Fast translation"), self._engine_combo(f"{p}.fast", "fast"))
            f.addRow(t("Careful pass"), self._engine_combo(f"{p}.careful", "careful"))
            if lane == "outgoing":
                c.add(self._hint(t("The microphone is opened only when lane 2 is on and listens to it. With «the "
                                   "same sound» the speech is recognised once and translated into both languages "
                                   "(e.g. a film: me in Russian, the viewer of my screen in Spanish).")))
            v.addWidget(c)
        v.addWidget(self._hint(t("Third-party services (OpenAI, OpenRouter, Ollama, DeepL, Whisper APIs …) are added "
                                 "in «Services (API)» and then appear in these lists.")))
        v.addStretch(1)
        return w

    def _page_broadcast(self) -> QWidget:
        t = self.tr_
        w, v = self._page()
        intro = Card(t("Broadcast"))
        intro.add(self._hint(t(
            "A live copy of my screen (or of one window) with the subtitles chosen below burnt in. CallSubs' own "
            "windows — my subtitles, this panel — are left out. In the call app share THIS window — «CallSubs — "
            "broadcast» — instead of the screen: the viewers see their subtitles, mine stay on my screen. "
            "All the computer's sound is translated for both: lane 1 for me, lane 2 for them («Input & output»). "
            "X11 only.")))
        f = self._form(intro)
        on = self.check("broadcast.enabled", "Broadcast window on")
        on.toggled.connect(lambda val: self.core.send({"cmd": "broadcast", "arg": "on" if val else "off"}))
        f.addRow(on)
        mons: list[tuple[Any, str]] = [("primary", "Primary")] + [(scr.name(), scr.name())
                                                                   for scr in QGuiApplication.screens()]
        f.addRow(t("Show"), self.combo("broadcast.source", [
            ("screen", "My whole screen (without CallSubs' own windows)"), ("window", "One window")],
            lambda _v: self._broadcast_rows()))
        self.bc_monitor = self.combo("broadcast.monitor", mons)
        f.addRow(t("Monitor"), self.bc_monitor)
        row = QHBoxLayout()
        self.win_combo = QComboBox()
        self.win_combo.currentIndexChanged.connect(self._pick_window)
        row.addWidget(self.win_combo, 1)
        refresh = QPushButton(t("Refresh"))
        refresh.clicked.connect(self._fill_windows)
        row.addWidget(refresh)
        self.bc_window_row = QWidget()
        self.bc_window_row.setLayout(row)
        f.addRow(t("Source window"), self.bc_window_row)
        self.bc_title = self.line("broadcast.window_title")
        f.addRow(t("Title must contain"), self.bc_title)
        self._bc_form = f
        f.addRow(t("Frames per second"), self.spin("broadcast.fps", 1, 60))
        f.addRow(t("Max width, px"), self.spin("broadcast.max_width", 320, 7680, 64))
        crop = QHBoxLayout()
        for side, label in (("left", "Left"), ("top", "Top"), ("right", "Right"), ("bottom", "Bottom")):
            crop.addWidget(QLabel(t(label)))
            crop.addWidget(self.spin(f"broadcast.crop_{side}_pct", 0, 45, 1, 1, " %"), 1)
        f.addRow(t("Crop the edges"), crop)
        f.addRow(self.check("broadcast.keep_below", "Keep the window under the others (it is still shared)"))
        intro.add(self._hint(t("Sound: share the film's sound in the call app (e.g. the «share audio» option "
                                  "of window/tab sharing, or the app's own setting). Each frame copies the "
                                  "window: 20 fps of a 2.5K window costs about 40 % of one CPU core.")))
        v.addWidget(intro)
        lanes = [("incoming", "Lane 1 in the broadcast"), ("outgoing", "Lane 2 in the broadcast")]
        sel = Segmented([(ln, t(title), "") for ln, title in lanes])
        v.addWidget(sel)
        stack = QStackedWidget()
        for lane, title in lanes:
            stack.addWidget(self._top(self._lane_card(lane, title, prefix="broadcast")))
        sel.changed.connect(lambda ln: stack.setCurrentIndex([x for x, _ in lanes].index(ln)))
        sel.set_value("outgoing")
        stack.setCurrentIndex(1)
        v.addWidget(stack)
        v.addStretch(1)
        self._fill_windows()
        self._broadcast_rows()
        return w

    def _broadcast_rows(self) -> None:
        screen = self.cfg.broadcast.source == "screen"
        self._bc_form.setRowVisible(self.bc_monitor, screen)
        self._bc_form.setRowVisible(self.bc_window_row, not screen)
        self._bc_form.setRowVisible(self.bc_title, not screen)

    def _fill_windows(self) -> None:
        from callsubs.overlay.windows import list_windows

        b = self.cfg.broadcast
        self.win_combo.blockSignals(True)
        self.win_combo.clear()
        self.win_combo.addItem(self.tr_("— choose —"), ("", ""))
        try:
            wins = list_windows()
        except Exception:
            wins = []
        for wi in sorted(wins, key=lambda x: -x.width * x.height):
            if not wi.wm_class:
                continue
            self.win_combo.addItem(f"{wi.wm_class} — {wi.title[:70]}", (wi.wm_class, wi.wid))
        idx = next((i for i in range(1, self.win_combo.count())
                    if self.win_combo.itemData(i)[1] == b.window_id), 0)
        if idx == 0 and b.window_class:
            self.win_combo.addItem(f"{b.window_class} ({self.tr_('choose the window again')})", ("", 0))
            idx = self.win_combo.count() - 1
        self.win_combo.setCurrentIndex(idx)
        self.win_combo.blockSignals(False)

    def _pick_window(self, _i: int) -> None:
        data = self.win_combo.currentData()
        if data and data[0]:
            # the exact window: the broadcast never falls back to another one (privacy, DL-53)
            self._changed("broadcast.window_class", data[0])
            self._changed("broadcast.window_id", int(data[1]))

    def _page_calibration(self) -> QWidget:
        from callsubs.gui.calibration_page import CalibrationPage

        def use(lane: str, voice: str) -> None:
            self._changed(f"dub.{lane}.engine", f"clone:{voice}")
            self._sync_all()

        return CalibrationPage(self.cfg, self.tr_, use)

    def _cable_note(self, only_missing: bool = False) -> QWidget:
        """Windows / macOS: is the virtual cable there, and where to get it (DL-94)."""
        from callsubs.audio import portio, portroute

        t = self.tr_
        try:
            b = portio.backend()
            try:
                pair = portio.virtual_pair(b.devices())
            finally:
                b.close()
        except Exception:
            pair = None
        name = "VB-Audio Virtual Cable" if sys.platform == "win32" else "BlackHole 2ch"
        url = portroute.WINDOWS_CABLE if sys.platform == "win32" else portroute.MAC_BLACKHOLE
        c = Card(t("Virtual cable"))
        c.setProperty("ok", pair is not None)
        if pair is not None:
            c.add(self._hint(t("The subtitles spoken by a voice. Lane 1: I hear the translation, the original "
                               "quieter. Lane 2: the other side hears my translated speech through a virtual cable "
                               "— choose its other end («{mic}») as the microphone in the call app. Everything is "
                               "put back when the subtitles are off, even after a crash.", mic=pair[1].name)))
            c.setVisible(not only_missing)
            return c
        if sys.platform == "darwin":
            c.add(self._hint(t("macOS needs the free {name} to hear the computer's sound: install it, then switch "
                               "the subtitles on again.", name=name)))
        else:
            c.add(self._hint(t("Dubbing needs a free virtual cable: {name}. Install it, restart the computer if "
                               "asked, then switch the subtitles on again.", name=name)))
        btn = QPushButton(t("Open the download page"))
        btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(url)))
        c.add(btn)
        return c

    def _page_dub(self) -> QWidget:
        t = self.tr_
        w, v = self._page()
        if LINUX:
            v.addWidget(self._hint(t("The subtitles spoken by a voice. Lane 1: I hear the translation in my "
                                     "headphones, the original quieter. Lane 2: the other side hears my translated "
                                     "speech through the virtual microphone «CallSubs-Microphone» (choose it in the "
                                     "call app). Everything is put back when the subtitles are off, even after a "
                                     "crash.")))
        else:
            v.addWidget(self._cable_note())
        for lane, title in (("incoming", "Lane 1 → my headphones / speakers"),
                            ("outgoing", "Lane 2 → the virtual microphone")):
            v.addWidget(self._dub_card(lane, title))
        fine = Card(t("Fine-tuning"))  # timing and the rest, below the main choices (DL-90)
        f = self._form(fine)
        f.addRow(self.check("dub.follow_pauses", "Pause where the speaker pauses (and only there)"))
        f.addRow(t("Speaker's pause in the dub, share"), self.spin("dub.pause_scale", 0, 1.5, 0.1, 1))
        f.addRow(t("Longest pause, s"), self.spin("dub.max_pause_sec", 0, 5, 0.1, 1))
        f.addRow(t("Between sentences, s"), self.spin("dub.sentence_pause_sec", 0, 1, 0.05, 2))
        f.addRow(t("Skip phrases when the speech is behind by, s"), self.spin("dub.max_lag_sec", 1, 30, 0.5, 1))
        voice = QHBoxLayout()
        voice.addWidget(self.check("dub.collect_my_voice", "Collect samples of my voice (WAV + text) to train it"), 1)
        open_btn = QPushButton(t("Open folder"))
        open_btn.clicked.connect(self._open_voice_samples)
        voice.addWidget(open_btn)
        f.addRow(voice)
        f.addRow(self._hint(t("Saved privately, never sent anywhere; the LJSpeech layout most voice trainers "
                              "read. A trained voice is then used as a plugin, a program or a voice server.")))
        v.addWidget(fine)
        v.addStretch(1)
        return w

    def _dub_card(self, lane: str, title: str) -> Card:
        from callsubs.tts.engines import piper_voices

        t = self.tr_
        p = f"dub.{lane}"
        c = Card(t(title))
        f = self._form(c)
        f.addRow(self.check(f"{p}.enabled", "Dub this lane"))
        eng = QComboBox()
        self._engine_combos.append((eng, f"{p}.engine", "tts"))
        for value, text in engine_items(self.cfg, "tts", t):
            eng.addItem(text, value)
        plugin = QLineEdit()
        plugin.setPlaceholderText("my_package.my_voice:MyVoice")

        rows: dict[str, list[Any]] = {}  # rows that only make sense for some engines (DL-90)

        def show_rows() -> None:
            cur = str(eng.currentData() or "")
            kind = "plugin" if cur == "plugin" else "command" if cur == "command" else \
                "service" if cur.startswith("provider:") else "clone" if cur.startswith("clone:") else "local"
            for key, widgets in rows.items():
                for wdg in widgets:
                    f.setRowVisible(wdg, kind in key.split("|"))
            sep_on = bool(self.cfg.dub.incoming.separate_voice) and LINUX
            if lane == "outgoing":  # lane 2 gets the separated background only with the film's sound
                sep_on = sep_on and self.cfg.mirrored("outgoing")
            for wdg in rows_sep:
                f.setRowVisible(wdg, sep_on)

        rows_sep: list[Any] = []

        def sync_engine() -> None:
            cur = str(get_path(self.cfg, f"{p}.engine"))
            key = "plugin" if cur.startswith("plugin:") else cur
            self._quiet(eng, lambda: eng.setCurrentIndex(max(0, eng.findData(key))))
            self._quiet(plugin, lambda: plugin.setText(cur[7:] if cur.startswith("plugin:") else plugin.text()))
            plugin.setEnabled(key == "plugin")
            show_rows()

        def engine_changed(_i: int) -> None:
            val = str(eng.currentData())
            if val == "plugin":
                val = f"plugin:{plugin.text().strip()}" if plugin.text().strip() else ""
            if val:
                self._changed(f"{p}.engine", val)
            plugin.setEnabled(eng.currentData() == "plugin")
            show_rows()

        eng.currentIndexChanged.connect(engine_changed)
        plugin.editingFinished.connect(lambda: engine_changed(0) if eng.currentData() == "plugin" else None)
        self._syncers.append(sync_engine)
        f.addRow(t("Engine"), eng)
        f.addRow(t("Plugin (module:Class)"), plugin)
        rows["plugin"] = [plugin]
        lang = self.cfg.lane_langs(lane)[1]  # type: ignore[arg-type]
        vrow = QHBoxLayout()
        vrow.addWidget(self.combo(f"{p}.voice", self._voice_items(lang)), 1)
        dl = QPushButton(t("Download"))
        dl.clicked.connect(lambda _c=False, pp=p, lg=lang: self._download_voice(pp, lg))
        vrow.addWidget(dl)
        hear = QPushButton(t("Hear the voice"))
        hear.setToolTip(t("Plays an example right here, the subtitles do not need to be on"))
        hear.clicked.connect(lambda _c=False, pp=p, lg=lang: self._hear_voice(pp, lg))
        vrow.addWidget(hear)
        f.addRow(t("Voice"), vrow)
        rows["local|service|plugin"] = [vrow]  # a clone or a program has its own voice
        hint = self._hint(t("For a service or a plugin: the voice id it understands. Local voices for {lang}: "
                            "{voices}", lang=lang, voices=", ".join(piper_voices(lang)) or "—"))
        f.addRow("", hint)
        rows["service|plugin"] = [hint]
        dl.setVisible(True)
        rows_buttons = (dl, hear)
        f.addRow(t("Speed"), self.spin(f"{p}.speed", 0.5, 2.0, 0.05, 2))
        f.addRow(t("Voice volume, %"), self.spin(f"{p}.volume", 0, 200, 5))
        f.addRow(t("Original sound, %"), self.spin(f"{p}.original_volume", 0, 100, 5))
        if LINUX:  # the voice filter and the separation need PipeWire (DL-75, DL-76)
            f.addRow(t("Original's voice quieter by, dB (background as is; 0 = off)"),
                     self.spin(f"{p}.original_voice_cut_db", 0, 30, 1))
        if lane == "incoming" and LINUX:
            sep = self.check(f"{p}.separate_voice",
                             "Separate the original's voice from music and noise (NVIDIA GPU, ≈2 s delay)")
            sep.toggled.connect(lambda _on: show_rows())
            f.addRow(sep)
            model = self.combo(f"{p}.separation_model", [
                ("uvr-mdxnet-9482", "Fast (30 MB)"), ("uvr-mdx-net-voc-ft", "Better quality (67 MB, 2× GPU time)")])
            f.addRow(t("Separation model"), model)
            rows_sep.append(model)
        bg = self.spin(f"{p}.background_volume", 0, 150, 5)
        f.addRow(t("Background (music, effects), %"), bg)
        rows_sep.append(bg)
        if lane == "outgoing" and LINUX:
            bg_hint = self._hint(t("When this lane sends the computer's sound and its voice is separated "
                                   "(lane 1), the other side gets this background too."))
            f.addRow("", bg_hint)
            rows_sep.append(bg_hint)
        self._syncers.append(show_rows)
        f.addRow(self.check(f"{p}.voice_per_speaker", "A different voice for each speaker (by sex, installed voices)"))
        cmd = QLineEdit()
        cmd.setPlaceholderText("piper --model /path/voice.onnx --output_file -")

        def cmd_changed() -> None:
            with contextlib.suppress(ValueError):
                self._changed(f"{p}.command", shlex.split(cmd.text()))

        cmd.editingFinished.connect(cmd_changed)
        self._syncers.append(lambda: self._quiet(cmd, lambda: cmd.setText(
            " ".join(shlex.quote(x) for x in get_path(self.cfg, f"{p}.command")))))
        f.addRow(t("Program (text on stdin, WAV on stdout)"), cmd)
        rows["command"] = [cmd]
        for b in rows_buttons:  # download / hear: the built-in voices only
            eng.currentIndexChanged.connect(
                lambda _i, b=b: b.setVisible(str(eng.currentData() or "") in ("auto", "piper", "")))
        test = QPushButton(t("Listen"))
        test.clicked.connect(lambda _c=False, ln=lane: self._dub_test(ln))
        f.addRow("", test)
        return c

    def _voice_items(self, lang: str) -> list[tuple[Any, str]]:
        """Piper voices: the lane's language first, with name, language, gender and state."""
        t = self.tr_
        items: list[tuple[Any, str]] = [("", t("Automatic for the language"))]
        cat = sorted(models.PIPER_VOICES, key=lambda v: (v["lang"] != lang.split("-")[0], v["lang"], v["voice"]))
        for v in cat:
            name = f"piper-{v['voice']}"
            loc, speaker, quality = [*v["voice"].split("-"), "", ""][:3]
            state = t("downloaded") if models.is_installed(name) else f"{v['size_mb']} MB"
            items.append((name, f"{speaker} — {loc}, {t(v['gender'])}, {quality} ({state})"))
        return items

    def _hear_voice(self, prefix: str, lang: str) -> None:
        """An example of the chosen voice through the default output, without the core."""
        import asyncio
        import threading

        from callsubs.tts.engines import PiperEngine, piper_voices

        name = str(get_path(self.cfg, f"{prefix}.voice")) or next(iter(piper_voices(lang)), "")
        if not name.startswith("piper-"):
            self.statusBar().showMessage(self.tr_("Only local voices can be heard here; use «Listen» "
                                                  "with the subtitles on"), 5000)
            return
        info = models.voice_info(name) or {}
        from callsubs.langdata import phrase

        sample = phrase("voice_sample", str(info.get("lang") or ""))
        self.statusBar().showMessage(self.tr_("Preparing the voice {name}…", name=name), 8000)

        async def play() -> None:
            if not models.is_installed(name):
                await asyncio.to_thread(models.download, "espeak-ng-data")
                await asyncio.to_thread(models.download, name)
            eng = PiperEngine(name)
            await eng.start()
            sp = await eng.synthesize(sample)
            await eng.close()
            from callsubs.audio.playback import play_pcm

            await play_pcm(sp.pcm, sp.sample_rate)

        def work() -> None:
            try:
                asyncio.run(play())
            except Exception as e:
                print(f"callsubs: voice preview failed: {e}", file=sys.stderr)

        threading.Thread(target=work, daemon=True).start()

    def _dub_test(self, lane: str) -> None:
        r = self.core.send({"cmd": "dub_test", "lane": lane})
        if r is None:
            self.statusBar().showMessage(self.tr_("Switch the subtitles on first"), 3000)
        elif not r.get("ok"):
            self.statusBar().showMessage(str(r.get("error")), 6000)

    def _download_voice(self, prefix: str, lang: str) -> None:
        import threading

        from callsubs.tts.engines import piper_voices

        name = str(get_path(self.cfg, f"{prefix}.voice")) or next(iter(piper_voices(lang)), "")
        if not name:
            return
        self.statusBar().showMessage(self.tr_("Downloading {name}…", name=name), 60000)

        def work() -> None:
            with contextlib.suppress(Exception):
                models.download("espeak-ng-data")
                models.download(name)

        threading.Thread(target=work, daemon=True).start()

    def _open_voice_samples(self) -> None:
        from callsubs.voice_samples import samples_dir

        d = samples_dir(self.cfg.lane_langs("outgoing")[0]).parent
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def _page_providers(self) -> QWidget:
        self.providers_page = ProvidersPage(self.cfg, self.tr_, lambda: self.save_timer.start(350),
                                            self._rebuild_engines)
        return self.providers_page

    def _page_visibility(self) -> QWidget:
        from PySide6.QtWidgets import QGridLayout

        t = self.tr_
        w, v = self._page()
        c = Card(t("Visibility"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(10)
        last = "In the broadcast window" if LINUX else "In screen sharing"
        for col, head in enumerate(("", "For me", "While sharing the screen", last)):
            grid.addWidget(QLabel(f"<b>{t(head)}</b>" if head else ""), 0, col)
        share_lane: list[tuple[Any, str]] = [("auto", "Automatic (another monitor or hide)"), ("hide", "Hide"),
                                             ("keep", "Keep")]
        share_lane += [(f"move:{scr.name()}", f"{t('Move to')} {scr.name()}") for scr in QGuiApplication.screens()]
        keep_hide: list[tuple[Any, str]] = [("hide", "Hide"), ("keep", "Keep")]
        rows: list[tuple[str, QWidget, QWidget, QWidget | None]] = [
            ("Lane 1 subtitles", self.check("overlay.incoming.visible", "Show"),
             self.combo("share_mode.incoming", share_lane),
             self.check("broadcast.incoming.visible" if LINUX else "overlay.incoming.in_screen_share", "Show")),
            ("Lane 2 subtitles", self.check("overlay.outgoing.visible", "Show"),
             self.combo("share_mode.outgoing", share_lane),
             self.check("broadcast.outgoing.visible" if LINUX else "overlay.outgoing.in_screen_share", "Show")),
            ("Reply suggestions", self.check("overlay.assist.visible", "Show"),
             self.combo("share_mode.assist", keep_hide), None),
            ("Start-up progress", self.check("ui.startup_notice", "Show"), self.combo("share_mode.notice", keep_hide),
             None),
            ("This window", self.check("ui.show_in_taskbar", "In the taskbar / dock"),
             self.combo("share_mode.panel", keep_hide), None),
            ("Tray icon", self.check("ui.show_tray", "Show"), self.combo("share_mode.tray", keep_hide), None),
        ]
        for r, (label, mine, share, bc) in enumerate(rows, start=1):
            grid.addWidget(QLabel(t(label)), r, 0)
            grid.addWidget(mine, r, 1)
            grid.addWidget(share, r, 2)
            grid.addWidget(bc if bc is not None else QLabel("—"), r, 3)
        grid.setColumnStretch(2, 1)
        c.add(grid)
        c.add(self.check("ui.hide_all_hides_app", "«Hide everything» also hides this window and the tray icon"))
        c.add(self._hint(t("Screen sharing is detected automatically (section «Sharing & keys») or switched by the "
                           "«Screen sharing» button / Ctrl+Alt+S. A hidden window comes back from the menu icon "
                           "or the tray.")))
        c.add(self._hint(t("The broadcast window is shared as a window: what is on my screen does not get into it "
                           "(section «Broadcast»).") if LINUX else
                         t("Windows and macOS leave the subtitle windows out of screen sharing and screenshots. Tick "
                           "a lane to show it in the shared picture — for example the viewer's language when "
                           "watching together.")))
        v.addWidget(c)
        v.addStretch(1)
        return w

    def _page_translation(self) -> QWidget:
        t = self.tr_
        w, v = self._page()
        c = Card(t("Fast translation"))
        f = self._form(c)
        engines: list[tuple[Any, str]] = [
            ("local", "Local (Hy-MT2) — fast, free, private"), ("none", "None — subtitles only"),
            ("hybrid", "Hybrid: local + Claude for finals"), ("claude-cli", "Claude session (claude CLI)"),
            ("claude-api", "Claude API (key)"), ("auto", "Auto")]
        f.addRow(t("Engine"), self.combo("mt.backend", engines,
                                         lambda val: setattr(self, "_last_backend", val) if val != "none" else None))
        local = [(n, n) for n in models.REGISTRY if n.startswith(("hy-mt2", "translategemma"))]
        f.addRow(t("Local model"), self.combo("mt.local.model", local))
        f.addRow(self.check("mt.translate_outgoing_partials", "Translate my partial speech"))
        v.addWidget(c)
        more_mt = Card(t("More settings"), collapsible=True)  # technical knobs, folded (DL-90)
        f = self._form(more_mt)
        f.addRow(t("Update partial translations every, ms (GPU)"), self.spin("mt.debounce_ms_local_gpu", 0, 2000, 10))
        f.addRow(t("Context: previous phrases"), self.spin("mt.context_turns", 0, 10))
        f.addRow(t("Wait before refining the newest sentence, s"), self.spin("mt.refine.settle_sec", 0, 30, 0.5, 1))
        f.addRow(t("Max block size, characters"), self.spin("mt.refine.max_chars", 50, 4000, 50))
        f.addRow(t("Context: earlier refined blocks"), self.spin("mt.refine.context_blocks", 0, 10))
        f.addRow(t("Same voice if similarity ≥"), self.spin("speakers.threshold", 0.3, 0.95, 0.01, 2))
        f.addRow(t("A new voice needs at least, s"), self.spin("speakers.min_new_sec", 0.5, 10, 0.5, 1))
        more_mt.add(self._hint(t("Lower the similarity if one person gets several colours; raise it if different "
                                 "people share one.")))
        r = Card(t("Careful pass"))
        f = self._form(r)
        f.addRow(self.check("mt.refine.enabled", "Re-translate finished sentences carefully and replace them"))
        f.addRow(t("Engine"), self.combo("mt.refine.backend", [
            ("auto", "Auto"), ("local", "Same local model with more context"),
            ("assist", "Suggestion model (Qwen3-4B) as editor"), ("claude-cli", "Claude session (subscription)"),
            ("claude-api", "Claude API (key)")]))
        f.addRow(self.check("mt.refine.questions",
                            "Find questions (words, «?», intonation): fix the sign and colour them"))
        f.addRow(self.check("mt.refine.questions_fast", "Also on the instant translation, right away"))
        r.add(self._hint(t("Works in the Phrase, Turn and Everything modes.")))
        legend = QLabel()
        legend.setTextFormat(Qt.TextFormat.RichText)
        self._syncers.append(lambda: legend.setText(self._legend()))
        r.add(legend)
        v.addWidget(r)
        r = Card(t("Who is speaking"))
        f = self._form(r)
        f.addRow(self.check("speakers.enabled", "Tell voices apart and give each its own colour"))
        f.addRow(self.check("speakers.incoming", "In what I hear"))
        f.addRow(self.check("speakers.outgoing", "At my microphone"))
        f.addRow(t("Show"), self.combo("speakers.style", [("tag", "A coloured marker where the speaker changes"),
                                                          ("text", "Colour the whole text")]))
        f.addRow(self.check("speakers.show_names", "Show names in the subtitles"))
        r.add(self._hint(t("To name a speaker, click their name (“Voice N”) in the session text.")))
        v.addWidget(r)
        v.addWidget(more_mt)
        v.addStretch(1)
        return w

    def _page_asr(self) -> QWidget:
        t = self.tr_
        w, v = self._page()
        c = Card(t("Recognition"))
        f = self._form(c)
        f.addRow(t("Device"), self.combo("asr.device", [("auto", "Automatic"), ("cuda", "NVIDIA GPU (CUDA)"),
                                                        ("cpu", "CPU")]))
        f.addRow(t("Recognition step on the GPU, ms"), self.combo("asr.gpu_chunk_ms", [
            (80, "80"), (160, "160"), (320, "320")]))
        f.addRow("", self._hint(t("smaller = earlier words, more load")))
        v.addWidget(c)
        more = Card(t("More settings"), collapsible=True)  # voice detection knobs, folded (DL-90)
        f = self._form(more)
        f.addRow(t("Voice detection sensitivity"), self.spin("vad.threshold", 0.05, 0.95, 0.05, 2))
        f.addRow("", self._hint(t("higher = only clear speech counts (fewer false starts in noise)")))
        f.addRow(t("Pause that ends a phrase, ms"), self.spin("vad.pause_ms", 100, 5000, 50))
        f.addRow(t("Pause after a finished sentence, ms"), self.spin("vad.sentence_pause_ms", 100, 5000, 50))
        f.addRow(t("Longest phrase, s"), self.spin("segment.max_utt_sec", 2, 60, 1, 1))
        v.addWidget(more)
        v.addStretch(1)
        return w

    def _page_mic(self) -> QWidget:
        t = self.tr_
        w, v = self._page()
        c = Card(t("My speech"))
        f = self._form(c)
        f.addRow(self.check("session.outgoing_enabled", "Translate my speech for the other side"))
        f.addRow("", self._hint(t("While this is off the microphone is not opened at all: nothing is recorded "
                                  "or analysed.")))
        f.addRow(t("Microphone"), self.combo("audio.mic", self._mics()))
        f.addRow(self.check("audio.bleed_filter", "Hide my lane when it hears the other side (echo filter)"))
        f.addRow(t("Mic gate while they speak, dBFS"), self.spin("audio.mic_gate_dbfs", -90, 0, 1, 1))
        v.addWidget(c)
        v.addStretch(1)
        return w

    def _page_assist(self) -> QWidget:
        t = self.tr_
        w, v = self._page()
        c = Card(t("Suggestions"))
        f = self._form(c)
        f.addRow(self.check("assist.enabled", "Suggest short replies (local model, visible only to me)"))
        f.addRow(t("Suggestion language"), self.combo("assist.language", [("mine", "Mine"), ("their", "Theirs")]))
        f.addRow(t("Show for, s"), self.spin("assist.show_sec", 3, 600, 1, 1))
        f.addRow(self.check("assist.only_questions", "Only when they ask me a question (and then answer it)"))
        v.addWidget(c)
        v.addStretch(1)
        return w

    def _page_share(self) -> QWidget:
        t = self.tr_
        w, v = self._page()
        c = Card(t("Sharing & keys"))
        f = self._form(c)
        if LINUX:
            f.addRow(self.check("share_mode.auto_detect", "Detect screen sharing automatically"))
            f.addRow(t("While sharing"), self.combo("share_mode.auto_action", [("share", "Apply the sharing preset"),
                                                                                ("hide_all", "Hide everything")]))
        else:
            f.addRow(self._hint(t("Windows and macOS leave the subtitle windows out of screen sharing and "
                                  "screenshots. Tick a lane to show it in the shared picture — for example the "
                                  "viewer's language when watching together.")))
        v.addWidget(c)
        k = Card(t("Hotkeys"))
        f = self._form(k)
        for key, label in HOTKEY_LABELS.items():
            f.addRow(t(label), self._hotkey(key))
        k.add(self._hint(t("Click a field and press the keys. Hotkeys apply after a restart.")))
        v.addWidget(k)
        v.addStretch(1)
        return w

    def _ask_about_error(self) -> None:
        self.console.input.setText(self.tr_("The subtitles do not start. The panel says: {error}. What is wrong "
                                            "and how do I fix it?", error=self.core.error or "—"))
        self.console.send()

    def _page_log(self) -> QWidget:
        t = self.tr_
        w, v = self._page()
        c = Card(t("Session log"))
        f = self._form(c)
        f.addRow(self.check("session.save_transcript", "Save the text (recognised, fast and refined translation, "
                                                       "timings)"))
        f.addRow(self.check("session.save_audio", "Save the sound of the other side"))
        f.addRow(t("Keep sessions, days (0 = forever)"), self.spin("session.keep_days", 0, 3650))
        c.add(self._hint(t("Stays on this computer. Nothing is written unless enabled here.")))
        row = QHBoxLayout()
        b1 = QPushButton(t("Open sessions folder"))
        b1.clicked.connect(self._open_sessions)
        b2 = QPushButton(t("Open the app log"))
        b2.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(core_log_path()))))
        row.addWidget(b1)
        row.addWidget(b2)
        row.addStretch(1)
        c.add(row)
        self.session_label = self._hint("")
        c.add(self.session_label)
        v.addWidget(c)
        e = Card(t("Export a session"))  # subtitles or a transcript (DL-87)
        ef = self._form(e)
        self.export_session = QComboBox()
        refresh = QPushButton()
        refresh.setIcon(refresh_icon())
        refresh.setToolTip(t("Refresh the list"))
        refresh.clicked.connect(self._fill_sessions)
        srow = QHBoxLayout()
        srow.addWidget(self.export_session, 1)
        srow.addWidget(refresh)
        ef.addRow(t("Session"), srow)
        self.export_format = QComboBox()
        for code, label in (("srt", "Subtitles (.srt)"), ("vtt", "Subtitles (.vtt)"),
                            ("txt", "Transcript (.txt)"), ("md", "Transcript with questions (.md)")):
            self.export_format.addItem(t(label), code)
        ef.addRow(t("Format"), self.export_format)
        self.export_text = QComboBox()
        for code, label in (("", "Default (subtitles: translation; transcript: both)"),
                            ("translation", "Translation"), ("original", "Original"), ("both", "Both")):
            self.export_text.addItem(t(label), code)
        ef.addRow(t("Text"), self.export_text)
        go = QPushButton(t("Export…"))
        go.clicked.connect(self._export_session)
        e.add(go)
        e.add(self._hint(t("Only sessions saved with “Save the text” can be exported; the file goes where you "
                           "choose.")))
        v.addWidget(e)
        self._fill_sessions()
        v.addStretch(1)
        return w

    def _fill_sessions(self) -> None:
        from callsubs.export import sessions

        self.export_session.clear()
        for path in sessions()[:200]:
            n = path.name
            label = f"{n[:4]}-{n[4:6]}-{n[6:8]} {n[9:11]}:{n[11:13]}:{n[13:15]}" if len(n) == 15 else n
            self.export_session.addItem(label, str(path))

    def _export_session(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        from callsubs.export import export

        t = self.tr_
        path = self.export_session.currentData()
        if not path:
            self.statusBar().showMessage(t("No saved sessions yet"), 5000)
            return
        fmt = str(self.export_format.currentData())
        default = str(Path.home() / f"callsubs-{Path(path).name}.{fmt}")
        out, _ = QFileDialog.getSaveFileName(self, t("Export a session"), default)
        if not out:
            return
        try:
            body = export(Path(path), fmt, ("incoming",), self.export_text.currentData() or None)
            Path(out).write_text(body, encoding="utf-8")
        except (OSError, ValueError) as err:
            self.statusBar().showMessage(f"{t('Error')}: {err}"[:200], 8000)
            return
        self.statusBar().showMessage(t("Saved") + f": {out}", 6000)

    def _page_system(self) -> QWidget:
        t = self.tr_
        w, v = self._page()
        v.addWidget(self._hardware_card())
        v.addWidget(self._profiles_card())
        c = Card(t("System"))
        f = self._form(c)
        f.addRow(t("Keep models loaded after switching off, min"), self.spin("ui.keep_warm_min", 0, 600, 1, 1))
        f.addRow(self.check("ui.startup_notice", "Show start-up progress on screen"))
        f.addRow(self.check("ui.close_to_tray", "Closing the window keeps subtitles running (tray icon)"))
        f.addRow(t("Interface language"), self._language_combo())
        doc = QPushButton(t("Check the system"))
        doc.clicked.connect(self._doctor)
        f.addRow("", doc)
        v.addWidget(c)
        v.addStretch(1)
        return w

    # ================================================================== actions

    def _hardware_card(self) -> Card:
        from callsubs import hardware as hwm

        t = self.tr_
        c = Card(t("This computer"))
        hw = hwm.detect()
        tier = hwm.tier(hw)
        gpu = f"{hw.nvidia} ({hw.vram_mb // 1024} GB)" if hw.nvidia else (", ".join(
            d for d in hw.vulkan if "llvmpipe" not in d.lower()) or t("no GPU"))
        for text in (f"{t('CPU cores')}: {hw.cores} · {t('memory')}: {hw.ram_gb:.0f} GB · GPU: {gpu}",
                     f"<b>{t('Level')}: {t(tier)}</b> — {t(hwm.TIER_NOTES[tier])}"):
            lab = QLabel(text)
            lab.setWordWrap(True)
            c.add(lab)
        row = QHBoxLayout()
        btn = QPushButton(t("Apply the recommended settings"))

        def apply() -> None:
            changed = hwm.apply(self.cfg, hwm.recommend(tier))
            self._sync_all()
            self.save_timer.start(100)
            self.statusBar().showMessage(t("Changed") + ": " + (", ".join(changed) or "—"), 8000)

        btn.clicked.connect(apply)
        row.addWidget(btn)
        row.addStretch(1)
        c.add(row)
        c.add(self._hint(t("Recognition, translation models, the careful pass, suggestions and the broadcast picture "
                           "are set for what this computer can do; languages, look and services stay as they are. "
                           "On a stronger machine the same app uses bigger models (docs/SCALING.md).")))
        return c

    def _swap_langs(self) -> None:
        their, mine = self.cfg.session.their, self.cfg.session.mine
        if their == "auto":
            their = self.cfg.session.their_default
        with contextlib.suppress(ValidationError):
            self.cfg.session.their, self.cfg.session.mine = mine, their
        self._sync_all()
        self.save_timer.start(350)

    def _set_mode(self, mode: str) -> None:
        self._changed("mt.backend", "none" if mode == "none" else self._last_backend)
        self._sync_all()

    def _set_scope(self, scope: str) -> None:
        self._changed("overlay.incoming.scope", scope)
        self.core.send({"cmd": "scope", "arg": scope, "lane": "incoming"})
        self.scope_hint.setText(self.tr_(SCOPE_TEXT[scope][1]))

    def _save_now(self) -> None:
        save_config(self.cfg, self.config_path)
        self.statusBar().showMessage(self.tr_("Saved"), 1500)
        if self.core.running:
            r = self.core.send({"cmd": "reload"}, 2.0)
            if r is not None and r.get("ok"):
                self.restart_needed = sorted(set(self.restart_needed) | set(r.get("restart_needed") or []))
        self._show_banner()
        self.scope_hint.setText(self.tr_(SCOPE_TEXT[self.cfg.overlay.incoming.scope][1]))

    def _show_banner(self) -> None:
        if self.restart_needed and self.core.running:
            self.banner_text.setText(self.tr_("Settings saved. Some changes need a restart of the subtitles:")
                                     + " " + ", ".join(self.restart_needed))
            self.banner_wrap.show()
        else:
            self.banner_wrap.hide()

    def _restart(self) -> None:
        self.restart_needed = []
        self._show_banner()
        self._hist.clear()
        self._hist_out.clear()
        self._hist_ver = 0
        self.core.restart()
        self.poll()

    def _on_switch(self, on: bool) -> None:
        if on and self.setup_card.needs():
            # models are missing: download them first (with the user's consent), then switch on (DL-90)
            self._quiet(self.switch, lambda: self.switch.setChecked(False))
            from callsubs import prepare

            needs = self.setup_card.needs()
            box = QMessageBox(self)
            box.setWindowTitle(self.tr_("Get ready for the first start"))
            box.setText(self.tr_("CallSubs needs to download {size} once before it can start. Download now? The "
                                 "subtitles switch on by themselves when it is done.",
                                 size=prepare.size_text(prepare.total_mb(needs))))
            box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if box.exec() == QMessageBox.StandardButton.Yes:
                self.go(0)
                self.setup_card.start(after=lambda: self.switch.setChecked(True))
            return
        if on:
            self.restart_needed = []
            self._hist.clear()
            self._hist_out.clear()
            self._hist_ver = 0
            if self.save_timer.isActive():
                self.save_timer.stop()
                self._save_now()
            self.core.switch_on()
        else:
            self.core.switch_off(self.cfg.ui.keep_warm_min)
        self.poll()

    def _open_sessions(self) -> None:
        from callsubs.sessionlog import sessions_dir

        d = sessions_dir()
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def _doctor(self) -> None:
        from PySide6.QtCore import QProcess

        dlg = QDialog(self)
        dlg.setWindowTitle(self.tr_("Check the system"))
        dlg.resize(760, 520)
        lay = QVBoxLayout(dlg)
        out = QPlainTextEdit()
        out.setReadOnly(True)
        out.setFont(QFont("monospace"))
        lay.addWidget(out)
        close = QPushButton(self.tr_("Close"))
        close.clicked.connect(dlg.accept)
        lay.addWidget(close)
        p = QProcess(dlg)
        p.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        p.readyReadStandardOutput.connect(lambda: out.appendPlainText(
            bytes(p.readAllStandardOutput().data()).decode(errors="replace").rstrip()))
        from callsubs.proc import module_argv

        argv = module_argv("callsubs", "doctor")
        p.start(argv[0], argv[1:])
        dlg.exec()
        if p.state() != QProcess.ProcessState.NotRunning:
            p.kill()

    # ================================================================== polling / state

    def first_poll(self) -> None:
        self.poll()

    def poll(self) -> None:
        st = self.core.poll(self.cfg.ui.keep_warm_min)
        state = self.core.state
        self.switch.set_quiet(self.core.switch_checked)
        live = state in ("on", "paused")  # these act on running subtitles only (DL-91)
        for btn in (self.move_btn, self.share_btn, self.hide_btn):
            btn.setEnabled(live)
            btn.setToolTip(btn.property("tip") if live else self.tr_("Switch the subtitles on first"))
        self.switch.busy = state in ("starting", "stopping")
        self.switch.update()
        self.poll_timer.setInterval(400 if state in ("starting", "stopping") else 1000)
        t = self.tr_
        color = STATE_COLORS.get(state, MUTED)
        parts = [f"{dot(color, 9)}&nbsp;<span style='color:{color}; font-weight:600'>{t(STATE_TEXT.get(state, state))}"
                 "</span>"]
        from callsubs.gui.home_cards import summary
        from callsubs.langdata import native_name

        self.summary_label.setText(
            (f"<span style='color:{MUTED}'>{t('Switch the subtitles on at the top left. Then:')}</span><br>"
             if state == "off" else "") + html.escape(summary(self.cfg, t, native_name)))
        if st is not None:
            langs = st.get("langs") or {}
            arrows = [f"{a.upper()} → {b.upper()}" for a, b in langs.values()] if langs else \
                [f"{self.cfg.session.their.upper()} → {self.cfg.session.mine.upper()}"]
            parts.append(" · ".join(arrows))
            if st.get("translator"):
                parts.append(t(TRANSLATOR_TEXT.get(str(st["translator"]), str(st["translator"]))))
            up = st.get("startup") or {}
            if state == "starting" and up.get("elapsed_ms") is not None:
                parts.append(f"{up['elapsed_ms'] / 1000:.1f} s")
            warns = list(up.get("warnings") or []) + ([t(self.core.warning)] if self.core.warning else [])
            self.steps.set_steps(list(up.get("steps") or []), warns)
            lv = (st.get("levels") or {}).get("incoming")
            sp = bool((st.get("speaking") or {}).get("incoming"))
            if lv is not None:
                self.meter.set_level(float(lv), sp)
                self.speech_label.setText(t("speech") if sp else t("silence"))
            self.hide_btn.setChecked(bool(st.get("hidden_all")))
            self.share_btn.setChecked(bool(st.get("share_mode")))
            self.move_btn.setChecked(bool(st.get("move_mode")))
            self.bc_btn.setChecked(bool(st.get("broadcast")))
            if st.get("broadcast_lost") and not getattr(self, "_lost_shown", False):
                self._lost_shown = True
                self.statusBar().showMessage(t("The broadcast source window was closed: choose it again "
                                               "in «Broadcast»"), 10000)
                self._fill_windows()
            elif not st.get("broadcast_lost"):
                self._lost_shown = False
            ver = int(st.get("placement_ver") or 0)
            if ver != self._placement_ver:
                self._placement_ver = ver
                self._reload_positions()
            self.chat_btn.setChecked(bool(st.get("chat")))
            cver = int(st.get("chat_ver") or 0)
            if cver != getattr(self, "_chat_ver", 0):
                self._chat_ver = cver
                self._reload_chat()
            if st.get("session_log"):
                self.session_label.setText(str(st["session_log"]))
            if state in ("on", "paused"):
                self._poll_history()
        else:
            self.meter.set_level(-120, False)
            self.speech_label.setText("")
        if st is None:
            self.bc_btn.setChecked(self.cfg.broadcast.enabled)
            self.chat_btn.setChecked(self.cfg.chat.enabled)
            self.share_btn.setChecked(False)
            self.move_btn.setChecked(False)
        self._apply_app_visibility(st)
        self.state_label.setText(" &nbsp;·&nbsp; ".join(parts))
        self.error_label.setVisible(state == "error")
        self.error_label.setText(self.core.error)
        self.fix_btn.setVisible(state == "error")
        self._show_banner()
        self._update_tray(state)

    def _reload_positions(self) -> None:
        """A subtitle window was dragged: core saved its position, take it over (other edits stay)."""
        try:
            disk = load_config(self.config_path)
        except Exception:
            return
        for lane in ("incoming", "outgoing", "assist"):
            src, dst = getattr(disk.overlay, lane), getattr(self.cfg.overlay, lane)
            for k in ("position", "x_pct", "y_pct", "monitor"):
                setattr(dst, k, getattr(src, k))
        self._sync_all()

    def _apply_app_visibility(self, st: dict[str, Any] | None) -> None:
        """Hide this window / the tray icon while sharing or with «hide everything» (if configured)."""
        ui, sm = self.cfg.ui, self.cfg.share_mode
        sharing = bool(st and st.get("share_mode"))
        hidden_all = bool(st and st.get("hidden_all")) and ui.hide_all_hides_app
        hide_panel = hidden_all or (sharing and sm.panel == "hide")
        if hide_panel and self.isVisible():
            self._auto_hidden = True
            self.hide()
        elif not hide_panel and self._auto_hidden:
            self._auto_hidden = False
            self.show()
        if self.tray is not None:
            want = ui.show_tray and not hidden_all and not (sharing and sm.tray == "hide")
            if want != self.tray.isVisible():
                self.tray.setVisible(want)
        self._apply_taskbar()

    def _apply_taskbar(self) -> None:
        want_skip = not self.cfg.ui.show_in_taskbar
        if getattr(self, "_skip", None) == want_skip or not self.isVisible():
            return
        self._skip = want_skip
        if QGuiApplication.platformName() == "xcb":
            from callsubs.gui.x11 import set_skip_taskbar

            set_skip_taskbar(int(self.winId()), want_skip)

    def _poll_history(self) -> None:
        since = self._hist_ver
        h = self.core.send({"cmd": "history", "lane": "incoming", "since": since}, 0.5)
        if h is None or not h.get("ok"):
            return
        changed = bool(h.get("items")) or h.get("open") != self._hist_open
        if self.cfg.lane_enabled("outgoing") and not self.cfg.mirrored("outgoing"):
            # my side of the conversation too (DL-90): the session text reads as a dialogue
            ho = self.core.send({"cmd": "history", "lane": "outgoing", "since": since}, 0.5)
            for it in (ho or {}).get("items") or []:
                self._hist_out[int(it["n"])] = it
                changed = True
        for it in h.get("items") or []:
            self._hist[int(it["n"])] = it
        self._hist_ver = int(h.get("ver") or self._hist_ver)
        self._hist_open = h.get("open")
        names = {str(k): str(v) for k, v in (h.get("names") or {}).items()}
        if names != self._speaker_names:
            self._speaker_names, changed = names, True
        if changed:
            self._render_history()

    def _rename_speaker(self, url: Any) -> None:
        """A click on "Voice N" in the session text: name that speaker for this session (DL-73)."""
        from PySide6.QtWidgets import QInputDialog

        s = url.toString()
        if not s.startswith("speaker:"):
            return
        n = s.split(":", 1)[1]
        if not n.isdigit():
            return
        t = self.tr_
        name, ok = QInputDialog.getText(self, t("Who is speaking"), t("Name of voice {n} (empty: the number)", n=n),
                                        text=self._speaker_names.get(n, ""))
        if ok:
            self.core.send({"cmd": "speaker_name", "lane": "incoming", "speaker": int(n), "name": name}, 1.0)
            self._poll_history()

    def _copy_transcript(self) -> None:
        QApplication.clipboard().setText(self.transcript.toPlainText())
        self.statusBar().showMessage(self.tr_("Copied"), 3000)

    def _esc(self, text: str) -> str:
        """Escaped for the session text, with what the find box looks for highlighted."""
        q = self.find_box.text().strip() if hasattr(self, "find_box") else ""
        if not q:
            return html.escape(text)
        out, pos, low, ql = "", 0, text.lower(), q.lower()
        while (i := low.find(ql, pos)) >= 0:
            out += html.escape(text[pos:i]) + ("<span style='background:#806600; color:#FFFFFF'>"
                                               f"{html.escape(text[i:i + len(q)])}</span>")
            pos = i + len(q)
            self._found += 1
        return out + html.escape(text[pos:])

    def _page_index(self, name: str) -> int:
        """The page built by ``_page_<name>``."""
        order = [b.__name__ for b in self._page_builders]
        return order.index(f"_page_{name}") if f"_page_{name}" in order else 0

    def _render_history(self) -> None:
        self._found = 0
        from callsubs.speakers import split_by_turns

        s = self.cfg.overlay.incoming
        pal = self.cfg.speakers.palette or ["#FFFFFF"]
        rows = []
        asked: list[tuple[int, str]] = []
        last_speaker = None
        mine = self.cfg.overlay.outgoing
        seq = [("in", n, self._hist[n]) for n in sorted(self._hist)[-400:]] + \
            [("out", n, self._hist_out[n]) for n in sorted(self._hist_out)[-200:]]
        if self._hist_out:
            seq.sort(key=lambda x: float(x[2].get("at") or 0))
        for side, n, it in seq:
            if it.get("refined") == "":
                continue  # merged into the previous refined block
            if side == "out":  # my phrase: what I said and what they read
                said = str(it.get("refined") if it.get("refined") is not None else (it.get("fast") or ""))
                rows.append(f"<div style='margin:4px 0 8px 28px'><span style='color:{MUTED}; font-size:11px'>"
                            f"{html.escape(self.tr_('Me'))}</span><br><span style='color:{mine.color}'>"
                            f"{self._esc(said)}</span><div style='color:#9AA0A6; font-size:11px'>"
                            f"{self._esc(it.get('src') or '')}</div></div>")
                last_speaker = None  # their next phrase gets its speaker heading again
                continue
            spk = it.get("speaker")
            refined = it.get("refined")
            raw = refined if refined is not None else (it.get("fast") or it.get("src") or "")
            color = s.refined_color if refined is not None else s.color
            asks = sorted((int(x[0]), int(x[1])) for x in (it.get("questions") or []))
            asked += [(n, raw[a:b].strip()) for a, b in asks if raw[a:b].strip()]
            turns = [(float(x[0]), int(x[1])) for x in (it.get("turns") or [])]
            chunks = split_by_turns(raw, turns, spk) if turns and self.cfg.speakers.enabled \
                else [(0, raw, spk)]
            body = ""
            for k, (off, chunk, who) in enumerate(chunks):
                if self.cfg.speakers.enabled and isinstance(who, int) and who != last_speaker:
                    label = self._speaker_names.get(str(who)) or f"{self.tr_('Voice')} {who}"
                    c = pal[(who - 1) % len(pal)]
                    head = (f"<div style='font-size:11px; margin-top:6px'>{dot(c, 8)}&nbsp;<a href='speaker:{who}' "
                            f"style='color:{c}; text-decoration:none'>{html.escape(label)}</a></div>")
                    if k == 0:
                        rows.append(head)
                    else:
                        body += f"</span>{head}<span style='color:{color}'>"
                    last_speaker = who
                elif k:
                    body += " "
                pos = 0
                for a, b in asks:
                    a, b = max(a - off, 0), min(b - off, len(chunk))
                    if b <= a or a < pos:
                        continue
                    body += self._esc(chunk[pos:a]) + \
                        f"<span style='color:{s.question_color}'>{self._esc(chunk[a:b])}</span>"
                    pos = b
                body += self._esc(chunk[pos:])
            src = html.escape(it.get("src") or "")
            src_html = f"<div style='color:#9AA0A6; font-size:11px'>{src}</div>" \
                if src and src != html.escape(raw) and self.cfg.mt.backend != "none" else ""
            anchor = f"<a name='h{n}'></a>" if asks else ""
            rows.append(f"<div style='margin:2px 0 8px 0'>{anchor}<span style='color:{color}'>{body}</span>"
                        f"{src_html}</div>")
        op = self._hist_open
        if op and (op.get("text") or op.get("src")):
            rows.append(f"<div><i style='color:{s.color}'>{html.escape(op.get('text') or op.get('src') or '')}"
                        "</i></div>")
        bar = self.transcript.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 8
        self.transcript.setHtml("".join(rows) or (  # an empty state that says what will be here (DL-90)
            f"<p style='color:#9AA0A6; margin-top:40px' align='center'>"
            f"{html.escape(self.tr_('The conversation appears here as soon as the subtitles are on.'))}</p>"))
        query = self.find_box.text().strip()
        self.find_count.setText(self.tr_("{n} found", n=self._found) if query else "")
        if query and self._found:
            self.transcript.find(query)  # the first match in view
        elif at_end:
            bar.setValue(bar.maximum())
        shown = [(self.questions.item(i).data(Qt.ItemDataRole.UserRole), self.questions.item(i).text())
                 for i in range(self.questions.count())]
        want = [(f"h{n}", q) for n, q in reversed(asked[-50:])]
        self.questions_card.setVisible(bool(want))
        if shown != want:
            self.questions.clear()
            for anchor_name, q in want:
                item = QListWidgetItem(q)
                item.setData(Qt.ItemDataRole.UserRole, anchor_name)
                self.questions.addItem(item)

    # ================================================================== tray / window

    def _build_tray(self) -> None:
        self.tray: QSystemTrayIcon | None = None
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        t = self.tr_
        tray = QSystemTrayIcon(tray_icon(MUTED), self)
        menu = QMenu()
        self.tray_toggle = QAction(t("Subtitles"), menu)
        self.tray_toggle.setCheckable(True)
        self.tray_toggle.triggered.connect(lambda on: self.switch.click() if on != self.switch.isChecked() else None)
        menu.addAction(self.tray_toggle)
        hide = QAction(t("Hide everything"), menu)
        hide.triggered.connect(lambda: self.hide_btn.click())
        menu.addAction(hide)
        share = QAction(t("Screen sharing"), menu)
        share.triggered.connect(lambda: self.share_btn.click())
        menu.addAction(share)
        move = QAction(t("Move subtitles"), menu)
        move.triggered.connect(lambda: self.move_btn.click())
        menu.addAction(move)
        if LINUX:
            bc = QAction(t("Broadcast"), menu)
            bc.triggered.connect(lambda: self.bc_btn.click())
            menu.addAction(bc)
        from callsubs.gui.home_cards import SCENARIOS

        quick = menu.addMenu(t("Quick setup"))  # the same one-click setups as on Home (DL-90)
        for sc in SCENARIOS:
            qa = QAction(t(sc.title), quick)
            qa.setToolTip(t(sc.hint))
            qa.triggered.connect(lambda _c=False, x=sc: self._apply_scenario(x))
            quick.addAction(qa)
        sub = menu.addMenu(t("Display mode"))
        for s in SCOPES:
            a = QAction(t(SCOPE_TEXT[s][0]), sub)
            a.triggered.connect(lambda _c=False, sc=s: self._scope_from_tray(sc))
            sub.addAction(a)
        menu.addSeparator()
        ask = QAction(t("Ask Claude…"), menu)
        ask.triggered.connect(self._open_console)
        menu.addAction(ask)
        show = QAction(t("Show window"), menu)
        show.triggered.connect(self.bring_up)
        menu.addAction(show)
        quit_ = QAction(t("Quit CallSubs"), menu)
        quit_.triggered.connect(self.quit_all)
        menu.addAction(quit_)
        tray.setContextMenu(menu)
        tray.activated.connect(lambda reason: self.bring_up()
                               if reason == QSystemTrayIcon.ActivationReason.Trigger else None)
        tray.setToolTip("CallSubs")
        if self.cfg.ui.show_tray:
            tray.show()
        self.tray = tray
        self._tray_menu = menu

    def _open_console(self) -> None:
        self.bring_up()
        self.console.input.setFocus()

    def _scope_from_tray(self, scope: str) -> None:
        self._set_scope(scope)
        self._sync_all()

    def _update_tray(self, state: str) -> None:
        if self.tray is None:
            return
        self.tray.setIcon(tray_icon(STATE_COLORS.get(state, MUTED)))
        self.tray.setToolTip(f"CallSubs — {self.tr_(STATE_TEXT.get(state, state))}")
        # an error while the window is hidden would go unnoticed: say it in a notification, once (DL-90)
        if state == "error" and getattr(self, "_tray_state", None) != "error" and not self.isVisible():
            self.tray.showMessage("CallSubs", self.core.error or self.tr_(STATE_TEXT.get(state, state)),
                                  QSystemTrayIcon.MessageIcon.Warning, 8000)
        self._tray_state = state
        self.tray_toggle.setChecked(self.core.switch_checked)

    def bring_up(self) -> None:
        self._auto_hidden = False
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, e: Any) -> None:
        if self._quitting:
            e.accept()
            return
        if self.tray is not None and self.tray.isVisible() and self.cfg.ui.close_to_tray and self.core.running:
            e.ignore()
            self.hide()
            self.tray.showMessage("CallSubs", self.tr_("CallSubs keeps running in the tray."),
                                  QSystemTrayIcon.MessageIcon.Information, 2500)
            return
        e.accept()
        self.quit_all()

    def quit_all(self) -> None:
        self._quitting = True
        if self.save_timer.isActive():
            self.save_timer.stop()
            self._save_now()
        if self.core.running or self.core.state == "stopping":
            self.core.stop()
            if self.core.proc is not None:
                with contextlib.suppress(Exception):
                    self.core.proc.wait(timeout=8)
        if self.tray is not None:
            self.tray.hide()
        QApplication.quit()
