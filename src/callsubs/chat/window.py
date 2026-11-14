"""The conversation panel window (DL-98): Qt, its own process, a client of the core's ``chat.sock``.

A side window like a messenger: the other side on the left (voice colour and name), me on the right
("Me"), everything in my language. One block per turn (``model.ChatModel``). Above every other
window, never takes the keyboard from the call app (no focus on show or on click), but takes the
mouse: buttons, scrolling, selecting text. Frameless: dragged by its header, resized at its edges.

Left out of screen sharing where the system can do it (``overlay.native``: Windows, macOS); on Linux it
follows the share preset / hide-all (the core sends ``visibility`` / ``placement``) and says so.

What the other side is shown is chosen here (``share``, DL-99): nothing, my speech as subtitles, this
window itself (``mirror``: no longer left out; on X11 the broadcast window paints it), or their copy in
their language (``theirs``): the same window with role ``their`` — no controls, lying exactly under
mine (it follows my geometry), never taking the mouse; the share shows it where I see mine.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QGuiApplication,
    QIcon,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from callsubs.chat.model import ChatModel, Turn
from callsubs.chat.render import Palette, clock, readable, state_colour, turn_html
from callsubs.i18n import Tr
from callsubs.overlay import native
from callsubs.overlay.protocol import Message, OverlayClient
from callsubs.overlay.windows import SHARED_TITLE

EDGE = 6  # px at the window border that resize it
FONT_SIZES = (12, 14, 16, 18, 20, 24, 28)
OPACITIES = (1.0, 0.94, 0.85, 0.75, 0.6)
CALL_LANGS = ("en", "es", "es-ar", "es-mx", "es-es", "pt", "pt-br", "fr", "de", "it", "ru", "uk", "be", "pl",
              "cs", "nl", "tr", "ar", "he", "fa", "hi", "bn", "ur", "mr", "te", "ta", "id", "vi", "zh", "ja", "ko",
              "kk")


def _system_dark(app: QApplication) -> bool:
    hints = app.styleHints()
    scheme = getattr(hints, "colorScheme", None)
    if scheme is not None:
        s = scheme()
        if s == Qt.ColorScheme.Dark:
            return True
        if s == Qt.ColorScheme.Light:
            return False
    return app.palette().window().color().lightness() < 128


class _Bridge(QObject):
    message = Signal(dict)


class TurnWidget(QWidget):
    """One turn: header (voice, time, question), the text, "typing…", the original and what they see."""

    def __init__(self, owner: ChatWindow, key: str) -> None:
        super().__init__()
        self.owner = owner
        self.key = key
        self.sig: tuple[Any, ...] = ()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.card = QFrame()
        self.card.setObjectName("card")
        self.card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        col = self.col = QVBoxLayout(self.card)
        self.head = QLabel()
        self.head.setTextFormat(Qt.TextFormat.RichText)
        self.body = QLabel()
        self.body.setTextFormat(Qt.TextFormat.RichText)
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.typing = QLabel()
        self.orig = QLabel()
        self.orig.setWordWrap(True)
        self.orig.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.sent = QLabel()
        self.sent.setWordWrap(True)
        foot = QHBoxLayout()
        foot.setContentsMargins(0, 0, 0, 0)
        self.orig_btn = QPushButton()
        self.orig_btn.setObjectName("link")
        self.orig_btn.setFlat(True)
        self.orig_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.orig_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.orig_btn.clicked.connect(lambda: self.owner.toggle_original(self.key))
        foot.addWidget(self.typing)
        foot.addStretch(1)
        foot.addWidget(self.orig_btn)
        for w in (self.head, self.body, self.orig, self.sent):
            col.addWidget(w)
        col.addLayout(foot)
        self.row = row

    def update_turn(self, turn: Turn, pal: Palette, t: Tr, density: str, font_px: int) -> None:
        sig = (turn.lane, turn.speaker, turn.name, turn.colour, turn.at, turn.state, turn.show_original,
               tuple((s.key, s.state, s.text, s.src, s.sent, tuple(s.questions)) for s in turn.segments),
               pal, density, font_px)
        if sig == self.sig:
            return
        first = not self.sig
        self.sig = sig
        if first or self.row.count() == 0:
            while self.row.count():
                self.row.takeAt(0)
            if turn.mine:
                self.row.addStretch(1)
                self.row.addWidget(self.card, 6)
            else:
                self.row.addWidget(self.card, 6)
                self.row.addStretch(1)
        pad = (6, 4) if density == "compact" else (12, 8)
        self.col.setContentsMargins(pad[0], pad[1], pad[0], pad[1])
        self.col.setSpacing(1 if density == "compact" else 4)
        accent = state_colour(turn.state, pal)
        side = "right" if turn.mine else "left"
        surface = ("#2B3440" if turn.mine else "#232A31") if pal.dark else ("#E3EEFB" if turn.mine else "#F2F4F6")
        self.card.setStyleSheet(
            f"QFrame#card {{ background:{surface}; border-radius:10px; border-{side}:3px solid {accent}; }}"
            f"QLabel {{ background:transparent; border:none; }}"
            f"QPushButton#link {{ border:none; color:{pal.muted}; font-size:{max(10, font_px - 4)}px;"
            " padding:0 2px; }"
            f"QPushButton#link:hover {{ color:{pal.text}; text-decoration:underline; }}")
        # header: voice, time, question
        if turn.mine:
            who = t("Me")
            dot = ""
        else:
            colour = turn.colour or pal.muted
            who = turn.name or (t("Voice {n}", n=turn.speaker) if turn.speaker is not None else t("Them"))
            dot = (f"<span style='background:{colour}; color:{colour}; font-size:{max(8, font_px - 6)}px'>"
                   "&nbsp;&nbsp;</span>&nbsp;")
        name_colour = readable(turn.colour, pal.dark) if turn.colour and not turn.mine else pal.text
        tag = (f"&nbsp;&nbsp;<span style='color:{pal.question}; font-weight:600'>{t('Question')}</span>"
               if turn.question and not turn.mine else "")
        small = max(10, font_px - 3)
        self.head.setText(f"<span style='font-size:{small}px'>{dot}<b style='color:{name_colour}'>{_esc(who)}</b>"
                          f"&nbsp;&nbsp;<span style='color:{pal.muted}'>{clock(turn.at)}</span>{tag}</span>")
        self.head.setAlignment(Qt.AlignmentFlag.AlignRight if turn.mine else Qt.AlignmentFlag.AlignLeft)
        self.body.setText(f"<span style='font-size:{font_px}px'>{turn_html(turn, pal)}</span>")
        self.typing.setText(f"<i style='color:{pal.fast}; font-size:{small}px'>{t('typing…')}</i>")
        self.typing.setVisible(turn.state == "typing")
        src = turn.src
        self.orig_btn.setVisible((bool(src) or bool(turn.sent)) and self.owner.role == "me")
        self.orig_btn.setText(t("Hide original") if turn.show_original else t("Original"))
        self.orig.setVisible(turn.show_original and bool(src))
        self.orig.setText(f"<span style='color:{pal.muted}; font-size:{small}px'>{_esc(src)}</span>")
        self.sent.setVisible(turn.show_original and bool(turn.sent))
        self.sent.setText(f"<span style='color:{pal.muted}; font-size:{small}px'>{t('They see')}: "
                          f"{_esc(turn.sent)}</span>")


def _esc(s: str) -> str:
    import html

    return html.escape(s)


class ChatWindow(QWidget):
    def __init__(self, app: QApplication, socket_path: Path | None = None, role: str = "me") -> None:
        flags = Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowDoesNotAcceptFocus
        if role == "me":
            flags |= Qt.WindowType.WindowStaysOnTopHint
        elif app.platformName() == "xcb":
            # X11: under everything — the broadcast window copies it from its own picture (DL-99)
            flags |= Qt.WindowType.WindowStaysOnBottomHint | Qt.WindowType.WindowTransparentForInput
        else:  # above the others, under mine (the core raises mine after this one shows)
            flags |= Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowTransparentForInput
        super().__init__(None, flags)
        self.app = app
        self.role = role
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("CallSubs" if role == "me" else SHARED_TITLE)
        self.setMinimumSize(280, 240)
        self.model = ChatModel()
        self.tr_ = Tr("en")
        self.style_: dict[str, Any] = {}
        self.outgoing = True
        self.capture = "heuristic"
        self.share = "off"
        self.shares: list[str] = []
        self.langs: dict[str, Any] = {}
        self.notice: str | None = None
        self.monitor_hint = ""
        self.share_monitor = ""  # the share preset moved the panel to this monitor (not saved)
        self.excluded: bool | None = None
        self.capture_ack = False  # the screen-sharing warning was read: one line is enough afterwards
        self.widgets: dict[str, TurnWidget] = {}
        self.stick = True  # follow the newest message
        self._programmatic = False
        self._anchor: tuple[TurnWidget, int] | None = None
        self._placed = False
        self._closing = False
        self._drag: QPoint | None = None
        self._programmatic_geo = False
        self.bg = QColor("#14181D")
        self._build()
        self.save_timer = QTimer(self, singleShot=True, interval=700)
        self.save_timer.timeout.connect(self._report_geometry)
        self.geom_timer = QTimer(self, singleShot=True, interval=60)  # their copy follows while I drag
        self.geom_timer.timeout.connect(self._send_geometry)
        self.bridge = _Bridge()
        self.bridge.message.connect(self.handle)
        self.client: OverlayClient | None = None
        if socket_path is not None:
            self.client = OverlayClient(socket_path, self.bridge.message.emit, lambda: {"t": "chat_ready"})

    # ------------------------------------------------------------------ layout

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(EDGE, EDGE, EDGE, EDGE)
        outer.setSpacing(4)
        self.header = QWidget()
        self.header.setObjectName("header")
        self.header.setCursor(Qt.CursorShape.SizeAllCursor)
        h = QHBoxLayout(self.header)
        h.setContentsMargins(8, 4, 4, 4)
        self.title = QLabel()
        self.title.setObjectName("title")
        h.addWidget(self.title)
        h.addStretch(1)
        self.orig_btn = self._tool(checkable=True)
        self.orig_btn.toggled.connect(self._originals)
        self.native_btn = self._tool(checkable=True)
        self.native_btn.toggled.connect(lambda on: self._setting("native", on))
        self.share_btn = self._tool()
        self.share_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.share_menu = QMenu(self)
        self.share_btn.setMenu(self.share_menu)
        self.lang_btn = self._tool()
        self.lang_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.lang_menu = QMenu(self)
        self.lang_btn.setMenu(self.lang_menu)
        self.view_btn = self._tool()
        self.view_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.view_menu = QMenu(self)
        self.view_btn.setMenu(self.view_menu)
        self.close_btn = self._tool()
        self.close_btn.clicked.connect(self.close_by_user)
        h.addWidget(self.lang_btn)
        h.addWidget(self.view_btn)
        h.addWidget(self.close_btn)
        outer.addWidget(self.header)
        self.toggles = QWidget()
        toggles = QHBoxLayout(self.toggles)
        toggles.setContentsMargins(4, 0, 4, 0)
        toggles.addWidget(self.orig_btn)
        toggles.addWidget(self.native_btn)
        toggles.addStretch(1)
        toggles.addWidget(self.share_btn)
        outer.addWidget(self.toggles)
        info_row = QVBoxLayout()
        info_row.setContentsMargins(0, 0, 8, 0)
        info_row.setSpacing(0)
        self.info = QLabel()
        self.info.setObjectName("info")
        self.info.setWordWrap(True)
        info_row.addWidget(self.info)
        self.info_hide = QPushButton()
        self.info_hide.setObjectName("link")
        self.info_hide.setFlat(True)
        self.info_hide.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.info_hide.setCursor(Qt.CursorShape.PointingHandCursor)
        self.info_hide.clicked.connect(self._ack_capture)
        info_row.addWidget(self.info_hide, 0, Qt.AlignmentFlag.AlignRight)
        outer.addLayout(info_row)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setFrameShape(QFrame.Shape.NoFrame)
        self.area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list = QWidget()
        self.list.setObjectName("list")
        self.vbox = QVBoxLayout(self.list)
        self.vbox.setContentsMargins(4, 4, 4, 4)
        self.vbox.addStretch(1)  # few messages sit at the bottom, as in a messenger
        self.area.setWidget(self.list)
        outer.addWidget(self.area, 1)
        self.empty = QLabel()
        self.empty.setObjectName("empty")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setWordWrap(True)
        self.vbox.insertWidget(1, self.empty)
        sb = self.area.verticalScrollBar()
        sb.valueChanged.connect(self._scrolled)
        sb.rangeChanged.connect(self._range_changed)
        self.latest_btn = QPushButton(self.area)
        self.latest_btn.setObjectName("latest")
        self.latest_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.latest_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.latest_btn.clicked.connect(self.to_latest)
        self.latest_btn.hide()
        self.header.installEventFilter(self)
        self.title.installEventFilter(self)
        self.setMouseTracking(True)
        if self.role != "me":  # nothing to press: they only see it in the share
            for w in (self.lang_btn, self.view_btn, self.close_btn, self.toggles, self.info, self.info_hide):
                w.hide()
        self._retranslate()
        self._restyle()

    def _tool(self, checkable: bool = False) -> QToolButton:
        b = QToolButton()
        b.setCheckable(checkable)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.setAutoRaise(True)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        return b

    def _retranslate(self) -> None:
        t = self.tr_
        self.title.setText(t("Conversation"))
        self.orig_btn.setText(t("Originals"))
        self.orig_btn.setToolTip(t("Show the original under every message"))
        self.native_btn.setText(t("Native languages"))
        self.native_btn.setToolTip(t("Each speaks their own language: I read everything in mine, they read "
                                     "everything in theirs (from the next phrase)"))
        self.share_btn.setToolTip(t("What the other side sees in the screen share (off by default)"))
        self.lang_btn.setToolTip(t("Languages of the call"))
        self.view_btn.setText(t("View"))
        self.close_btn.setToolTip(t("Close the conversation panel (the subtitles come back)"))
        self.latest_btn.setText(t("To latest"))
        self.info_hide.setText(t("Hide"))
        self.empty.setText(t("Waiting for speech…"))
        self._fill_view_menu()
        self._fill_share_menu()
        self._fill_lang_menu()
        self._info()

    def _fill_share_menu(self) -> None:
        t = self.tr_
        labels = {"off": t("Nothing"), "subtitles": t("My speech as subtitles"), "mirror": t("This window"),
                  "theirs": t("This window in their language")}
        m = self.share_menu
        m.clear()
        for mode in self.shares:
            a = m.addAction(labels.get(mode, mode))
            a.setCheckable(True)
            a.setChecked(mode == self.share)
            a.triggered.connect(lambda _c=False, v=mode: self._choose_share(v))
        self.share_btn.setText(f"{t('They see')}: {labels.get(self.share, self.share)} ▾")
        self.share_btn.setVisible(self.role == "me" and bool(self.shares))
        on = self.share != "off"
        self.share_btn.setProperty("on", on)
        self.share_btn.style().unpolish(self.share_btn)
        self.share_btn.style().polish(self.share_btn)

    def _fill_lang_menu(self) -> None:
        from callsubs.langdata import native_name

        t = self.tr_
        m = self.lang_menu
        m.clear()
        lg = self.langs
        if not lg:
            self.lang_btn.hide()
            return
        self.lang_btn.setVisible(self.role == "me")
        for key, title, current, auto in (
                ("my_lang", t("My language"), lg.get("my_lang") or "", True),
                ("their_lang", t("Their language"), lg.get("their") or "", False),
                ("dialogue_lang", t("Language we speak"), lg.get("dialogue") or "", True)):
            if current in ("", "auto"):
                shown = t("As in the settings") if key == "my_lang" else t("Auto")
            else:
                shown = native_name(current, current)
            sub = m.addMenu(f"{title}: {shown}")
            if auto:
                label = t("As in the settings ({lang})", lang=native_name(str(lg.get("mine")), str(lg.get("mine")))) \
                    if key == "my_lang" else t("Recognised automatically")
                a = sub.addAction(label)
                a.setCheckable(True)
                a.setChecked(current == ("" if key == "my_lang" else "auto"))
                a.triggered.connect(lambda _c=False, k=key: self._setting(k, "" if k == "my_lang" else "auto"))
            for code in CALL_LANGS:
                a = sub.addAction(f"{native_name(code, code)} · {code}")
                a.setCheckable(True)
                a.setChecked(current == code)
                a.triggered.connect(lambda _c=False, k=key, v=code: self._setting(k, v))
        m.addSeparator()
        native = m.addAction(t("Native languages"))
        native.setCheckable(True)
        native.setChecked(bool(lg.get("native")))
        native.triggered.connect(lambda on: self._setting("native", bool(on)))
        mine = str(lg.get("my_lang") or lg.get("mine") or "")
        if lg.get("native"):
            chip = f"{mine.split('-')[0].upper()} ⇄ {str(lg.get('their') or '').split('-')[0].upper()}"
        else:
            d = str(lg.get("dialogue") or "auto")
            chip = t("Auto") if d == "auto" else d.split("-")[0].upper()
        self.lang_btn.setText(f"{chip} ▾")
        self.native_btn.blockSignals(True)
        self.native_btn.setChecked(bool(lg.get("native")))
        self.native_btn.blockSignals(False)

    def _fill_view_menu(self) -> None:
        t = self.tr_
        m = self.view_menu
        m.clear()
        st = self.style_
        sizes = m.addMenu(t("Font size"))
        for px in FONT_SIZES:
            a = sizes.addAction(f"{px} px")
            a.setCheckable(True)
            a.setChecked(st.get("font_px") == px)
            a.triggered.connect(lambda _c=False, v=px: self._setting("font_px", v))
        themes = m.addMenu(t("Theme"))
        for key, label in (("system", t("As the system")), ("light", t("Light")), ("dark", t("Dark"))):
            a = themes.addAction(label)
            a.setCheckable(True)
            a.setChecked(st.get("theme") == key)
            a.triggered.connect(lambda _c=False, v=key: self._setting("theme", v))
        ops = m.addMenu(t("Background opacity"))
        for op in OPACITIES:
            a = ops.addAction(f"{round(op * 100)} %")
            a.setCheckable(True)
            a.setChecked(abs(float(st.get("opacity", 0)) - op) < 0.005)
            a.triggered.connect(lambda _c=False, v=op: self._setting("opacity", v))
        dens = m.addMenu(t("Density"))
        for key, label in (("comfortable", t("Comfortable")), ("compact", t("Compact"))):
            a = dens.addAction(label)
            a.setCheckable(True)
            a.setChecked(st.get("density") == key)
            a.triggered.connect(lambda _c=False, v=key: self._setting("density", v))
        m.addSeparator()
        clear = m.addAction(t("Clear the conversation"))
        clear.triggered.connect(self._clear)

    @property
    def dark(self) -> bool:
        theme = self.style_.get("theme", "system")
        return theme == "dark" or (theme == "system" and _system_dark(self.app))

    def palette_(self) -> Palette:
        s = self.style_
        return Palette.of(self.dark, str(s.get("fast_color") or "#FFE45C"), str(s.get("refined_color") or "#B9F5B0"),
                          str(s.get("question_color") or "#8FD3FF"))

    def _restyle(self) -> None:
        pal = self.palette_()
        font_px = int(self.style_.get("font_px") or 16)
        bg = "#14181D" if pal.dark else "#FFFFFF"
        fam = str(self.style_.get("font_family") or "")
        family = f"font-family:{fam};" if fam else ""
        self.setStyleSheet(
            f"QWidget {{ color:{pal.text}; {family} }}"
            f"QWidget#list, QScrollArea, QScrollArea > QWidget > QWidget {{ background:transparent; }}"
            f"QLabel#title {{ font-weight:600; font-size:{font_px}px; }}"
            f"QLabel#info {{ color:{pal.muted}; font-size:{max(10, font_px - 4)}px; padding:0 8px; }}"
            f"QLabel#empty {{ color:{pal.muted}; font-size:{font_px}px; padding:24px; }}"
            f"QToolButton {{ padding:3px 6px; border-radius:6px; font-size:{max(11, font_px - 3)}px; }}"
            f"QToolButton:checked, QToolButton[on=\"true\"] {{ background:{'#2F5E8A' if pal.dark else '#CFE3F7'}; }}"
            "QToolButton::menu-indicator { image:none; width:0; }"
            f"QPushButton#latest {{ background:{'#2F5E8A' if pal.dark else '#1F6FB2'}; color:white;"
            " border-radius:12px; padding:5px 12px; font-weight:600; }"
            f"QPushButton#link {{ border:none; color:{pal.muted}; font-size:{max(10, font_px - 4)}px; }}"
            "QScrollBar:vertical { background:transparent; width:8px; margin:2px 0; }"
            "QScrollBar::handle:vertical { background:rgba(128,128,128,0.45); border-radius:4px; min-height:28px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }"
            "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background:none; }")
        self.bg = QColor(bg)
        self.close_btn.setIcon(_cross(pal.muted))
        self.update()
        self._render()

    def paintEvent(self, ev: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = QColor(self.bg)
        c.setAlphaF(float(self.style_.get("opacity", 0.94)))
        path = QPainterPath()
        path.addRoundedRect(self.rect().adjusted(1, 1, -1, -1), 12, 12)
        p.fillPath(path, c)
        p.setPen(QColor(128, 128, 128, 90))
        p.drawPath(path)
        p.end()

    # ------------------------------------------------------------------ info line

    def _info(self) -> None:
        t = self.tr_
        lines: list[str] = []
        if self.notice:
            lines.append(self.notice)
        if not self.outgoing:
            lines.append(t("My speech is off: only the other side is shown."))
        warning = ""
        if self.capture == "heuristic":
            warning = t("Linux cannot leave this window out of a screen share: it hides or moves to another "
                        "monitor with the share preset and when sharing is detected — check before sharing.")
        elif sys.platform == "darwin":
            warning = t("Left out of screen sharing; some capture apps on macOS 15+ ignore this — check "
                        "before sharing.")
        elif self.excluded is False:
            warning = t("This window could not be left out of screen sharing on this system.")
        if self.share in ("mirror", "theirs"):
            warning = ""  # shown on purpose: the line below says how
        if warning and not self.capture_ack:
            lines.append(warning)
        self.info_hide.setVisible(bool(warning) and not self.capture_ack)
        linux = sys.platform.startswith("linux")
        if self.share == "subtitles":
            lines.append(t("They see my translation in the «CallSubs — broadcast» window if the call app shares "
                           "it.") if linux else t("My translation is shown in the shared screen (and on mine)."))
        elif self.share == "mirror":
            lines.append(t("This window is shown in a screen share as I see it.") if linux else
                         t("This window is now included in the screen share."))
        elif self.share == "theirs":
            lines.append(t("In the call app share the «CallSubs — broadcast» window instead of the screen: "
                           "it shows my screen with their copy of this window, in their language.") if linux else
                         t("The screen share shows their copy of this window here, in their language; I see "
                           "mine."))
        self.info.setText("<br>".join(_esc(x) for x in lines))
        self.info.setVisible(bool(lines) and self.role == "me")

    # ------------------------------------------------------------------ protocol

    def handle(self, m: Message) -> None:
        t = m.get("t")
        if t == "chat_hello":
            self.tr_ = Tr(str(m.get("lang") or "en"))
            self.setLayoutDirection(Qt.LayoutDirection.RightToLeft if self.tr_.rtl else Qt.LayoutDirection.LeftToRight)
            self.outgoing = bool(m.get("outgoing"))
            self.capture = str(m.get("capture") or "heuristic")
            self.monitor_hint = str(m.get("monitor") or "")
            self.model.clear()  # the core's state is the truth: a new session starts empty
            self._set_style(dict(m.get("style") or {}))
            self.shares = [str(x) for x in m.get("shares") or []]
            self.langs = dict(m.get("langs") or {})
            self._set_share(str(m.get("share") or ("subtitles" if m.get("share_out") else "off")))
            self._retranslate()
            if not self._placed:
                self._place()
                self.show()
                self._after_show()
            return
        if t in ("msg", "msg_remove"):
            if self.model.apply(m):
                self._render()
        elif t == "chat_style":
            self._set_style(dict(m.get("style") or {}))
        elif t == "notice":
            self.notice = m.get("text") or None
            self._info()
        elif t == "share":
            self._set_share(str(m.get("mode") or "off"))
            self._fill_share_menu()
            self._info()
        elif t == "share_out":  # a core before DL-99
            self._set_share("subtitles" if m.get("on") else "off")
            self._fill_share_menu()
            self._info()
        elif t == "langs":
            self.langs = dict(m.get("langs") or {})
            self._fill_lang_menu()
        elif t == "follow":
            self._follow(m)
        elif t == "raise":
            self.raise_()
        elif t == "visibility":
            if m.get("visible"):
                if not self.isVisible():
                    self.show()
                    self._after_show()
            else:
                self.hide()
        elif t == "placement":
            self.share_monitor = str(m.get("monitor") or "")
            if self._placed:
                self._place()
        elif t == "quit":
            self._closing = True
            self.app.quit()

    def _set_style(self, st: dict[str, Any]) -> None:
        self.style_ = st
        self.model.turn_gap_sec = float(st.get("turn_gap_sec") or 25.0)
        show = bool(st.get("show_originals"))
        if show != self.model.show_originals:
            self.model.set_show_originals(show)
        self.orig_btn.blockSignals(True)
        self.orig_btn.setChecked(show)
        self.orig_btn.blockSignals(False)
        self._fill_view_menu()
        self._restyle()

    @property
    def share_out(self) -> bool:
        return self.share == "subtitles"

    def _set_share(self, mode: str) -> None:
        """Mirror: in the screen share on purpose — not left out of it (Windows / macOS), and named so
        that the X11 broadcast window paints it."""
        was = self.share
        self.share = mode
        if self.role != "me" or (was == "mirror") == (mode == "mirror"):
            return
        self.setWindowTitle(SHARED_TITLE if mode == "mirror" else "CallSubs")
        if self.capture == "excluded" and self.isVisible():
            self.excluded = native.prepare(int(self.winId()), mode != "mirror")

    def send(self, msg: Message) -> None:
        if self.client is not None:
            self.client.send(msg)

    def _setting(self, key: str, value: Any) -> None:
        if key in ("my_lang", "their_lang", "dialogue_lang", "native"):
            short = {"their_lang": "their", "dialogue_lang": "dialogue"}.get(key, key)
            self.langs[short] = value
            self._fill_lang_menu()
        else:
            self.style_[key] = value
            self._set_style(self.style_)
        self.send({"t": "chat_setting", "key": key, "value": value})

    def _originals(self, on: bool) -> None:
        self.model.set_show_originals(on)
        self.style_["show_originals"] = on
        self.send({"t": "chat_setting", "key": "show_originals", "value": on})
        self._render()

    def _choose_share(self, mode: str) -> None:
        self._set_share(mode)
        self._fill_share_menu()
        self.send({"t": "chat_share", "mode": mode})
        self._info()

    def _ack_capture(self) -> None:
        self.capture_ack = True
        self._info()

    def toggle_original(self, key: str) -> None:
        self.model.toggle_original(key)
        self._render()

    def _clear(self) -> None:
        self.model.clear()
        self._render()

    def close_by_user(self) -> None:
        self._closing = True
        self.send({"t": "chat_closed"})
        QTimer.singleShot(150, self.app.quit)

    # ------------------------------------------------------------------ rendering and scrolling

    def _render(self) -> None:
        turns = self.model.turns()
        sb = self.area.verticalScrollBar()
        if not self.stick:  # keep what I am reading where it is
            top = sb.value()
            for w in self.widgets.values():
                if w.y() + w.height() > top:
                    self._anchor = (w, w.y() - top)
                    break
        pal = self.palette_()
        density = str(self.style_.get("density") or "comfortable")
        font_px = int(self.style_.get("font_px") or 16)
        keys = [tu.key for tu in turns]
        for key in list(self.widgets):
            if key not in keys:
                w = self.widgets.pop(key)
                self.vbox.removeWidget(w)
                w.deleteLater()
        spacing = 4 if density == "compact" else 10
        self.vbox.setSpacing(spacing)
        for i, tu in enumerate(turns):
            w = self.widgets.get(tu.key) or TurnWidget(self, tu.key)
            self.widgets[tu.key] = w
            if self.vbox.indexOf(w) != i + 2:
                self.vbox.insertWidget(i + 2, w)
            w.update_turn(tu, pal, self.tr_, density, font_px)
        self.empty.setVisible(not turns)
        self._width_cards()
        self._latest_visible()

    def _width_cards(self) -> None:
        width = self.area.viewport().width()
        for w in self.widgets.values():
            w.card.setMaximumWidth(max(200, int(width * 0.88)))

    def _scrolled(self, value: int) -> None:
        if self._programmatic:
            return
        sb = self.area.verticalScrollBar()
        self.stick = value >= sb.maximum() - 4
        if self.stick:
            self._anchor = None
        self._latest_visible()

    def _range_changed(self, _lo: int, hi: int) -> None:
        sb = self.area.verticalScrollBar()
        self._programmatic = True
        try:
            if self.stick:
                sb.setValue(hi)
            elif self._anchor is not None:
                w, off = self._anchor
                if w in self.widgets.values():
                    sb.setValue(w.y() - off)
        finally:
            self._programmatic = False
        self._latest_visible()

    def to_latest(self) -> None:
        self.stick = True
        self._anchor = None
        sb = self.area.verticalScrollBar()
        self._programmatic = True
        sb.setValue(sb.maximum())
        self._programmatic = False
        self._latest_visible()

    def _latest_visible(self) -> None:
        show = not self.stick and bool(self.widgets)
        if show:
            self.latest_btn.adjustSize()
            vp = self.area.viewport().geometry()
            self.latest_btn.move(vp.right() - self.latest_btn.width() - 12, vp.bottom() - self.latest_btn.height() - 10)
            self.latest_btn.raise_()
        self.latest_btn.setVisible(show)

    def resizeEvent(self, ev: QResizeEvent) -> None:
        super().resizeEvent(ev)
        self._width_cards()
        self._latest_visible()
        self._moved()

    # ------------------------------------------------------------------ placement

    def _screen(self, name: str) -> Any:
        for s in QGuiApplication.screens():
            if name and s.name() == name:
                return s
        return None

    def _follow(self, m: Message) -> None:
        """Their copy: exactly where my window is."""
        try:
            r = QRect(int(m["x"]), int(m["y"]), int(m["width"]), int(m["height"]))
        except (KeyError, TypeError, ValueError):
            return
        if r.width() > 0 and r.height() > 0 and r != self.geometry():
            self._programmatic_geo = True
            self.setGeometry(r)
            self._programmatic_geo = False

    def _place(self) -> None:
        """Share preset → docked on that monitor; else the saved geometry; else docked at the right edge
        of the subtitles' monitor. Their copy: where my window is (the core sends it)."""
        geo = dict(self.style_.get("geometry") or {})
        self._programmatic_geo = True
        try:
            scr = self._screen(self.share_monitor)
            if self.role != "me" and int(geo.get("width") or 0) > 0:
                self.setGeometry(QRect(int(geo["x"]), int(geo["y"]), int(geo["width"]), int(geo["height"])))
                self._placed = True
                return
            if scr is None and int(geo.get("width") or 0) > 0:
                saved = self._screen(str(geo.get("monitor") or ""))
                if saved is not None:
                    r = QRect(int(geo["x"]), int(geo["y"]), int(geo["width"]), int(geo["height"]))
                    if saved.availableGeometry().intersects(r):
                        self.setGeometry(r)
                        self._placed = True
                        return
            if scr is None:
                scr = self._screen(self.monitor_hint) or QGuiApplication.primaryScreen()
            a = scr.availableGeometry()
            w = max(340, min(560, int(a.width() * 0.26)))
            h = a.height() - 24
            self.setGeometry(a.x() + a.width() - w - 8, a.y() + 12, w, h)
            self._placed = True
        finally:
            self._programmatic_geo = False
            if self.role == "me":
                self.geom_timer.start()

    def moveEvent(self, ev: Any) -> None:
        super().moveEvent(ev)
        self._moved()

    def _moved(self) -> None:
        if self.role != "me":
            return
        if self._placed and not self.geom_timer.isActive():
            self.geom_timer.start()
        if self._placed and not self._programmatic_geo and not self.share_monitor:
            self.save_timer.start()

    def _send_geometry(self) -> None:
        g = self.geometry()
        self.send({"t": "chat_geom", "x": g.x(), "y": g.y(), "width": g.width(), "height": g.height()})

    def _report_geometry(self) -> None:
        if not self.isVisible() or self.share_monitor:
            return
        g = self.geometry()
        scr = self.screen()
        self.style_["geometry"] = {"monitor": scr.name() if scr else "", "x": g.x(), "y": g.y(),
                                   "width": g.width(), "height": g.height()}
        self.send({"t": "chat_moved", **self.style_["geometry"]})

    def _after_show(self) -> None:
        if self.role != "me":
            native.prepare(int(self.winId()), False)  # the share must show it
        elif self.capture == "excluded":
            self.excluded = native.prepare(int(self.winId()), self.share != "mirror")
            self._info()
        if self.app.platformName() == "xcb":
            from callsubs.gui.x11 import set_skip_taskbar

            set_skip_taskbar(int(self.winId()), True, quiet=True)
            QTimer.singleShot(400, lambda: set_skip_taskbar(int(self.winId()), True, quiet=True))
        native.hide_from_dock()

    # ------------------------------------------------------------------ move and resize (frameless)

    def _edges(self, pos: QPoint) -> Qt.Edge:
        e = Qt.Edge(0)
        r = self.rect()
        if pos.x() <= EDGE:
            e |= Qt.Edge.LeftEdge
        if pos.x() >= r.width() - EDGE:
            e |= Qt.Edge.RightEdge
        if pos.y() <= EDGE:
            e |= Qt.Edge.TopEdge
        if pos.y() >= r.height() - EDGE:
            e |= Qt.Edge.BottomEdge
        return e

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        if self.role != "me":
            return
        edges = self._edges(ev.position().toPoint())
        if ev.button() == Qt.MouseButton.LeftButton and edges != Qt.Edge(0):
            handle = self.windowHandle()
            if handle is not None and handle.startSystemResize(edges):
                return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev: QMouseEvent) -> None:
        e = self._edges(ev.position().toPoint())
        horiz = bool(e & (Qt.Edge.LeftEdge | Qt.Edge.RightEdge))
        vert = bool(e & (Qt.Edge.TopEdge | Qt.Edge.BottomEdge))
        diag_a = e in (Qt.Edge.LeftEdge | Qt.Edge.TopEdge, Qt.Edge.RightEdge | Qt.Edge.BottomEdge)
        self.setCursor(Qt.CursorShape.SizeFDiagCursor if diag_a else Qt.CursorShape.SizeBDiagCursor
                       if horiz and vert else Qt.CursorShape.SizeHorCursor if horiz
                       else Qt.CursorShape.SizeVerCursor if vert else Qt.CursorShape.ArrowCursor)
        super().mouseMoveEvent(ev)

    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:
        if obj in (self.header, self.title) and ev.type() == QEvent.Type.MouseButtonPress:
            me = ev
            if isinstance(me, QMouseEvent) and me.button() == Qt.MouseButton.LeftButton:
                handle = self.windowHandle()
                if handle is not None and handle.startSystemMove():
                    return True
                self._drag = me.globalPosition().toPoint() - self.frameGeometry().topLeft()
                return True
        if obj in (self.header, self.title) and ev.type() == QEvent.Type.MouseMove and self._drag is not None \
                and isinstance(ev, QMouseEvent):
            self.move(ev.globalPosition().toPoint() - self._drag)
            return True
        if obj in (self.header, self.title) and ev.type() == QEvent.Type.MouseButtonRelease:
            self._drag = None
        return super().eventFilter(obj, ev)

    def closeEvent(self, ev: Any) -> None:
        if not self._closing:  # closed by the window manager (Alt+F4 on the panel itself)
            self.send({"t": "chat_closed"})
        super().closeEvent(ev)
        self.app.quit()


def _cross(colour: str) -> QIcon:
    from callsubs.gui.icons import status

    return QIcon(status("error", colour, 14))


def run(socket_path: Path, role: str = "me") -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    assert isinstance(app, QApplication)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("CallSubs")
    win = ChatWindow(app, socket_path, role)
    assert win.client is not None
    win.client.start()
    code = app.exec()
    win.client.stop()
    return int(code)
