"""Small widgets for the control panel: the big on/off switch, cards, segmented choice,
colour button, start-up step list and a sound level meter."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Property, QEasingCurve, QPropertyAnimation, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPalette
from PySide6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

ACCENT = "#3B82F6"
OK = "#22A06B"
WARN = "#D99A00"
BAD = "#D03A3A"
MUTED = "#8A8F98"


class Switch(QAbstractButton):
    """iOS-style toggle; ``toggled`` is emitted only by user clicks (``set_quiet`` for state sync)."""

    def __init__(self, parent: QWidget | None = None, w: int = 64, h: int = 34) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._w, self._h = w, h
        self._pos = 0.0
        self._anim = QPropertyAnimation(self, b"knob", self)
        self._anim.setDuration(160)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._animate)
        self.busy = False  # starting: the track pulses with a lighter colour

    def sizeHint(self) -> QSize:
        return QSize(self._w, self._h)

    def _animate(self, on: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if on else 0.0)
        self._anim.start()

    def set_quiet(self, on: bool) -> None:
        self.blockSignals(True)
        self.setChecked(on)
        self.blockSignals(False)
        self._pos = 1.0 if on else 0.0
        self.update()

    def _get_knob(self) -> float:
        return self._pos

    def _set_knob(self, v: float) -> None:
        self._pos = v
        self.update()

    knob = Property(float, _get_knob, _set_knob)

    def paintEvent(self, _e: object) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(1, 1, self._w - 2, self._h - 2)
        off = self.palette().color(QPalette.ColorRole.Mid)
        on = QColor(WARN if self.busy else OK)
        track = QColor(
            round(off.red() + (on.red() - off.red()) * self._pos),
            round(off.green() + (on.green() - off.green()) * self._pos),
            round(off.blue() + (on.blue() - off.blue()) * self._pos))
        if not self.isEnabled():
            track.setAlpha(110)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track)
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        d = r.height() - 6
        x = r.x() + 3 + (r.width() - d - 6) * self._pos
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QRectF(x, r.y() + 3, d, d))
        p.end()


class Card(QFrame):
    """A settings card. ``collapsible``: the title is a button that shows / hides the content — for the
    technical knobs most people never need (DL-90: progressive disclosure)."""

    def __init__(self, title: str = "", parent: QWidget | None = None, collapsible: bool = False,
                 collapsed: bool = True) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 12, 16, 14)
        outer.setSpacing(8)
        self.toggle: QPushButton | None = None
        if title and collapsible:
            self.toggle = QPushButton(("▸  " if collapsed else "▾  ") + title)
            self.toggle.setObjectName("cardToggle")
            self.toggle.setCheckable(True)
            self.toggle.setChecked(not collapsed)
            self.toggle.setFlat(True)
            self.toggle.toggled.connect(lambda on: self._expand(on, title))
            outer.addWidget(self.toggle)
        elif title:
            t = QLabel(title)
            t.setObjectName("cardTitle")
            outer.addWidget(t)
        self.body = QWidget()
        self.lay = QVBoxLayout(self.body)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(8)
        outer.addWidget(self.body)
        self.body.setVisible(not (collapsible and collapsed))

    def _expand(self, on: bool, title: str) -> None:
        self.body.setVisible(on)
        if self.toggle is not None:
            self.toggle.setText(("▾  " if on else "▸  ") + title)

    def add(self, w: QWidget | Any, stretch: int = 0) -> Any:
        if isinstance(w, QWidget):
            self.lay.addWidget(w, stretch)
        else:
            self.lay.addLayout(w, stretch)
        return w


class WrapCheckBox(QCheckBox):
    """A checkbox whose text wraps onto more lines instead of widening the page (DL-90). The text is a child
    label that lets clicks through to the checkbox, so it behaves exactly like a normal one."""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._label = QLabel(text, self)
        self._label.setWordWrap(True)
        self._label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._indent = self.style().pixelMetric(self.style().PixelMetric.PM_IndicatorWidth) + \
            self.style().pixelMetric(self.style().PixelMetric.PM_CheckBoxLabelSpacing) + 2
        sp = self.sizePolicy()
        sp.setHeightForWidth(True)
        sp.setHorizontalPolicy(sp.Policy.Preferred)
        self.setSizePolicy(sp)

    def text(self) -> str:
        return self._label.text()

    def setText(self, text: str) -> None:
        self._label.setText(text)
        self.updateGeometry()

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, w: int) -> int:
        return max(self.style().pixelMetric(self.style().PixelMetric.PM_IndicatorHeight) + 4,
                   self._label.heightForWidth(max(40, w - self._indent)))

    def sizeHint(self) -> QSize:
        hint = self._label.sizeHint()
        return QSize(hint.width() + self._indent, self.heightForWidth(hint.width() + self._indent))

    def minimumSizeHint(self) -> QSize:
        return QSize(min(220, self.sizeHint().width()), self.heightForWidth(220))

    def resizeEvent(self, e: Any) -> None:
        self._label.setGeometry(self._indent, 1, max(40, self.width() - self._indent), self.height() - 2)
        super().resizeEvent(e)

    def hitButton(self, pos: Any) -> bool:
        return bool(self.rect().contains(pos))  # the whole row, text included, toggles it


MOD_ORDER = (("ctrl", "Ctrl"), ("alt", "Alt"), ("shift", "Shift"), ("super", "Meta"))


def accel_to_seq(accel: str) -> str:
    """``"<Ctrl><Alt>s"`` → ``"Ctrl+Alt+S"`` (a QKeySequence string); "" if it cannot be read."""
    from callsubs.hotkeys import parse_accel

    try:
        mods, key = parse_accel(accel)
    except ValueError:
        return ""
    names = [qt for m, qt in MOD_ORDER if m in mods]
    return "+".join([*names, key.upper() if len(key) == 1 else key.capitalize()])


def seq_to_accel(seq: str) -> str:
    """``"Ctrl+Alt+S"`` → ``"<Ctrl><Alt>s"``."""
    parts = [x for x in seq.split("+") if x] if seq not in ("+", "") else []
    if seq.endswith("++"):
        parts.append("plus")
    if not parts:
        return ""
    *mods, key = parts
    tags = {"Ctrl": "<Ctrl>", "Alt": "<Alt>", "Shift": "<Shift>", "Meta": "<Super>"}
    return "".join(tags[m] for m in mods if m in tags) + (key.lower() if len(key) == 1 else key)


class HotkeyEdit(QWidget):
    """Click and press the keys (DL-90) instead of typing ``<Ctrl><Alt>1``; a clear button next to it."""

    changed = Signal(str)  # the accelerator ("" = none)

    def __init__(self, tr: Callable[..., str], parent: QWidget | None = None) -> None:
        from PySide6.QtWidgets import QKeySequenceEdit

        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        self.edit = QKeySequenceEdit()
        self.edit.setMaximumSequenceLength(1)
        self.edit.setToolTip(tr("Click and press the keys"))
        self.clear = QPushButton(tr("Clear"))
        self.clear.clicked.connect(lambda: self.set_value("", emit=True))
        self.note = QLabel()
        self.note.setObjectName("hint")
        h.addWidget(self.edit, 1)
        h.addWidget(self.clear)
        self.tr_ = tr
        self.edit.editingFinished.connect(self._finished)
        self.value = ""

    def set_value(self, accel: str, emit: bool = False) -> None:
        from PySide6.QtGui import QKeySequence

        self.value = accel
        self.edit.blockSignals(True)
        self.edit.setKeySequence(QKeySequence(accel_to_seq(accel)) if accel else QKeySequence())
        self.edit.blockSignals(False)
        if emit:
            self.changed.emit(accel)

    def _finished(self) -> None:
        from PySide6.QtGui import QKeySequence

        seq = self.edit.keySequence().toString(QKeySequence.SequenceFormat.PortableText)
        accel = seq_to_accel(seq)
        if accel and not any(t in accel for t in ("<Ctrl>", "<Alt>", "<Super>")):
            self.set_value(self.value)  # a plain key would steal normal typing: refused
            self.setToolTip(self.tr_("Use at least Ctrl, Alt or Super"))
            return
        if accel != self.value:
            self.set_value(accel, emit=True)


class Segmented(QWidget):
    """A row of mutually exclusive buttons (display mode); ``changed(value)``."""

    changed = Signal(str)

    def __init__(self, items: list[tuple[str, str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        self.group = QButtonGroup(self)
        self.buttons: dict[str, QPushButton] = {}
        for i, (value, text, tip) in enumerate(items):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setObjectName("segFirst" if i == 0 else "segLast" if i == len(items) - 1 else "segMid")
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            b.clicked.connect(lambda _c=False, v=value: self.changed.emit(v))
            self.group.addButton(b)
            self.buttons[value] = b
            h.addWidget(b)

    def set_value(self, value: str) -> None:
        b = self.buttons.get(value)
        if b is not None:
            b.setChecked(True)


class ColorButton(QPushButton):
    changed = Signal(str)

    def __init__(self, color: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(64, 28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.color = color
        self.clicked.connect(self._pick)
        self._paint()

    def set_color(self, color: str) -> None:
        self.color = color
        self._paint()

    def _paint(self) -> None:
        self.setStyleSheet(f"QPushButton {{ background: {self.color}; border: 1px solid #00000090;"
                           " border-radius: 6px; }")
        self.setToolTip(self.color)

    def _pick(self) -> None:
        c = QColorDialog.getColor(QColor(self.color), self, options=QColorDialog.ColorDialogOption.ShowAlphaChannel)
        if c.isValid():
            self.set_color(c.name(QColor.NameFormat.HexRgb))
            self.changed.emit(self.color)


def dot(color: str, size: int = 10) -> str:
    """A colour mark for rich text — a swatch, not a glyph (DL-88)."""
    from callsubs.gui.icons import swatch_html

    return swatch_html(color, size)


class StepList(QWidget):
    """Start-up steps from ``ctl status``: a drawn status icon + "Speech recognition: loading the model   1.9 s"
    (DL-88: icons are drawn, not emoji / pictographic characters)."""

    def __init__(self, tr: Callable[..., str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tr_ = tr
        self.v = QVBoxLayout(self)
        self.v.setContentsMargins(0, 0, 0, 0)
        self.v.setSpacing(3)
        self.rows: list[tuple[QWidget, QLabel, QLabel]] = []

    def set_steps(self, steps: list[dict[str, Any]], warnings: list[str]) -> None:
        from callsubs.gui.icons import status

        items: list[tuple[str, str, str]] = []  # (icon kind, colour, rich text)
        for s in steps:
            state = str(s.get("state"))
            kind, color = {"done": ("done", OK), "running": ("running", WARN), "error": ("error", BAD),
                           "skipped": ("skipped", MUTED)}.get(state, ("pending", MUTED))
            right = ""
            if state == "done" and s.get("ms") is not None:
                right = f"{float(s['ms']) / 1000:.1f} s"
            elif state == "skipped":
                right = self.tr_("skipped")
            elif state == "error":
                right = str(s.get("detail") or "")[:80]
            elif state == "pending":
                right = self.tr_("waiting")
            detail = f" <span style='color:{MUTED}'>· {s['detail']}</span>" \
                if s.get("detail") and state in ("running", "done") else ""
            items.append((kind, color, f"{s['label']}{detail}<span style='color:{MUTED}'>&nbsp;&nbsp;{right}</span>"))
        items += [("warning", WARN, w) for w in warnings]
        while len(self.rows) < len(items):
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(8)
            icon, text = QLabel(), QLabel()
            text.setTextFormat(Qt.TextFormat.RichText)
            h.addWidget(icon)
            h.addWidget(text, 1)
            self.v.addWidget(row)
            self.rows.append((row, icon, text))
        for i, (row, icon, text) in enumerate(self.rows):
            row.setVisible(i < len(items))
            if i < len(items):
                kind, color, html = items[i]
                icon.setPixmap(status(kind, color, 14))
                icon.setProperty("kind", kind)
                text.setText(html)


class LevelMeter(QWidget):
    """Input level in dBFS (−60…0) as a thin bar; green while the VAD hears speech."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(8)
        self.setMinimumWidth(120)
        self.db = -120.0
        self.speech = False

    def set_level(self, db: float, speech: bool) -> None:
        self.db, self.speech = db, speech
        self.update()

    def paintEvent(self, _e: object) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0, 0, self.width(), self.height())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self.palette().color(QPalette.ColorRole.Mid))
        p.drawRoundedRect(r, 4, 4)
        frac = max(0.0, min(1.0, (self.db + 60) / 60))
        if frac > 0:
            p.setBrush(QColor(OK if self.speech else ACCENT))
            p.drawRoundedRect(QRectF(0, 0, r.width() * frac, r.height()), 4, 4)
        p.end()
