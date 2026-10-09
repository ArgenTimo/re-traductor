"""Launcher window (DESIGN §8): languages with ⇄, devices/applications, outgoing on/off,
translator; "Start" saves the choice to config.toml and returns the new Config."""

from __future__ import annotations

import os
from pathlib import Path

from callsubs.config import Config, save_config

LANGS = [("en", "English"), ("ru", "Русский"), ("uk", "Українська"), ("de", "Deutsch"), ("fr", "Français"),
         ("es", "Español"), ("it", "Italiano"), ("pt", "Português"), ("pl", "Polski"), ("cs", "Čeština"),
         ("nl", "Nederlands"), ("tr", "Türkçe"), ("ar", "العربية"), ("hi", "हिन्दी"), ("ja", "日本語"),
         ("ko", "한국어"), ("zh", "中文"), ("vi", "Tiếng Việt")]
TRANSLATORS = [("local", "Local (Hy-MT2) — fast, free"), ("none", "No translation — subtitles only"),
               ("auto", "Auto"), ("hybrid", "Hybrid: local + Claude"),
               ("claude-cli", "Claude session (claude CLI)"), ("claude-api", "Claude API (key)")]
FADES = [(0.0, "Never — keep everything on screen"), (30.0, "After 30 s of silence"),
         (15.0, "After 15 s of silence"), (6.0, "After 6 s of silence"), (3.0, "After 3 s of silence")]
SCOPES = [("sentence", "Last sentence"), ("utterance", "Since the last pause"),
          ("turn", "Whole turn (until I speak)")]


def run_launcher(cfg: Config, config_path: Path | None) -> Config | None:
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb" if os.environ.get("DISPLAY") else "wayland")
    from PySide6.QtGui import QGuiApplication, QIcon
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QFormLayout,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QWidget,
    )

    from callsubs.audio.devices import list_devices_sync

    QGuiApplication.setApplicationName("callsubs")
    QGuiApplication.setDesktopFileName("callsubs")  # WM_CLASS / app id → matches callsubs.desktop for docks
    app = QApplication.instance() or QApplication(["callsubs"])
    QApplication.setWindowIcon(QIcon.fromTheme("callsubs"))
    devs = list_devices_sync()
    dlg = QDialog()
    dlg.setWindowTitle("CallSubs")
    form = QFormLayout(dlg)

    def lang_combo(value: str) -> QComboBox:
        c = QComboBox()
        for code, name in LANGS:
            c.addItem(f"{name} ({code})", code)
        if c.findData(value) < 0:
            c.addItem(value, value)
        c.setCurrentIndex(c.findData(value))
        return c

    their, mine = lang_combo(cfg.session.their), lang_combo(cfg.session.mine)
    their.insertItem(0, "Auto-detect (auto)", "auto")
    if cfg.session.their == "auto":
        their.setCurrentIndex(0)
    swap = QPushButton("⇄")
    swap.setFixedWidth(40)
    swap.setToolTip("swap languages")

    def do_swap() -> None:
        a, b = their.currentIndex(), mine.currentIndex()
        their.setCurrentIndex(b)
        mine.setCurrentIndex(a)

    swap.clicked.connect(do_swap)
    row = QWidget()
    h = QHBoxLayout(row)
    h.setContentsMargins(0, 0, 0, 0)
    h.addWidget(QLabel("They speak"))
    h.addWidget(their, 1)
    h.addWidget(swap)
    h.addWidget(QLabel("I speak"))
    h.addWidget(mine, 1)
    form.addRow(row)

    src = QComboBox()
    src.addItem(f"Default output ({devs.default_sink or 'system'})", "default")
    for d in devs.sinks:
        src.addItem(f"Output: {d.description}", d.name)
    for a in devs.apps:
        src.addItem(f"Only this app: {a.app_name} — {a.media_name[:40]}", f"app:{a.app_name}")
    if src.findData(cfg.audio.incoming_source) < 0:
        src.addItem(cfg.audio.incoming_source, cfg.audio.incoming_source)
    src.setCurrentIndex(src.findData(cfg.audio.incoming_source))
    form.addRow("Their voice from", src)

    mic = QComboBox()
    mic.addItem(f"Default microphone ({devs.default_source or 'system'})", "default")
    for d in devs.sources:
        if not d.name.endswith(".monitor"):
            mic.addItem(d.description, d.name)
    if mic.findData(cfg.audio.mic) < 0:
        mic.addItem(cfg.audio.mic, cfg.audio.mic)
    mic.setCurrentIndex(mic.findData(cfg.audio.mic))
    form.addRow("My microphone", mic)

    outgoing = QCheckBox("Translate my speech for the other side")
    outgoing.setChecked(cfg.session.outgoing_enabled)
    outgoing.toggled.connect(mic.setEnabled)
    mic.setEnabled(cfg.session.outgoing_enabled)
    form.addRow(outgoing)

    tr = QComboBox()
    for code, name in TRANSLATORS:
        tr.addItem(name, code)
    tr.setCurrentIndex(max(0, tr.findData(cfg.mt.backend)))
    form.addRow("Translator", tr)

    sc = QComboBox()
    for code, name in SCOPES:
        sc.addItem(name, code)
    sc.setCurrentIndex(max(0, sc.findData(cfg.overlay.incoming.scope)))
    form.addRow("Show on screen", sc)

    fade = QComboBox()
    for sec, name in FADES:
        fade.addItem(name, sec)
    if fade.findData(cfg.segment.fade_after_sec) < 0:
        fade.addItem(f"After {cfg.segment.fade_after_sec:g} s of silence", cfg.segment.fade_after_sec)
    fade.setCurrentIndex(fade.findData(cfg.segment.fade_after_sec))
    form.addRow("Subtitles disappear", fade)

    assist = QCheckBox("Reply suggestions (local, visible only to me)")
    assist.setChecked(cfg.assist.enabled)
    form.addRow(assist)

    hint = QLabel("Hotkeys: Ctrl+Alt+1 / Ctrl+Alt+2 toggle lanes, Ctrl+Alt+H hide everything, "
                  "Ctrl+Alt+S screen-sharing preset, Ctrl+Alt+L sentence/utterance/turn, Ctrl+Alt+A suggestions, "
                  "Ctrl+Alt+P pause, Ctrl+Alt+Q quit. Headphones avoid echo.")
    hint.setWordWrap(True)
    form.addRow(hint)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
    start = buttons.addButton("Start", QDialogButtonBox.ButtonRole.AcceptRole)
    start.setDefault(True)
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return None
    new = cfg.model_copy(deep=True)
    new.session.their = str(their.currentData())
    new.session.mine = str(mine.currentData())
    new.session.outgoing_enabled = outgoing.isChecked()
    new.audio.incoming_source = str(src.currentData())
    new.audio.mic = str(mic.currentData())
    new.mt.backend = tr.currentData()
    new.overlay.incoming.scope = sc.currentData()
    new.segment.fade_after_sec = float(fade.currentData())
    new.assist.enabled = assist.isChecked()
    save_config(new, config_path)
    app.processEvents()
    return new
