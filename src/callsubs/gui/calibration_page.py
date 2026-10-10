"""Control panel page "Voice calibration" (DL-63): install the cloning engine, record a sample of my
voice (or take one from the computer's sound / my collected samples), check the transcript, save
it as a voice and use it for dubbing (``clone:<name>``)."""

from __future__ import annotations

import asyncio
import shutil
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from callsubs.config import Config
from callsubs.gui.widgets import BAD, MUTED, OK, Card


class _Bridge(QObject):
    status = Signal(str, str)  # (text, colour)
    recorded = Signal(str)  # transcript
    installed = Signal(bool)
    voices = Signal()


def _run_bg(coro_fn: Callable[[], Any], on_error: Callable[[str], None]) -> None:
    def work() -> None:
        try:
            asyncio.run(coro_fn())
        except Exception as e:
            on_error(str(e)[:300])

    threading.Thread(target=work, daemon=True).start()


class CalibrationPage(QWidget):
    def __init__(self, cfg: Config, tr: Callable[..., str], use_voice: Callable[[str, str], None]) -> None:
        super().__init__()
        from callsubs.voice_profiles import PROMPTS

        self.cfg = cfg
        self.t = tr
        self.use_voice = use_voice
        self.prompts = PROMPTS
        self._pcm: tuple[np.ndarray, int] | None = None
        self.b = _Bridge()
        self.b.status.connect(self._set_status)
        self.b.recorded.connect(self._recorded)
        self.b.installed.connect(lambda ok: self._refresh_engine())
        self.b.voices.connect(self._fill_voices)
        v = QVBoxLayout(self)
        v.setContentsMargins(20, 16, 20, 20)
        v.setSpacing(14)

        # ---- engine
        eng = Card(tr("Voice cloning engine"))
        eng.add(self._hint(tr("Qwen3-TTS 0.6B (Apache-2.0): a voice from a 5–20 s sample, no training run. Languages: "
                              "Russian, English, Spanish, German, French, Italian, Portuguese, Chinese, Japanese, "
                              "Korean. Runs on the NVIDIA GPU, a little faster than real time on this laptop; Piper "
                              "voices stay the fastest.")))
        row = QHBoxLayout()
        self.engine_state = QLabel()
        self.engine_state.setTextFormat(Qt.TextFormat.RichText)
        row.addWidget(self.engine_state, 1)
        self.install_btn = QPushButton(tr("Install (~6 GB)"))
        self.install_btn.clicked.connect(self._install)
        row.addWidget(self.install_btn)
        eng.add(row)
        v.addWidget(eng)

        # ---- new voice
        new = Card(tr("New voice"))
        f = QFormLayout()
        new.add(f)
        self.name = QLineEdit()
        self.name.setPlaceholderText(tr("e.g. My voice"))
        f.addRow(tr("Name"), self.name)
        self.lang = QComboBox()
        from callsubs.tts.clone import LANGUAGES

        for code in LANGUAGES:
            self.lang.addItem(code, code)
        mine = cfg.session.mine.split("-")[0]
        self.lang.setCurrentIndex(max(0, self.lang.findData(mine)))
        self.lang.currentIndexChanged.connect(lambda _i: self._prompt())
        f.addRow(tr("Language of the sample"), self.lang)
        self.source = QComboBox()
        for value, text in (("mic", "Microphone: I read the text below"),
                            ("computer", "The computer's sound (a video, a call — for tests)"),
                            ("collected", "My collected voice samples (section «Dubbing»)")):
            self.source.addItem(tr(text), value)
        self.source.currentIndexChanged.connect(lambda _i: self._prompt())
        f.addRow(tr("Sample from"), self.source)
        self.seconds = QSpinBox()
        self.seconds.setRange(5, 30)
        self.seconds.setValue(12)
        self.seconds.setSuffix(" s")
        f.addRow(tr("Length"), self.seconds)
        self.read_text = QPlainTextEdit()
        self.read_text.setReadOnly(True)
        self.read_text.setFixedHeight(70)
        f.addRow(tr("Read aloud"), self.read_text)
        rec_row = QHBoxLayout()
        self.rec_btn = QPushButton(tr("Record"))
        self.rec_btn.clicked.connect(self._record)
        rec_row.addWidget(self.rec_btn)
        rec_row.addStretch(1)
        f.addRow(rec_row)
        self.transcript = QPlainTextEdit()
        self.transcript.setPlaceholderText(tr("What is said in the sample (filled in automatically; correct it)"))
        self.transcript.setFixedHeight(70)
        f.addRow(tr("Transcript"), self.transcript)
        save_row = QHBoxLayout()
        self.save_btn = QPushButton(tr("Save the voice"))
        self.save_btn.clicked.connect(self._save)
        self.save_btn.setEnabled(False)
        save_row.addWidget(self.save_btn)
        save_row.addStretch(1)
        f.addRow(save_row)
        new.add(self._hint(tr("A clean sample matters most: one speaker, no music, a quiet room, natural speech. "
                              "Clone only your own voice or one you are allowed to use.")))
        v.addWidget(new)

        # ---- my voices
        mv = Card(tr("My voices"))
        self.voice_list = QListWidget()
        self.voice_list.setFixedHeight(120)
        mv.add(self.voice_list)
        btns = QHBoxLayout()
        for text, fn in (("Listen", self._listen), ("Use for lane 1", lambda: self._use("incoming")),
                         ("Use for lane 2", lambda: self._use("outgoing")), ("Delete", self._delete)):
            b = QPushButton(tr(text))
            b.clicked.connect(fn)
            btns.addWidget(b)
        btns.addStretch(1)
        mv.add(btns)
        v.addWidget(mv)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(self.status)
        v.addStretch(1)
        self._prompt()
        self._refresh_engine()
        self._fill_voices()

    # ------------------------------------------------------------------ helpers

    def _hint(self, text: str) -> QLabel:
        lab = QLabel(text)
        lab.setObjectName("hint")
        lab.setWordWrap(True)
        return lab

    def _set_status(self, text: str, color: str) -> None:
        import html

        self.status.setText(f"<span style='color:{color}'>{html.escape(text)}</span>")
        if color != MUTED:
            self.rec_btn.setEnabled(True)
            self.install_btn.setEnabled(True)

    def _say(self, text: str, color: str = MUTED) -> None:
        self.b.status.emit(text, color)

    def _prompt(self) -> None:
        lang = str(self.lang.currentData())
        self.read_text.setPlainText(self.prompts.get(lang, self.prompts["en"]))
        self.read_text.setEnabled(self.source.currentData() == "mic")

    def _refresh_engine(self) -> None:
        from callsubs.tts.clone import installed, venv_dir

        ok = installed()
        self.engine_state.setText(f"<span style='color:{OK if ok else MUTED}'>"
                                  + (self.t("installed") if ok else self.t("not installed"))
                                  + f"</span> · {venv_dir()}")
        self.install_btn.setText(self.t("Reinstall") if ok else self.t("Install (~6 GB)"))

    def _fill_voices(self) -> None:
        from callsubs.voice_profiles import list_profiles

        self.voice_list.clear()
        for p in list_profiles():
            self.voice_list.addItem(f"{p.name} — {p.lang}, {p.seconds:.0f} s, {self.t(p.source)}")
            self.voice_list.item(self.voice_list.count() - 1).setData(Qt.ItemDataRole.UserRole, (p.name, p.lang))

    def _selected(self) -> tuple[str, str] | None:
        it = self.voice_list.currentItem()
        if it is None:
            return None
        name, lang = it.data(Qt.ItemDataRole.UserRole)
        return str(name), str(lang)

    # ------------------------------------------------------------------ actions

    def _install(self) -> None:
        from callsubs.tts.clone import install

        self.install_btn.setEnabled(False)
        self._say(self.t("Installing… (several GB, can take a few minutes)"))

        async def go() -> None:
            await install(lambda m: self._say(m))
            self._say(self.t("The voice cloning engine is installed"), OK)
            self.b.installed.emit(True)

        _run_bg(go, lambda e: self._say(e, BAD))

    def _record(self) -> None:
        from callsubs.voice_profiles import best_collected_clip, record, wav_bytes

        src = str(self.source.currentData())
        lang = str(self.lang.currentData())
        secs = float(self.seconds.value())
        self.rec_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        if src == "collected":
            clip = best_collected_clip(lang, secs)
            if clip is None:
                self._say(self.t("No collected samples yet: switch on «Collect samples of my voice» in «Dubbing»"),
                          BAD)
                return
            self._pcm = (clip[0], clip[1])
            self.b.recorded.emit(clip[2])
            self._say(self.t("Taken from the collected samples"), OK)
            return
        self._say(self.t("Recording {n} s… speak now" if src == "mic" else "Recording {n} s of the computer's sound…",
                         n=int(secs)))

        async def go() -> None:
            pcm, rate = await record(src, secs)
            self._pcm = (pcm, rate)
            self._say(self.t("Recognising the sample…"))
            with tempfile.TemporaryDirectory() as tmp:
                wav = Path(tmp) / "sample.wav"
                wav.write_bytes(wav_bytes(pcm, rate))
                p = await asyncio.create_subprocess_exec(
                    sys.executable, "-m", "callsubs", "transcribe", str(wav), "--lang", lang,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
                out, _ = await p.communicate()
            text = out.decode(errors="replace").strip().splitlines()[-1] if out.strip() else ""
            self.b.recorded.emit(text)
            self._say(self.t("Check the transcript, then save the voice"), OK)

        _run_bg(go, lambda e: self._say(e, BAD))

    def _recorded(self, text: str) -> None:
        self.transcript.setPlainText(text)
        self.save_btn.setEnabled(self._pcm is not None)
        self.rec_btn.setEnabled(True)

    def _save(self) -> None:
        from callsubs.voice_profiles import save_profile

        if self._pcm is None:
            return
        try:
            p = save_profile(self.name.text() or "My voice", self._pcm[0], self._pcm[1],
                             self.transcript.toPlainText(), str(self.lang.currentData()),
                             str(self.source.currentData()))
        except ValueError as e:
            self._say(str(e), BAD)
            return
        self._say(self.t("Saved the voice «{name}» ({sec:.0f} s)", name=p.name, sec=p.seconds), OK)
        self._fill_voices()

    def _listen(self) -> None:
        from callsubs.tts.clone import installed, once

        sel = self._selected()
        if sel is None:
            return
        if not installed():
            self._say(self.t("Install the voice cloning engine first"), BAD)
            return
        name, lang = sel
        sample = {"ru": "Привет! Это мой клонированный голос. Так он звучит в озвучке.",
                  "en": "Hello! This is my cloned voice. This is how it sounds when dubbing."}.get(
            lang, "Hello! This is my cloned voice.")
        self._say(self.t("Preparing the voice (the first time takes up to a minute)…"))

        async def go() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "voice.wav"
                info = await once(name, lang, sample, out)
                exe = shutil.which("paplay")
                if exe:
                    p = await asyncio.create_subprocess_exec(exe, "--client-name=callsubs-voice-preview", str(out))
                    await p.wait()
            self._say(self.t("Played") + (f" · {info}" if info else ""), OK)

        _run_bg(go, lambda e: self._say(e, BAD))

    def _use(self, lane: str) -> None:
        sel = self._selected()
        if sel is not None:
            self.use_voice(lane, sel[0])
            self._say(self.t("Lane {n} will be dubbed with «{name}» (switch dubbing on in «Dubbing»)",
                             n=1 if lane == "incoming" else 2, name=sel[0]), OK)

    def _delete(self) -> None:
        from callsubs.voice_profiles import delete_profile

        sel = self._selected()
        if sel is not None:
            delete_profile(sel[0])
            self._fill_voices()
