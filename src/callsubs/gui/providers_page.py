"""Control panel page "Services (API)": third-party engines any stage of any lane can use
(``[providers.<name>]``, DL-49). Keys go to a 0600 key file, never into config.toml."""

from __future__ import annotations

import asyncio
import re
import threading
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from callsubs.config import Config, ProviderConfig, provider_ref
from callsubs.gui.widgets import BAD, MUTED, OK, Card

# ready-made starting points: (title, name, kind, base_url, model, key_env)
PRESETS: list[tuple[str, str, str, str, str, str]] = [
    ("OpenAI — LLM (chat)", "openai", "openai-chat", "https://api.openai.com/v1", "gpt-4o-mini", "OPENAI_API_KEY"),
    ("OpenRouter — any LLM", "openrouter", "openai-chat", "https://openrouter.ai/api/v1", "openai/gpt-4o-mini",
     "OPENROUTER_API_KEY"),
    ("DeepSeek", "deepseek", "openai-chat", "https://api.deepseek.com/v1", "deepseek-chat", "DEEPSEEK_API_KEY"),
    ("Ollama (local)", "ollama", "openai-chat", "http://127.0.0.1:11434/v1", "qwen2.5:7b", ""),
    ("LM Studio (local)", "lmstudio", "openai-chat", "http://127.0.0.1:1234/v1", "", ""),
    ("DeepL", "deepl", "deepl", "", "", "DEEPL_AUTH_KEY"),
    ("OpenAI — speech recognition (Whisper)", "openai-asr", "openai-asr", "https://api.openai.com/v1", "whisper-1",
     "OPENAI_API_KEY"),
    ("Groq — speech recognition (Whisper)", "groq-asr", "openai-asr", "https://api.groq.com/openai/v1",
     "whisper-large-v3-turbo", "GROQ_API_KEY"),
    ("faster-whisper-server / speaches (local)", "local-whisper", "openai-asr", "http://127.0.0.1:8000/v1",
     "Systran/faster-whisper-large-v3", ""),
    ("OpenAI — speech synthesis", "openai-tts", "openai-tts", "https://api.openai.com/v1", "gpt-4o-mini-tts",
     "OPENAI_API_KEY"),
    ("Kokoro-FastAPI (local speech synthesis)", "kokoro", "openai-tts", "http://127.0.0.1:8880/v1", "kokoro", ""),
    ("Own voice server (XTTS / F5 / openedai-speech, OpenAI-compatible)", "my-voice", "openai-tts",
     "http://127.0.0.1:8000/v1", "tts-1", ""),
    ("Empty", "custom", "openai-chat", "", "", ""),
]
KINDS = [("openai-chat", "LLM (OpenAI-compatible chat)"), ("deepl", "DeepL"),
         ("openai-asr", "Speech recognition (OpenAI-compatible)"),
         ("openai-tts", "Speech synthesis (OpenAI-compatible /audio/speech)")]


class _Bridge(QObject):
    done = Signal(str, bool, str)


class ProvidersPage(QWidget):
    def __init__(self, cfg: Config, tr: Callable[..., str], changed: Callable[[], None],
                 rebuild_engines: Callable[[], None]) -> None:
        super().__init__()
        self.cfg = cfg
        self.t = tr
        self.changed = changed
        self.rebuild_engines = rebuild_engines
        self.bridge = _Bridge()
        self.bridge.done.connect(self._probe_done)
        v = QVBoxLayout(self)
        v.setContentsMargins(20, 16, 20, 20)
        v.setSpacing(14)
        intro = QLabel(tr("Any stage of any lane (recognition, fast or careful translation) can use one of these "
                          "services: choose it in «Input & output». Speech or text then goes to that service."))
        intro.setWordWrap(True)
        intro.setObjectName("hint")
        v.addWidget(intro)
        card = Card(tr("Services (API)"))
        row = QHBoxLayout()
        self.list = QListWidget()
        self.list.setFixedWidth(220)
        self.list.currentTextChanged.connect(self._select)
        row.addWidget(self.list)
        form_box = QWidget()
        self.form = QFormLayout(form_box)
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.kind = QComboBox()
        for k, name in KINDS:
            self.kind.addItem(tr(name), k)
        self.kind.currentIndexChanged.connect(lambda _i: self._kind_rows())
        self.url = QLineEdit()
        self.url.setPlaceholderText("https://api.openai.com/v1")
        self.model = QLineEdit()
        self.key_env = QLineEdit()
        self.key_env.setPlaceholderText("OPENAI_API_KEY")
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText(tr("paste to save into a private key file"))
        self.key_state = QLabel()
        self.key_state.setWordWrap(True)
        self.key_state.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.temp = QDoubleSpinBox()
        self.temp.setRange(0, 2)
        self.temp.setSingleStep(0.1)
        self.timeout = QDoubleSpinBox()
        self.timeout.setRange(1, 300)
        self.step = QDoubleSpinBox()
        self.step.setRange(0, 30)
        self.step.setSingleStep(0.5)
        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText(tr("Own instructions (optional); {lang} = the target language"))
        self.prompt.setFixedHeight(80)
        self.form.addRow(tr("Type"), self.kind)
        self.form.addRow(tr("Address (base URL)"), self.url)
        self.form.addRow(tr("Model"), self.model)
        self.form.addRow(tr("Key from environment variable"), self.key_env)
        self.form.addRow(tr("API key"), self.key)
        self.form.addRow("", self.key_state)
        self.form.addRow(tr("Temperature"), self.temp)
        self.form.addRow(tr("Timeout, s"), self.timeout)
        self.step_label = QLabel(tr("Live words: re-send the phrase every, s (0 = finals only)"))
        self.step_label.setWordWrap(True)
        self.form.addRow(self.step_label, self.step)
        self.form.addRow(tr("Instructions"), self.prompt)
        buttons = QHBoxLayout()
        self.save_btn = QPushButton(tr("Save"))
        self.save_btn.clicked.connect(self._save)
        self.probe_btn = QPushButton(tr("Check"))
        self.probe_btn.clicked.connect(self._probe)
        self.del_btn = QPushButton(tr("Delete"))
        self.del_btn.clicked.connect(self._delete)
        buttons.addWidget(self.save_btn)
        buttons.addWidget(self.probe_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.del_btn)
        self.form.addRow(buttons)
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextFormat(Qt.TextFormat.RichText)
        self.form.addRow(self.result)
        row.addWidget(form_box, 1)
        card.add(row)
        add = QPushButton(tr("Add a service…"))
        menu = QMenu(add)
        for title, name, kind, url, model, env in PRESETS:
            a = menu.addAction(tr(title))
            a.triggered.connect(lambda _c=False, p=(name, kind, url, model, env): self._add(*p))
        add.setMenu(menu)
        card.add(add)
        v.addWidget(card)
        v.addStretch(1)
        self.form_box = form_box
        self.refresh()

    # ------------------------------------------------------------------ list

    def refresh(self, select: str | None = None) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for name in sorted(self.cfg.providers):
            self.list.addItem(name)
        if not self.cfg.providers:  # an empty state that says what to do (DL-90)
            from PySide6.QtCore import Qt
            from PySide6.QtWidgets import QListWidgetItem

            hint = QListWidgetItem(self.t("No services yet — add one with the button below"))
            hint.setFlags(Qt.ItemFlag.NoItemFlags)
            self.list.addItem(hint)
        self.list.blockSignals(False)
        names = sorted(self.cfg.providers)
        target = select if select in names else (names[0] if names else None)
        self.form_box.setEnabled(target is not None)
        if target is not None:
            self.list.setCurrentRow(names.index(target))
            self._select(target)

    def current(self) -> str | None:
        it = self.list.currentItem()
        return it.text() if it is not None else None

    def _select(self, name: str) -> None:
        from callsubs.mt.providers import key_path, provider_key

        p = self.cfg.providers.get(name)
        if p is None:
            return
        self.kind.setCurrentIndex(max(0, self.kind.findData(p.kind)))
        self.url.setText(p.base_url)
        self.model.setText(p.model)
        self.key_env.setText(p.key_env)
        self.key.clear()
        has = provider_key(name, p) is not None
        self.key_state.setText(f"<span style='color:{OK if has else MUTED}'>"
                               + (self.t("key found") if has else self.t("no key")) + f"</span> · {key_path(name, p)}")
        self.temp.setValue(p.temperature)
        self.timeout.setValue(p.timeout_sec)
        self.step.setValue(p.partial_step_sec)
        self.prompt.setPlainText(p.prompt)
        self.result.clear()
        self._kind_rows()

    def _kind_rows(self) -> None:
        kind = self.kind.currentData()
        self.form.setRowVisible(self.step, kind == "openai-asr")
        self.form.setRowVisible(self.temp, kind == "openai-chat")
        self.form.setRowVisible(self.prompt, kind != "deepl")
        self.form.setRowVisible(self.model, kind != "deepl")

    # ------------------------------------------------------------------ edit

    def _add(self, name: str, kind: str, url: str, model: str, env: str) -> None:
        base = name
        n = 2
        while name in self.cfg.providers:
            name = f"{base}-{n}"
            n += 1
        name, ok = QInputDialog.getText(self, self.t("Add a service…"), self.t("Name"), text=name)
        name = name.strip().lower()
        if not ok or not name:
            return
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,31}", name) or name in self.cfg.providers:
            self.result.setText(f"<span style='color:{BAD}'>{self.t('Invalid name')}</span>")
            return
        prov = ProviderConfig(kind=kind, base_url=url, model=model, key_env=env)
        self.cfg.providers = {**self.cfg.providers, name: prov}
        self.changed()
        self.rebuild_engines()
        self.refresh(name)

    def _save(self) -> None:
        name = self.current()
        if name is None:
            return
        try:
            prov = ProviderConfig(kind=self.kind.currentData(), base_url=self.url.text().strip(),
                                  model=self.model.text().strip(), key_env=self.key_env.text().strip(),
                                  key_file=self.cfg.providers[name].key_file, temperature=self.temp.value(),
                                  timeout_sec=self.timeout.value(), prompt=self.prompt.toPlainText().strip(),
                                  partial_step_sec=self.step.value())
            self.cfg.providers = {**self.cfg.providers, name: prov}
        except ValidationError as e:
            self.result.setText(f"<span style='color:{BAD}'>{str(e).splitlines()[-1][:200]}</span>")
            return
        if self.key.text().strip():
            from callsubs.mt.providers import save_key

            save_key(name, prov, self.key.text())
            self.key.clear()
        self.changed()
        self.rebuild_engines()
        self._select(name)
        self.result.setText(f"<span style='color:{OK}'>{self.t('Saved')}</span>")

    def _delete(self) -> None:
        name = self.current()
        if name is None:
            return
        users = [f"{ln}.{st}" for ln in ("incoming", "outgoing") for st in ("asr", "fast", "careful")
                 if provider_ref(getattr(self.cfg.lanes.lane(ln), st)) == name]
        users += [f"dub.{ln}" for ln in ("incoming", "outgoing")
                  if provider_ref(self.cfg.dub.lane(ln).engine) == name]
        if users:
            self.result.setText(f"<span style='color:{BAD}'>{self.t('Used by')}: {', '.join(users)}</span>")
            return
        rest = dict(self.cfg.providers)
        rest.pop(name, None)
        self.cfg.providers = rest
        self.changed()
        self.rebuild_engines()
        self.refresh()

    # ------------------------------------------------------------------ check

    def _probe(self) -> None:
        name = self.current()
        if name is None:
            return
        self._save()
        prov = self.cfg.providers[name]
        self.result.setText(f"<span style='color:{MUTED}'>{self.t('Checking…')}</span>")
        self.probe_btn.setEnabled(False)

        def work() -> None:
            from callsubs.mt.providers import probe

            try:
                ok, msg = asyncio.run(probe(name, prov))
            except Exception as e:
                ok, msg = False, str(e)[:200]
            self.bridge.done.emit(name, ok, msg)

        threading.Thread(target=work, daemon=True).start()

    def _probe_done(self, name: str, ok: bool, msg: str) -> None:
        self.probe_btn.setEnabled(True)
        import html

        color = OK if ok else BAD
        word = self.t("Connected") if ok else self.t("Failed")
        self.result.setText(f"<span style='color:{color}; font-weight:600'>{word}:</span> {html.escape(msg)}")


def _clone_voices() -> list[Any]:
    from callsubs.voice_profiles import list_profiles

    try:
        return list_profiles()
    except OSError:
        return []


def engine_items(cfg: Config, stage: str, tr: Callable[..., str]) -> list[tuple[Any, str]]:
    """Choices for an engine combo of one stage, including the matching services."""
    base: dict[str, list[tuple[str, str]]] = {
        "asr": [("default", "As in «Recognition»"), ("auto", "Automatic"), ("sherpa-nemotron", "Nemotron (local)"),
                ("whisper-chunked", "Whisper (local, faster-whisper)"), ("nemo-gpu", "NeMo on the GPU (local)")],
        "fast": [("default", "As in «Translation»"), ("local", "Local (Hy-MT2) — fast, free, private"),
                 ("none", "None — subtitles only"), ("hybrid", "Hybrid: local + Claude for finals"),
                 ("claude-cli", "Claude session (claude CLI)"), ("claude-api", "Claude API (key)"), ("auto", "Auto")],
        "tts": [("auto", "Local voice for the language (Piper)"), ("piper", "Piper voice chosen below"),
                *[(f"clone:{p.name}", f"{tr('My voice')}: {p.name}") for p in _clone_voices()],
                ("command", "External program (text in, WAV out)"), ("plugin", "My own Python plugin")],
        "careful": [("default", "As in «Translation»"), ("off", "Off"), ("auto", "Auto"),
                    ("local", "Same local model with more context"),
                    ("assist", "Suggestion model (Qwen3-4B) as editor"),
                    ("claude-cli", "Claude session (subscription)"), ("claude-api", "Claude API (key)")],
    }
    kinds = {"asr": ("openai-asr",), "fast": ("openai-chat", "deepl"), "careful": ("openai-chat", "deepl"),
             "tts": ("openai-tts",)}[stage]
    items: list[tuple[Any, str]] = [(v, tr(text)) for v, text in base[stage]]
    for name, p in sorted(cfg.providers.items()):
        if p.kind in kinds:
            items.append((f"provider:{name}", f"{tr('Service')}: {name} ({p.model or p.kind})"))
    return items
