"""Control panel window, offscreen (``-m gui``): builds, binds settings to config.toml and
reacts to the core state."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, ClassVar

import pytest
from PySide6.QtCore import Qt

from callsubs.i18n import Tr

pytestmark = pytest.mark.gui


@pytest.fixture
def panel(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from callsubs.config import Config
    from callsubs.gui import panel as panel_mod

    monkeypatch.setattr(panel_mod.Panel, "_sources", lambda self: [("default", "Default output")])
    monkeypatch.setattr(panel_mod.Panel, "_mics", lambda self: [("default", "Default microphone")])
    app = QApplication.instance() or QApplication(["test"])
    w = panel_mod.Panel(Config(), None)
    yield w
    w.poll_timer.stop()
    w._quitting = True
    w.close()
    app.processEvents()


def test_builds_all_pages_in_a_translated_interface(panel: Any) -> None:
    assert panel.pages.count() == len(panel._row_page) == 16  # + the group headings in the sidebar
    assert panel.nav.item(0).text() == Tr("ru")("Home")
    panel.poll()  # no core running
    assert panel.core.state == "off" and not panel.switch.isChecked()
    assert Tr("ru")("Off") in panel.state_label.text()


def test_display_mode_is_saved_without_freezing_defaults(panel: Any) -> None:
    from callsubs import paths
    from callsubs.config import load_config

    panel.scope_seg.buttons["all"].click()
    panel._save_now()
    text = paths.config_file().read_text()
    assert 'scope = "all"' in text and "font_px" not in text
    assert load_config().overlay.incoming.scope == "all"


def test_subtitles_only_mode_remembers_the_engine(panel: Any) -> None:
    panel.cfg.mt.backend = "local"
    panel._last_backend = "local"
    panel.mode.buttons["none"].click()
    assert panel.cfg.mt.backend == "none"
    panel.mode.buttons["translate"].click()
    assert panel.cfg.mt.backend == "local"


def test_invalid_value_is_rejected(panel: Any) -> None:
    assert not panel._changed("vad.threshold", 5.0)
    assert panel.cfg.vad.threshold == 0.5


def test_history_renders_refined_and_fast(panel: Any) -> None:
    panel._hist = {0: {"n": 0, "src": "a", "fast": "quick", "refined": "exact", "done": True},
                   1: {"n": 1, "src": "b", "fast": "also quick", "refined": None, "done": False}}
    panel._render_history()
    html = panel.transcript.toHtml()
    assert "exact" in html and "also quick" in html and "quick</" not in html.split("exact")[0]
    assert os.environ["QT_QPA_PLATFORM"] == "offscreen"


def test_lanes_page_lists_services_and_saves_per_lane_engines(panel: Any) -> None:
    from callsubs.config import ProviderConfig, load_config

    panel.cfg.providers = {"or": ProviderConfig(kind="openai-chat", base_url="https://x/v1", model="m")}
    panel._rebuild_engines()
    fast = next(c for c, path, _ in panel._engine_combos if path == "lanes.incoming.fast")
    asr = next(c for c, path, _ in panel._engine_combos if path == "lanes.incoming.asr")
    assert fast.findData("provider:or") >= 0 and asr.findData("provider:or") < 0  # chat cannot recognise speech
    fast.setCurrentIndex(fast.findData("provider:or"))
    panel._save_now()
    cfg = load_config()
    assert cfg.lanes.incoming.fast == "provider:or" and cfg.providers["or"].model == "m"


def test_panel_hides_itself_while_sharing_if_asked(panel: Any) -> None:
    panel.show()
    panel.cfg.share_mode.panel = "hide"
    panel._apply_app_visibility({"share_mode": True})
    assert not panel.isVisible()
    panel._apply_app_visibility({"share_mode": False})
    assert panel.isVisible()


def test_broadcast_page_picks_a_source_window(panel: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs.overlay import windows

    monkeypatch.setattr(windows, "list_windows", lambda: [
        windows.WinInfo(1, "google-chrome", "Film - YouTube", 2500, 1400),
        windows.WinInfo(2, "mpv", "film.mkv", 1280, 720)])
    panel._fill_windows()
    i = next(i for i in range(panel.win_combo.count()) if panel.win_combo.itemData(i)[0] == "mpv")
    panel.win_combo.setCurrentIndex(i)
    assert panel.cfg.broadcast.window_class == "mpv" and panel.cfg.broadcast.window_id == 2
    assert windows.pick(windows.list_windows(), "google-chrome", "youtube").wid == 1
    assert windows.pick(windows.list_windows(), "", "") is None


def test_closed_source_window_is_never_replaced_by_another(panel: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs.overlay import windows, x11_qt

    wins = [windows.WinInfo(5, "google-chrome", "Film", 1280, 720)]
    monkeypatch.setattr(windows, "list_windows", lambda: list(wins))
    sent: list[dict[str, Any]] = []

    from callsubs.i18n import Tr

    class Owner:
        ru, families, windows, is_xcb = False, ("Noto Sans",), {}, True
        tr_ = Tr("en")

        class client:
            @staticmethod
            def send(m: dict[str, Any]) -> None:
                sent.append(m)

    b = x11_qt.BroadcastWindow(Owner())  # type: ignore[arg-type]
    b.configure({"enabled": True, "source": "window", "window_class": "google-chrome", "window_id": 5, "fps": 1,
                 "lanes": {}})
    b.tick()  # offscreen: the grab is empty, as if the window had been closed
    assert b.lost and b.wid is None and sent == [{"t": "broadcast_lost"}]
    wins.append(windows.WinInfo(6, "google-chrome", "Mail — private", 2560, 1400))  # a bigger window appears
    b._resolve_at = 0
    b.tick()
    assert b.wid is None and b.frame is None  # no fallback to the other window
    assert windows.resolve_source(wins, 5, "google-chrome", "") is not None
    assert windows.resolve_source(wins, 5, "firefox", "") is None  # the id now belongs to another app
    assert windows.resolve_source(wins, 9, "google-chrome", "") is None
    b._timer.stop()
    b.close()


@pytest.mark.gui
def test_interface_languages_with_flags(panel: Any) -> None:
    combo = panel._language_combo()
    codes = [combo.itemData(i) for i in range(combo.count())]
    assert codes[0] == "auto" and len(codes) == 25 and {"be", "ru", "uk", "pl", "ar"} <= set(codes)
    icon = {combo.itemData(i): combo.itemIcon(i) for i in range(combo.count())}
    assert not icon["be"].isNull() and not icon["ru"].isNull() and icon["ar"].isNull()
    img = icon["be"].pixmap(24, 16).toImage()
    top, mid = img.pixelColor(12, 2), img.pixelColor(12, 8)
    assert top.red() > 240 and top.green() > 240 and mid.red() > 180 and mid.green() < 80  # white-red-white
    img = icon["ru"].pixmap(24, 16).toImage()
    assert img.pixelColor(12, 2).green() > 240 and img.pixelColor(12, 8).blue() > 150 > img.pixelColor(12, 8).red()


@pytest.mark.gui
def test_questions_list_jumps_to_the_question(panel: Any) -> None:
    panel._hist = {0: {"n": 0, "id": 1, "src": "Why?", "fast": "Why? Fine.", "refined": None,
                       "questions": [[0, 4]], "speaker": None},
                   1: {"n": 1, "id": 2, "src": "Yes.", "fast": "Yes.", "refined": None, "questions": []}}
    panel._render_history()
    assert panel.questions.count() == 1 and panel.questions.item(0).text() == "Why?"
    assert panel.questions.item(0).data(256) == "h0" and "name=\"h0\"" in panel.transcript.toHtml()


@pytest.mark.gui
def test_broadcast_subtitles_slide_when_they_roll_up(panel: Any) -> None:
    from callsubs.i18n import Tr
    from callsubs.overlay import x11_qt
    from callsubs.overlay.layout import LaneState

    class Win:
        state = LaneState()

    class Owner:
        ru, families, is_xcb = False, ("Noto Sans",), True
        windows: ClassVar[dict[str, Any]] = {"incoming": Win()}
        tr_ = Tr("en")

        class client:
            @staticmethod
            def send(m: dict[str, Any]) -> None: ...

    b = x11_qt.BroadcastWindow(Owner())  # type: ignore[arg-type]
    b.cfg = {"lanes": {"incoming": {"visible": True, "font_px": 40, "max_width_pct": 50, "turn_max_lines": 3,
                                    "max_lines": 3}}}
    words = [f"word{i:02d}" for i in range(80)]

    def show(n: int) -> None:
        Win.state = LaneState(text=" ".join(words[:n]), scope="turn", first=1)
        assert b._layer("incoming", 1920, 1080) is not None

    show(40)
    show(42)  # more words on the last line: no slide
    assert "incoming" not in b._rolls
    show(47)  # one new line: the text rolls up and slides
    assert "incoming" in b._rolls and b._rolls["incoming"][1] > 0
    b._timer.stop()
    b.close()


@pytest.mark.gui
def test_export_a_session_from_the_panel(panel: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from PySide6.QtWidgets import QFileDialog

    from callsubs import sessionlog

    d = tmp_path / "20261010-120000"
    d.mkdir()
    (d / "transcript.jsonl").write_text(json.dumps({"t": "2026-10-10T12:00:00", "type": "start"}) + "\n" + json.dumps(
        {"type": "utt", "lane": "incoming", "utt": 1, "src": "Hi", "fast": "Hallo", "audio_t0": 0, "audio_t1": 1}))
    monkeypatch.setattr(sessionlog, "sessions_dir", lambda: tmp_path)
    out = tmp_path / "out.srt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(out), "")))
    panel._fill_sessions()
    assert panel.export_session.count() == 1 and panel.export_session.itemText(0) == "2026-10-10 12:00:00"
    panel._export_session()
    assert out.read_text().startswith("1\n00:00:00,000 --> 00:00:01,000\nHallo")


@pytest.mark.gui
def test_status_icons_are_drawn_not_characters(panel: Any) -> None:
    from callsubs.gui.widgets import StepList

    sl = StepList(lambda s, **k: s)
    sl.set_steps([{"label": "A", "state": "done", "ms": 1000}, {"label": "B", "state": "error", "detail": "x"}],
                 ["warn"])
    kinds = [icon.property("kind") for _row, icon, _text in sl.rows[:3]]
    assert kinds == ["done", "error", "warning"] and all(not icon.pixmap().isNull() for _r, icon, _t in sl.rows[:3])
    assert all(ch not in text.text() for _r, _i, text in sl.rows for ch in "✓✕⚠●")
    assert "■" not in panel._legend()


@pytest.mark.gui
def test_claude_console_applies_confirms_and_undoes(panel: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs import agent
    from callsubs.gui.console_page import ConsolePage

    page = ConsolePage(panel, panel.tr_)
    monkeypatch.setattr(panel, "_switch_settings", lambda cfg: setattr(panel, "cfg", cfg))
    asked: list[list[str]] = []
    monkeypatch.setattr(page, "_confirm", lambda items: asked.append(items) or False)
    new, changes = agent.apply_plan(panel.cfg, agent.Plan(set={"dub.incoming.enabled": True}))
    res = agent.Result(agent.Plan("Dubbing on."), new, changes, agent.sensitive(changes, []))
    page._done(res)  # sensitive and refused: nothing changes
    assert asked and panel.cfg.dub.incoming.enabled is False
    new, changes = agent.apply_plan(panel.cfg, agent.Plan(set={"speakers.style": "text"}))
    before = panel.cfg
    page._done(agent.Result(agent.Plan("Set."), new, changes, []))
    assert panel.cfg.speakers.style == "text" and page.undo_btn.isEnabled()
    page.undo()
    assert panel.cfg.speakers.style == before.speakers.style and "Claude" in page.log.toPlainText()


@pytest.mark.gui
def test_appearance_preview_follows_the_settings(panel: Any) -> None:
    from PySide6.QtGui import QImage

    pv = panel.preview
    pv.resize(640, 360)

    def frame() -> QImage:
        return pv.grab().toImage()

    a = frame()
    assert panel._changed("overlay.incoming.background", "rgba(255,0,0,1.0)")
    b = frame()
    assert a != b  # the plate colour shows at once
    pv.set_lane("assist")
    assert pv.lane == "assist" and frame() != b
    panel._changed("overlay.assist.visible", False)
    assert not frame().isNull()  # "Hidden" is drawn, no crash


def test_hotkey_conversions() -> None:
    from callsubs.gui.widgets import accel_to_seq, seq_to_accel

    assert accel_to_seq("<Ctrl><Alt>s") == "Ctrl+Alt+S" and seq_to_accel("Ctrl+Alt+S") == "<Ctrl><Alt>s"
    assert seq_to_accel(accel_to_seq("<Ctrl><Alt><Shift>1")) == "<Ctrl><Alt><Shift>1"
    assert seq_to_accel("Meta+F5") == "<Super>F5" and accel_to_seq("<Super>F5") == "Meta+F5"
    assert seq_to_accel("") == "" and accel_to_seq("") == ""


@pytest.mark.gui
def test_hotkey_field_refuses_plain_keys_and_conflicts(panel: Any) -> None:
    from PySide6.QtGui import QKeySequence

    from callsubs.gui.widgets import HotkeyEdit

    eds = panel.findChildren(HotkeyEdit)
    assert len(eds) == 10  # incl. the conversation panel (DL-98)
    ed = eds[0]
    ed.edit.setKeySequence(QKeySequence("A"))  # a plain key: refused
    ed._finished()
    assert panel.cfg.hotkeys.toggle_incoming == "<Ctrl><Alt>1"
    ed.edit.setKeySequence(QKeySequence("Ctrl+Alt+Q"))  # the quit keys: a conflict, refused
    ed._finished()
    assert panel.cfg.hotkeys.toggle_incoming == "<Ctrl><Alt>1"
    ed.edit.setKeySequence(QKeySequence("Ctrl+Alt+9"))
    ed._finished()
    assert panel.cfg.hotkeys.toggle_incoming == "<Ctrl><Alt>9"


@pytest.mark.gui
def test_find_in_the_session_text(panel: Any) -> None:
    panel._hist = {0: {"n": 0, "id": 1, "src": "a", "fast": "The cat sat. A cat ran.", "refined": None,
                       "questions": []},
                   1: {"n": 1, "id": 2, "src": "b", "fast": "No dogs.", "refined": None, "questions": []}}
    panel.find_box.setText("cat")
    assert panel._found == 2 and "2" in panel.find_count.text()
    assert panel.transcript.toHtml().count("#806600") == 2
    panel.find_box.setText("")
    assert panel.find_count.text() == "" and "#806600" not in panel.transcript.toHtml()
    assert panel._page_index("log") > 0


@pytest.mark.gui
def test_session_text_is_a_dialogue(panel: Any) -> None:
    panel._hist = {0: {"n": 0, "id": 1, "src": "Hola", "fast": "Hi", "refined": None, "questions": [], "at": 1.0},
                   1: {"n": 1, "id": 2, "src": "Adios", "fast": "Bye", "refined": None, "questions": [], "at": 3.0}}
    panel._hist_out = {0: {"n": 0, "id": 1, "src": "How are you", "fast": "Como estas", "refined": None,
                           "at": 2.0}}
    panel._render_history()
    text = panel.transcript.toPlainText()
    assert text.index("Hi") < text.index("Como estas") < text.index("Bye")  # in the order it was said
    assert panel.tr_("Me") in text


@pytest.mark.gui
def test_settings_search_finds_and_opens_a_setting(panel: Any) -> None:
    panel.search.setText(panel.tr_("Font size")[:6])
    assert panel.search_results.isVisible() or not panel.isVisible()
    assert panel.search_results.count() > 0 and not panel.nav.isVisibleTo(panel)
    item = panel.search_results.item(0)
    page = item.data(256)[0]
    panel._search_go(item)
    assert panel.pages.currentIndex() == page
    panel.search.setText("zzzz-nothing")
    assert panel.search_results.count() == 1 and panel.search_results.item(0).flags() == Qt.ItemFlag.NoItemFlags
    panel.search.setText("")
    assert panel.nav.isVisibleTo(panel)


def test_macos_panel_without_linux_only_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows / macOS (DL-94, DL-95): no broadcast page or button, the cable note says what to install."""
    import sys

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QLabel, QPushButton

    from callsubs.audio import portio
    from callsubs.config import Config
    from callsubs.gui import panel as panel_mod

    monkeypatch.setattr(panel_mod, "LINUX", False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(portio, "backend", lambda: (_ for _ in ()).throw(OSError("no PortAudio")))
    monkeypatch.setattr(panel_mod.Panel, "_sources", lambda self: [("default", "Default output")])
    monkeypatch.setattr(panel_mod.Panel, "_mics", lambda self: [("default", "Default microphone")])
    app = QApplication.instance() or QApplication(["test"])
    w = panel_mod.Panel(Config(), None)
    try:
        assert len(w._row_page) == 15  # no «Broadcast»
        assert not w.bc_btn.isVisibleTo(w)
        texts = " ".join(lb.text() for lb in w.findChildren(QLabel))
        assert "BlackHole 2ch" in texts
        assert any(b.text() == w.tr_("Open the download page") for b in w.findChildren(QPushButton))
    finally:
        w.poll_timer.stop()
        w._quitting = True
        w.close()
        app.processEvents()
