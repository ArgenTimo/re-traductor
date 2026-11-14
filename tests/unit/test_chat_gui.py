"""Conversation panel window (DL-98): rendering offscreen, and on a real X11 display (``gui``)."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PySide6")

HELLO = {"t": "chat_hello", "role": "me", "lang": "en", "outgoing": True, "capture": "heuristic", "share": "off",
         "shares": ["off", "subtitles", "mirror", "theirs"],
         "langs": {"mine": "ru", "my_lang": "", "their": "es-ar", "dialogue": "en", "native": False},
         "style": {"font_px": 16, "theme": "dark", "opacity": 0.9, "density": "comfortable", "show_originals": False,
                   "turn_gap_sec": 25, "geometry": {}}}


def msg(i: int, order: int, text: str, lane: str = "incoming", state: str = "final", spk: int | None = 1,
        end: float | None = 1.0) -> dict[str, Any]:
    return {"t": "msg", "id": f"{lane[:2]}:{i}", "lane": lane, "utt": i, "order": order, "at": 1000.0 + order * 40,
            "end": None if end is None else 1000.0 + order * 40 + end, "state": state, "text": text,
            "src": f"src {i}", "sent": None, "untranslated": False, "parts": [[0, spk, None, "#06D6A0"]],
            "questions": []}


@pytest.fixture
def window(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from callsubs.chat.window import ChatWindow

    app = QApplication.instance() or QApplication([])
    w = ChatWindow(app)  # type: ignore[arg-type]
    sent: list[dict[str, Any]] = []
    w.send = sent.append  # type: ignore[method-assign,assignment]
    w.sent = sent  # type: ignore[attr-defined]
    w.handle(dict(HELLO))
    w.resize(400, 500)
    yield w
    w.close()


def pump() -> None:
    from PySide6.QtWidgets import QApplication

    for _ in range(10):
        QApplication.processEvents()


def test_window_shows_turns_and_updates_them_in_place(window: Any) -> None:
    w = window
    assert w.isVisible() and w.empty.isVisible()
    w.handle(msg(1, 1, "Hello there,", state="typing", end=None))
    pump()
    assert len(w.widgets) == 1 and not w.empty.isVisible()
    first = next(iter(w.widgets.values()))
    assert first.typing.isVisible()
    w.handle(msg(1, 1, "Hello there, how are you?", state="refined"))
    w.handle(msg(2, 2, "Fine, thanks.", lane="outgoing"))
    pump()
    assert len(w.widgets) == 2 and next(iter(w.widgets.values())) is first  # the same widget, rewritten
    assert not first.typing.isVisible() and "how are you?" in first.body.text()
    assert "Me" in w.widgets["ou:2#0"].head.text()


def test_original_per_message_and_global_switch(window: Any) -> None:
    w = window
    w.handle(msg(1, 1, "One."))
    pump()
    tw = w.widgets["in:1#0"]
    assert not tw.orig.isVisible()
    tw.orig_btn.click()
    pump()
    assert tw.orig.isVisible() and "src 1" in tw.orig.text()
    w.orig_btn.setChecked(True)
    pump()
    assert {"t": "chat_setting", "key": "show_originals", "value": True} in w.sent
    w.orig_btn.setChecked(False)
    pump()
    assert not tw.orig.isVisible()


def test_scrolled_up_stays_put_and_offers_the_latest(window: Any) -> None:
    w = window
    for i in range(1, 30):
        w.handle(msg(i, i, f"Message number {i}. " * 4, spk=i % 2 + 1))
    pump()
    sb = w.area.verticalScrollBar()
    assert sb.maximum() > 0 and sb.value() == sb.maximum()  # follows the newest
    sb.setValue(sb.maximum() // 3)
    pump()
    assert not w.stick and w.latest_btn.isVisible()
    anchor = min(w.widgets.values(), key=lambda tw: abs(tw.y() - sb.value()))
    top = anchor.y() - sb.value()
    w.handle(msg(5, 5, "Message number 5, now rewritten by the careful pass into a much longer text. " * 3,
                 state="refined", spk=5 % 2 + 1))
    w.handle(msg(30, 30, "A new one at the bottom", spk=1))
    pump()
    assert anchor.y() > w.widgets["in:5#0"].y()  # the rewritten message is above what I read
    assert abs((anchor.y() - sb.value()) - top) <= 2  # and what I read did not move
    assert not w.stick and w.latest_btn.isVisible()
    w.to_latest()
    pump()
    assert w.stick and sb.value() == sb.maximum() and not w.latest_btn.isVisible()


def _menu_action(menu: Any, text: str) -> Any:
    return next(a for a in menu.actions() if a.text() == text)


def test_share_menu_close_and_hidden_lanes(window: Any) -> None:
    w = window
    assert [a.text() for a in w.share_menu.actions()] == ["Nothing", "My speech as subtitles", "This window",
                                                           "This window in their language"]
    assert w.share_btn.text().startswith("They see: Nothing")
    _menu_action(w.share_menu, "My speech as subtitles").trigger()
    assert {"t": "chat_share", "mode": "subtitles"} in w.sent
    assert "broadcast" in w.info.text() or "shared" in w.info.text()
    _menu_action(w.share_menu, "This window").trigger()
    assert w.windowTitle() == "CallSubs · shared"  # the X11 broadcast window paints it (DL-99)
    w.handle({"t": "share", "mode": "theirs"})
    assert w.windowTitle() == "CallSubs" and "their language" in w.info.text()
    assert "This window in their language" in w.share_btn.text()
    w.handle({"t": "visibility", "visible": False})
    assert not w.isVisible()
    w.handle({"t": "visibility", "visible": True})
    assert w.isVisible()
    w.handle({**HELLO, "outgoing": False, "shares": ["off", "mirror", "theirs"]})
    assert "only the other side" in w.info.text()
    assert "My speech as subtitles" not in [a.text() for a in w.share_menu.actions()]
    w.app.quit = lambda: None  # keep the test's application
    w.close_by_user()
    assert {"t": "chat_closed"} in w.sent


def test_view_settings_go_to_the_core(window: Any) -> None:
    w = window
    w._setting("font_px", 20)
    w._setting("theme", "light")
    assert {"t": "chat_setting", "key": "font_px", "value": 20} in w.sent
    assert not w.dark and w.style_["font_px"] == 20
    w.handle({"t": "chat_style", "style": {**HELLO["style"], "density": "compact"}})  # type: ignore[dict-item]
    assert w.style_["density"] == "compact"


def test_languages_menu_and_native_switch(window: Any) -> None:
    w = window
    assert w.lang_btn.text().startswith("EN") and not w.native_btn.isChecked()
    w.native_btn.click()
    assert {"t": "chat_setting", "key": "native", "value": True} in w.sent
    assert w.lang_btn.text().startswith("RU ⇄ ES")
    their = next(a for a in w.lang_menu.actions() if a.menu() and a.text().startswith("Their language"))
    next(a for a in their.menu().actions() if a.text().endswith(" · pt-br")).trigger()
    assert {"t": "chat_setting", "key": "their_lang", "value": "pt-br"} in w.sent
    assert w.lang_btn.text().startswith("RU ⇄ PT")
    w.handle({"t": "langs", "langs": {**HELLO["langs"], "dialogue": "auto"}})  # type: ignore[dict-item]
    assert w.lang_btn.text().startswith("Auto") and not w.native_btn.isChecked()


def test_their_copy_has_no_controls_and_follows_my_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from callsubs.chat.window import ChatWindow
    from callsubs.i18n import Tr

    app = QApplication.instance() or QApplication([])
    w = ChatWindow(app, role="their")  # type: ignore[arg-type]
    sent: list[dict[str, Any]] = []
    w.send = sent.append  # type: ignore[method-assign,assignment]
    try:
        w.handle({**HELLO, "role": "their", "lang": "es", "capture": "shared",
                  "style": {**HELLO["style"], "geometry": {"x": 30, "y": 40, "width": 380, "height": 600}}})
        assert w.isVisible() and w.windowTitle() == "CallSubs · shared"
        assert w.windowFlags() & Qt.WindowType.WindowTransparentForInput  # nobody clicks it
        for c in (w.share_btn, w.lang_btn, w.view_btn, w.close_btn, w.toggles, w.info):
            assert not c.isVisible()
        assert w.geometry().width() == 380 and w.title.text() == Tr("es")("Conversation") != "Conversation"
        w.handle(msg(1, 1, "Hola", lane="outgoing"))
        w.handle(msg(2, 2, "Buenas", lane="incoming", spk=None))
        pump()
        assert not w.widgets["ou:1#0"].orig_btn.isVisible()
        assert Tr("es")("Me") in w.widgets["ou:1#0"].head.text()
        w.handle({"t": "follow", "x": 50, "y": 60, "width": 420, "height": 650})
        assert (w.geometry().x(), w.geometry().width()) == (50, 420)
        assert not sent  # it reports nothing: my window is the one that moves
    finally:
        w.close()


@pytest.mark.gui
def test_x11_panel_is_on_top_clickable_and_does_not_take_focus(tmp_path: Path) -> None:
    """Real X11: start the chat process, check that the active window stays and the panel takes the mouse."""
    if not os.environ.get("DISPLAY"):
        pytest.skip("no X display")
    import subprocess

    from Xlib import X, display
    from Xlib.ext import shape

    from callsubs.ipc import OverlayServer

    async def scenario() -> tuple[int, int, Any, Any, list[Any]]:
        ready = asyncio.Event()
        server = OverlayServer(tmp_path / "chat.sock", snapshot=lambda: [HELLO, msg(1, 1, "Hello")],
                               on_message=lambda m: ready.set() if m.get("t") == "chat_ready" else None)
        await server.start()
        d = display.Display()
        root = d.screen().root
        active_atom = d.intern_atom("_NET_ACTIVE_WINDOW")
        act = root.get_full_property(active_atom, X.AnyPropertyType)
        before = int(act.value[0]) if act else 0
        proc = subprocess.Popen([sys.executable, "-m", "callsubs.chat", "--socket", str(server.path)])  # noqa: ASYNC220
        try:
            await asyncio.wait_for(ready.wait(), 15)
            await asyncio.sleep(1.5)
            pid_atom = d.intern_atom("_NET_WM_PID")
            found = []
            for c in root.query_tree().children:
                for w in [c, *c.query_tree().children]:
                    p = w.get_full_property(pid_atom, X.AnyPropertyType)
                    if p and int(p.value[0]) == proc.pid and w.get_attributes().map_state == X.IsViewable:
                        found.append(w)
            assert found, "chat window not found"
            w = found[0]
            hints = w.get_wm_hints()
            rects = w.shape_get_rectangles(shape.SK.Input).rectangles if d.has_extension("SHAPE") else [1]
            state = w.get_full_property(d.intern_atom("_NET_WM_STATE"), X.AnyPropertyType)
            act = root.get_full_property(active_atom, X.AnyPropertyType)
            after = int(act.value[0]) if act else 0
            return before, after, hints, state, list(rects)
        finally:
            server.broadcast({"t": "quit"})
            await asyncio.sleep(0.3)
            await server.close()
            proc.wait(5)

    before, after, hints, state, rects = asyncio.run(scenario())
    assert before == after  # the call app keeps the keyboard
    assert hints is not None and not hints.input  # never takes focus on click either
    assert rects  # not click-through: the messages take the mouse
    d = __import__("Xlib.display", fromlist=["Display"]).Display()
    assert state is not None and d.intern_atom("_NET_WM_STATE_ABOVE") in list(state.value)
