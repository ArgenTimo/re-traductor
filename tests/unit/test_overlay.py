from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any

import pytest

from callsubs import paths
from callsubs.hotkeys import parse_accel, portal_trigger
from callsubs.ipc import ControlError, ControlServer, OverlayServer, control_request
from callsubs.overlay.__main__ import choose_backend
from callsubs.overlay.layout import UNTRANSLATED_MARK, LaneState, compose, elide_left, parse_rgba, wrap
from callsubs.overlay.protocol import OverlayClient, decode, encode
from tests.osutil import mode_ok, posix_only


def mono(text: str, px: int, bold: bool, italic: bool) -> float:
    return len(text) * px * 0.5


STYLE = {"max_width_pct": 50, "font_px": 20, "source_font_px": 10, "color": "#FFE45C", "show_source": True,
         "show_previous": True, "max_lines": 2}


def test_wrap_and_italic_tail() -> None:
    text = "one two three four five six seven"
    lines = wrap(text, 100, 20, False, mono, unstable_from=text.index("six"))  # 10 chars per line
    joined = ["".join(s.text for s in ln.segments) for ln in lines]
    assert joined == ["one two", "three four", "five six", "seven"]
    assert [(s.text, s.italic) for s in lines[2].segments] == [("five", False), (" six", True)]
    assert all(s.italic for s in lines[3].segments)


def test_refined_ranges_get_their_colour() -> None:
    text = "Done well. still live"
    st = LaneState(text=text, refined=[(0, len("Done well."))], unstable_from=text.index("live"))
    lay = compose(st, {**STYLE, "refined_color": "#00FF00", "max_width_pct": 100}, 1000, mono)
    segs = [(s.text, s.italic, s.color) for s in lay.blocks[0].lines[0].segments]
    assert segs == [("Done well.", False, "#00FF00"), (" still", False, None), (" live", True, None)]


def test_compose_keeps_last_lines_prev_and_source() -> None:
    st = LaneState(text="a " * 60, src="hello there my friend " * 5, prev="earlier sentence that was long " * 4)
    lay = compose(st, STYLE, 1000, mono)
    kinds = [b.kind for b in lay.blocks]
    assert kinds == ["prev", "main", "src"]
    main = lay.blocks[1]
    assert len(main.lines) == 2
    assert lay.blocks[0].lines[0].segments[0].text.startswith("…") and lay.blocks[0].opacity == 0.7
    assert lay.blocks[2].lines[0].segments[0].text.endswith("friend")
    assert lay.width <= 1000 * 0.5 + 1


def test_compose_untranslated_and_empty_and_bold() -> None:
    lay = compose(LaneState(src="original", untranslated=True), STYLE, 1000, mono)
    assert [b.kind for b in lay.blocks] == ["main"]
    assert lay.blocks[0].lines[0].segments[0].text == UNTRANSLATED_MARK + "original"
    assert compose(LaneState(), STYLE, 1000, mono).empty
    no_src = dict(STYLE, show_source=False)
    assert compose(LaneState(src="only source"), no_src, 1000, mono).empty
    now = time.monotonic()
    lay = compose(LaneState(text="done", final=True, final_since=now), STYLE, 1000, mono, now + 0.1)
    assert lay.blocks[0].bold
    lay = compose(LaneState(text="done", final=True, final_since=now), STYLE, 1000, mono, now + 0.5)
    assert not lay.blocks[0].bold


def test_elide_and_colors() -> None:
    assert elide_left("short", 1000, 10, mono) == "short"
    assert elide_left("how was the weekend", 60, 10, mono) == "…the weekend"
    assert parse_rgba("rgba(0,0,0,0.55)") == (0.0, 0.0, 0.0, 0.55)
    assert parse_rgba("#FFFFFF")[:3] == (1.0, 1.0, 1.0)


def test_protocol_roundtrip() -> None:
    m = {"t": "sub", "text": "Hello"}
    assert decode(encode(m)) == m
    assert decode(b"not json") is None and decode(b'{"no": "t"}') is None


def test_accelerators() -> None:
    assert parse_accel("<Ctrl><Alt>1") == ({"ctrl", "alt"}, "1")
    assert portal_trigger("<Ctrl><Alt>s") == "CTRL+ALT+s"
    with pytest.raises(ValueError):
        parse_accel("<Ctrl>")


def test_backend_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs.overlay import __main__ as om

    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    assert choose_backend()[0] == "x11"
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setattr(om, "compositor_has_layer_shell", lambda: False)
    assert choose_backend()[0] == "x11"
    monkeypatch.setattr(om, "compositor_has_layer_shell", lambda: True)
    monkeypatch.setattr(om, "find_layer_shell_lib", lambda: "/usr/lib/libgtk4-layer-shell.so")
    monkeypatch.setattr(om, "gi_available", lambda: True)
    assert choose_backend()[0] == "layershell"
    assert choose_backend("x11") == ("x11", "configured")


async def test_overlay_server_client_roundtrip() -> None:
    got: list[dict[str, Any]] = []
    from_overlay: list[dict[str, Any]] = []
    server = OverlayServer(snapshot=lambda: [{"t": "hello", "v": 1}], on_message=from_overlay.append)
    await server.start()
    assert mode_ok(paths.overlay_socket(), 0o600)
    client = OverlayClient(server.path, got.append, lambda: {"t": "ready", "backend": "test", "monitors": []})
    client.start()
    for _ in range(100):
        await asyncio.sleep(0.02)
        if got and from_overlay:
            break
    server.broadcast({"t": "clear", "lane": "incoming"})
    for _ in range(100):
        await asyncio.sleep(0.02)
        if len(got) >= 2:
            break
    assert got[0] == {"t": "hello", "v": 1} and got[1]["t"] == "clear"
    assert from_overlay[0]["t"] == "ready"
    client.stop()
    await server.close()
    assert not server.path.exists()


async def test_control_server_and_single_instance() -> None:
    async def handler(req: dict[str, Any]) -> dict[str, Any]:
        if req["cmd"] == "boom":
            raise ValueError("bad")
        return {"ok": True, "echo": req["cmd"]}

    srv = ControlServer(handler)
    await srv.start()
    loop = asyncio.get_running_loop()
    assert (await loop.run_in_executor(None, control_request, {"cmd": "status"}))["echo"] == "status"
    reply = await loop.run_in_executor(None, control_request, {"cmd": "boom"})
    assert reply == {"ok": False, "error": "bad"}
    second = ControlServer(handler)
    with pytest.raises(ControlError, match="already running"):
        await second.start()
    await second.close()  # the failed second instance must not delete the running session's socket
    assert srv.path.exists()
    assert (await loop.run_in_executor(None, control_request, {"cmd": "status"}))["ok"]
    await srv.close()
    with pytest.raises(ControlError, match="no running"):
        control_request({"cmd": "status"})


@posix_only
async def test_stale_socket_is_replaced(tmp_path: Path) -> None:
    import socket

    paths.ensure_runtime_dir()
    p = paths.control_socket()
    s = socket.socket(socket.AF_UNIX)
    s.bind(str(p))
    s.close()  # stale file, nobody listening

    async def handler(req: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}

    srv = ControlServer(handler)
    await srv.start()
    await srv.close()


def test_qt_overlay_renders_offscreen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render the x11 backend's lane window with Qt's offscreen platform (no display needed)."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from callsubs.overlay.x11_qt import QtOverlay

    app = QApplication.instance() or QApplication([])
    ov = QtOverlay(app, Path("/nonexistent"))  # type: ignore[arg-type]
    ov.handle({"t": "hello", "font_family": "Noto Sans", "lanes": {"incoming": STYLE | {"font_px": 30}}})
    ov.handle({"t": "placement", "lane": "incoming", "monitor": "primary", "anchor": "bottom", "margin_pct": 8})
    ov.handle({"t": "sub", "lane": "incoming", "id": 1, "rev": 1, "text": "Hello, how was your weekend?",
               "src": "Hi, how was your weekend?", "final": False, "unstable_from": 12, "prev": None})
    w = ov.windows["incoming"]
    app.processEvents()
    assert w.isVisible() and not w.layout_.empty
    scr = w.screen_for().geometry()
    g = w.geometry()
    assert abs((g.x() + g.width() / 2) - (scr.x() + scr.width() / 2)) <= 2  # centred
    assert g.bottom() <= scr.bottom() - scr.height() * 0.08 + 2  # bottom margin
    img = w.grab().toImage()
    yellow = sum(1 for x in range(0, img.width(), 3) for y in range(0, img.height(), 3)
                 if (c := img.pixelColor(x, y)).red() > 200 and c.green() > 180 and c.blue() < 140)
    assert yellow > 20  # translated text drawn in #FFE45C
    ov.handle({"t": "visibility", "lane": "incoming", "visible": False})
    app.processEvents()
    assert not w.isVisible()
    ov.handle({"t": "visibility", "lane": "incoming", "visible": True})
    ov.handle({"t": "clear", "lane": "incoming"})
    for _ in range(60):
        app.processEvents()
        time.sleep(0.01)
    assert not w.isVisible()


@pytest.mark.gui
def test_x11_window_is_click_through_and_does_not_steal_focus(tmp_path: Path) -> None:
    """Real X11: start the overlay process, show a subtitle, inspect the window with python-xlib."""
    if not os.environ.get("DISPLAY"):
        pytest.skip("no X display")
    import subprocess
    import sys

    from Xlib import X, display
    from Xlib.ext import shape

    async def scenario() -> tuple[int, int, list[int]]:
        ready = asyncio.Event()
        server = OverlayServer(snapshot=lambda: [{"t": "hello", "lanes": {"incoming": STYLE}}],
                               on_message=lambda m: ready.set() if m.get("t") == "ready" else None)
        await server.start()
        d = display.Display()
        root = d.screen().root
        active = root.get_full_property(d.intern_atom("_NET_ACTIVE_WINDOW"), X.AnyPropertyType)
        before = int(active.value[0]) if active else 0
        argv = [sys.executable, "-m", "callsubs.overlay", "--backend", "x11", "--socket", str(server.path)]
        proc = subprocess.Popen(argv)  # noqa: ASYNC220 - test helper process
        try:
            await asyncio.wait_for(ready.wait(), 15)
            server.broadcast({"t": "sub", "lane": "incoming", "id": 1, "rev": 1, "text": "Subtitle test",
                              "src": "subtitle test", "final": True})
            await asyncio.sleep(1.0)
            wins = [w for w in root.query_tree().children if w.get_wm_name() == "callsubs-incoming"]
            if not wins:  # reparented by the WM: search one level deeper
                for c in root.query_tree().children:
                    wins += [w for w in c.query_tree().children if w.get_wm_name() == "callsubs-incoming"]
            pid_atom = d.intern_atom("_NET_WM_PID")

            def pid_of(w: Any) -> int:
                p = w.get_full_property(pid_atom, X.AnyPropertyType)
                return int(p.value[0]) if p else 0

            # another CallSubs session may have a window of the same name: take the one of this process
            wins = [w for w in wins if pid_of(w) in (proc.pid, 0)] or wins
            wins.sort(key=lambda w: pid_of(w) != proc.pid)
            assert wins, "overlay window not found"
            w = wins[0]
            note = d.intern_atom("_NET_WM_WINDOW_TYPE_NOTIFICATION")
            for _ in range(30):  # the overlay fixes the type up right after map; a busy machine is slow
                wtype = w.get_full_property(d.intern_atom("_NET_WM_WINDOW_TYPE"), X.AnyPropertyType)
                if wtype is not None and note in list(wtype.value):
                    break
                await asyncio.sleep(0.1)
            rects = w.shape_get_rectangles(shape.SK.Input).rectangles
            active = root.get_full_property(d.intern_atom("_NET_ACTIVE_WINDOW"), X.AnyPropertyType)
            after = int(active.value[0]) if active else 0
            assert d.intern_atom("_NET_WM_WINDOW_TYPE_NOTIFICATION") in list(wtype.value)
            return before, after, list(rects)
        finally:
            await server.close()
            proc.wait(5)

    before, after, rects = asyncio.run(scenario())
    assert before == after
    assert rects == []


@pytest.mark.gui
async def test_x11_hotkey_grab_fires_action(monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil
    import subprocess

    from callsubs.config import HotkeysConfig
    from callsubs.hotkeys import HotkeyManager

    if not os.environ.get("DISPLAY") or not shutil.which("xdotool"):
        pytest.skip("needs X11 and xdotool")
    from Xlib import X, display

    d = display.Display()
    act = d.screen().root.get_full_property(d.intern_atom("_NET_ACTIVE_WINDOW"), X.AnyPropertyType)
    if not act or not int(act.value[0]):
        pytest.skip("no active window: session locked or idle, passive key grabs are not delivered")
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    fired: list[str] = []
    # not F-keys: with Ctrl+Alt, XKB maps them to XF86Switch_VT_N (console switching)
    cfg = HotkeysConfig(toggle_incoming="<Ctrl><Alt><Shift>9", toggle_outgoing="<Ctrl><Alt><Shift>8",
                        share_mode="<Ctrl><Alt><Shift>7", pause="<Ctrl><Alt><Shift>6", quit="<Ctrl><Alt><Shift>5")
    hk = HotkeyManager(cfg, fired.append)
    hk._start_portal = lambda: _false()  # type: ignore[method-assign]
    assert await hk.start() == "x11"
    t0 = time.monotonic()
    subprocess.run(["xdotool", "key", "ctrl+alt+shift+9"], check=True)  # noqa: ASYNC221
    for _ in range(50):
        await asyncio.sleep(0.01)
        if fired:
            break
    latency = time.monotonic() - t0
    await hk.stop()
    assert fired == ["toggle_incoming"]
    assert latency < 0.1, latency


async def _false() -> bool:
    return False


def test_anchor_and_free_placement_round_trip() -> None:
    from callsubs.overlay.layout import free_pct, place

    screen = (1920.0, 0.0, 1920.0, 1080.0)  # the second monitor
    assert place({"anchor": "bottom", "margin_pct": 10}, screen, 400, 100) == (1920 + 760, 1080 - 108 - 100)
    assert place({"anchor": "top", "margin_pct": 10}, screen, 400, 100)[1] == 108
    x, y = place({"position": "free", "x_pct": 25, "y_pct": 50}, screen, 400, 100)
    assert (x, y) == (1920 + 280, 440)
    assert free_pct(screen, x, y, 400, 100) == (25.0, 50.0)
    assert place({"position": "free", "x_pct": 100, "y_pct": 0}, screen, 400, 100) == (1920 + 1520, 0)  # clamped


def test_screen_copy_skips_hidden_windows_and_other_monitors() -> None:
    from callsubs.overlay.windows import WinInfo, visible_layers

    bottom = WinInfo(1, "nautilus", "Files", 800, 600, 100, 100)
    film = WinInfo(2, "google-chrome", "Film", 2560, 1440, 0, 0)  # fullscreen above it
    small = WinInfo(3, "telegram", "Chat", 400, 300, 2000, 1000)
    other = WinInfo(4, "code", "Editor", 1920, 1080, 2560, 0)  # on the second monitor
    layers = visible_layers([bottom, film, small, other], (0, 0, 2560, 1440))
    assert [w.wid for w in layers] == [2, 3]  # bottom → top; Files is fully covered


def test_separate_original_has_a_fixed_height_and_left_alignment() -> None:
    from callsubs.overlay.layout import compose_source

    style = {**STYLE, "source_max_lines": 2}
    short = compose_source("a few words", style, 1000, mono)
    long = compose_source("word " * 200, style, 1000, mono)
    assert short.height == long.height and short.width == long.width  # it never resizes
    assert short.blocks[0].align == "left" and len(long.blocks[0].lines) == 2
    assert long.blocks[0].lines[-1].segments[-1].text.endswith("word")  # the newest words stay
    assert compose_source("  ", style, 1000, mono).empty
