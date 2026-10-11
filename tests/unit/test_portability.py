"""Windows / macOS groundwork that can be checked on Linux (DL-93): local TCP sockets with a token, the
system's own folders, the right llama.cpp download, module launches from the packaged app."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any

import pytest

from callsubs import localsock, models, paths, proc
from callsubs.ipc import ControlError, ControlServer, OverlayServer, control_request
from callsubs.overlay.protocol import OverlayClient


@pytest.fixture
def tcp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CALLSUBS_IPC", "tcp")


async def _echo(req: dict[str, Any]) -> dict[str, Any]:
    return {"ok": True, "echo": req["cmd"]}


@pytest.mark.usefixtures("tcp")
async def test_tcp_control_roundtrip_single_instance_and_cleanup() -> None:
    srv = ControlServer(_echo)
    await srv.start()
    ep = json.loads(srv.path.read_text())
    assert ep["port"] > 0 and len(ep["token"]) >= 32
    if os.name == "posix":
        assert oct(srv.path.stat().st_mode & 0o777) == "0o600"
    loop = asyncio.get_running_loop()
    assert (await loop.run_in_executor(None, control_request, {"cmd": "status"}))["echo"] == "status"
    second = ControlServer(_echo)
    with pytest.raises(ControlError, match="already running"):
        await second.start()
    await second.close()
    assert srv.path.exists()
    await srv.close()
    assert not srv.path.exists()
    with pytest.raises(ControlError, match="no running"):
        control_request({"cmd": "status"})


@pytest.mark.usefixtures("tcp")
async def test_tcp_connection_without_the_token_gets_nothing() -> None:
    srv = ControlServer(_echo)
    await srv.start()
    port = json.loads(srv.path.read_text())["port"]
    loop = asyncio.get_running_loop()

    def intruder() -> bytes:
        s = socket.create_connection(("127.0.0.1", port), timeout=2)
        try:
            s.sendall(b"wrong-token\n" + json.dumps({"cmd": "status"}).encode() + b"\n")
            return s.recv(4096)
        finally:
            s.close()

    assert await loop.run_in_executor(None, intruder) == b""
    await srv.close()


@pytest.mark.usefixtures("tcp")
async def test_tcp_stale_endpoint_is_replaced_and_overlay_roundtrip() -> None:
    paths.ensure_runtime_dir()
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    dead_port = s.getsockname()[1]
    s.close()
    paths.overlay_socket().write_text(json.dumps({"port": dead_port, "token": "x"}))
    got: list[dict[str, Any]] = []
    server = OverlayServer(snapshot=lambda: [{"t": "hello", "v": 1}])
    await server.start()
    client = OverlayClient(server.path, got.append)
    client.start()
    for _ in range(100):
        await asyncio.sleep(0.02)
        if got:
            break
    assert got[0] == {"t": "hello", "v": 1}
    client.stop()
    await server.close()


def test_mode_defaults() -> None:
    assert localsock.mode() == ("tcp" if sys.platform == "win32" else "unix")


@pytest.mark.parametrize(("system", "config", "data"), [
    ("win32", "Roaming/CallSubs", "Local/CallSubs"),
    ("darwin", "Library/Application Support/CallSubs", "Library/Application Support/CallSubs"),
])
def test_native_folders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, system: str, config: str,
                        data: str) -> None:
    for var in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert paths.config_dir() == tmp_path / config
    assert paths.data_dir() == tmp_path / data
    assert paths.state_dir() == tmp_path / data / "state"
    expected_run = tmp_path / "Local/CallSubs/run" if system == "win32" else tmp_path / "tmp/callsubs"
    assert paths.runtime_dir() == expected_run


def test_xdg_variables_still_win(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "c"))
    assert paths.config_dir() == tmp_path / "c" / "callsubs"


@pytest.mark.parametrize(("system", "machine", "vulkan", "variant", "asset"), [
    ("linux", "x86_64", True, "vulkan", "bin-ubuntu-vulkan-x64.tar.gz"),
    ("linux", "x86_64", False, "cpu", "bin-ubuntu-x64.tar.gz"),
    ("win32", "AMD64", True, "win-vulkan", "bin-win-vulkan-x64.zip"),
    ("win32", "AMD64", False, "win-cpu", "bin-win-cpu-x64.zip"),
    ("darwin", "arm64", False, "macos-arm64", "bin-macos-arm64.tar.gz"),
    ("darwin", "x86_64", False, "macos-x64", "bin-macos-x64.tar.gz"),
])
def test_llama_download_per_system(system: str, machine: str, vulkan: bool, variant: str, asset: str) -> None:
    assert models.llama_variant(system, machine, vulkan) == variant
    name, key = models.llama_asset(variant, system)
    assert name.endswith(asset)
    assert models.pinned_sha256("llama-server", key)  # every download is checked


def test_llama_needs_x86_64_off_macos() -> None:
    with pytest.raises(RuntimeError, match="x86_64"):
        models.llama_variant("linux", "aarch64", False)


def test_module_argv_from_python_and_from_the_packaged_app(monkeypatch: pytest.MonkeyPatch) -> None:
    assert proc.module_argv("callsubs.tray") == [sys.executable, "-m", "callsubs.tray"]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert proc.module_argv("callsubs", "gui") == [sys.executable, "--module", "callsubs", "gui"]


def test_pid_alive_never_signals() -> None:
    assert proc.pid_alive(os.getpid())
    assert not proc.pid_alive(0)
    assert not proc.pid_alive(2**22 + 12345)


def test_windows_children_have_no_console(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    assert proc.no_console() == {"creationflags": 0x08000000}
    assert proc.popen_flags(5)["creationflags"] == 0x08000000 | 0x00004000


def test_hotkey_keys_for_windows_and_macos() -> None:
    from callsubs.hotkeys import mac_keycode, win_vk

    assert win_vk("s") == ord("S") and win_vk("1") == ord("1") and win_vk("F5") == 0x74
    assert win_vk("space") == 0x20 and win_vk("nonsense") is None
    assert mac_keycode("s") == 0x01 and mac_keycode("1") == 0x12 and mac_keycode("F12") == 0x6F
    assert mac_keycode("nonsense") is None


async def test_macos_hotkeys_go_through_the_overlay(monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs.config import HotkeysConfig
    from callsubs.hotkeys import HotkeyManager

    monkeypatch.setattr(sys, "platform", "darwin")
    hk = HotkeyManager(HotkeysConfig(), lambda a: None)
    assert await hk.start() == "overlay"


def test_overlay_native_flags_are_a_no_op_on_linux() -> None:
    from callsubs.overlay import native

    assert native.prepare(12345) is False


def test_together_scenario_uses_screen_share_flags_off_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs.config import Config
    from callsubs.gui.home_cards import SCENARIOS

    together = next(s for s in SCENARIOS if s.id == "together")
    monkeypatch.setattr(sys, "platform", "win32")
    n = together.apply(Config(), "es")
    assert n.overlay.outgoing.visible and n.overlay.outgoing.in_screen_share
    assert not n.overlay.incoming.in_screen_share and not n.broadcast.enabled
    monkeypatch.setattr(sys, "platform", "linux")
    n = together.apply(Config(), "es")
    assert n.broadcast.enabled and not n.overlay.outgoing.visible


def test_choose_backend_off_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs.overlay.__main__ import choose_backend

    monkeypatch.setattr(sys, "platform", "darwin")
    assert choose_backend("layershell")[0] == "x11"


def test_claude_system_prompt_goes_through_a_file_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs.mt.claude_cli import system_args

    assert system_args('line one\nsays "100%" & more') == ["--system-prompt", 'line one\nsays "100%" & more']
    monkeypatch.setattr(sys, "platform", "win32")
    flag, path = system_args('line one\nsays "100%" & more')
    assert flag == "--system-prompt-file"
    assert Path(path).read_text(encoding="utf-8") == 'line one\nsays "100%" & more'
    assert system_args('line one\nsays "100%" & more')[1] == path  # the same prompt, the same file


def test_batch_files_never_get_special_characters() -> None:
    proc.check_batch_args("C:/npm/claude.cmd", ["-p", "--model", "sonnet", "--tools", ""])
    for bad in ('say "hi"', "50%", "a & b", "x\ny"):
        with pytest.raises(RuntimeError, match="batch file"):
            proc.check_batch_args("C:/npm/claude.CMD", ["-p", bad])
    proc.check_batch_args("/usr/bin/claude", ["a & b"])  # a real program gets its arguments as they are
