"""Windows / macOS sound (DL-94), with a fake audio library: resampling, device choice, the capture worker
(silence while nothing plays), pass-through volume, and the router that always puts the default back."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from callsubs.audio import portio, portroute
from callsubs.audio.capture import build_command, pick_tool
from callsubs.audio.portio import PortDevice, Resampler


def tone(freq: float, rate: int, sec: float) -> np.ndarray:
    t = np.arange(int(rate * sec)) / rate
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def peak_hz(x: np.ndarray, rate: int) -> float:
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.argmax(spec) * rate / len(x))


def test_resampler_keeps_speech_and_drops_what_cannot_be_carried() -> None:
    rs = Resampler(48000, 16000)
    x = tone(1000, 48000, 1.0)
    out = np.concatenate([rs(x[i:i + 977]) for i in range(0, len(x), 977)])  # odd blocks: no seams
    assert abs(len(out) - 16000) < 40
    assert abs(peak_hz(out[200:], 16000) - 1000) < 5
    alias = Resampler(48000, 16000)
    high = np.concatenate([alias(b) for b in np.split(tone(10000, 48000, 1.0), 48)])
    assert np.sqrt(np.mean(high[200:] ** 2)) < 0.02  # 10 kHz would fold to 6 kHz without the filter


def test_resampler_up_and_same_rate() -> None:
    x = tone(440, 16000, 0.5)
    up = np.concatenate([Resampler(16000, 44100)(x)])
    assert abs(len(up) - 22050) < 5 and abs(peak_hz(up, 44100) - 440) < 5
    assert Resampler(16000, 16000)(x) is not None and len(Resampler(16000, 16000)(x)) == len(x)


DEVS = [
    PortDevice(0, "Speakers (Realtek Audio)", 0, 2, 48000),
    PortDevice(1, "Microphone (Realtek Audio)", 1, 0, 48000),
    PortDevice(2, "CABLE Input (VB-Audio Virtual Cable)", 0, 2, 48000),
    PortDevice(3, "CABLE Output (VB-Audio Virtual Cable)", 2, 0, 48000),
    PortDevice(4, "Speakers (Realtek Audio) [Loopback]", 2, 0, 48000, loopback=True),
]


class FakeBackend(portio.Backend):
    def __init__(self, blocks: list[Any] | None = None, default_out: int = 0) -> None:
        self.blocks = blocks or []
        self.out = default_out
        self.written: list[np.ndarray] = []

    def devices(self) -> list[PortDevice]:
        return DEVS

    def default_output(self) -> PortDevice | None:
        return DEVS[self.out]

    def default_input(self) -> PortDevice | None:
        return DEVS[1]

    def loopback_of(self, output: PortDevice) -> PortDevice | None:
        return DEVS[4] if output.index == 0 else None

    def open_input(self, dev: PortDevice, block: int) -> Iterator[Any]:
        yield from self.blocks

    def open_output(self, dev: PortDevice) -> Any:
        written = self.written

        class Out:
            def write(self, mono: np.ndarray) -> None:
                written.append(mono)

            def close(self) -> None:
                return None

        return Out()


def test_device_choice() -> None:
    assert portio.find(DEVS, "cable output", "input") is DEVS[3]
    assert portio.find(DEVS, "Speakers", "output") is DEVS[0]  # never the loopback twin
    pair = portio.virtual_pair(DEVS)
    assert pair is not None and pair[0] is DEVS[2] and pair[1] is DEVS[3]
    assert portio.virtual_pair(DEVS, (DEVS[2].name,)) is None
    assert portio.real_output(FakeBackend(default_out=0)) is DEVS[0]
    assert portio.real_output(FakeBackend(default_out=2)) is DEVS[0]  # the cable is not where I hear
    assert portio.real_output(FakeBackend(), "cable input") is DEVS[2]


def test_capture_writes_16k_frames_and_silence_while_nothing_plays(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeBackend([tone(1000, 48000, 0.1)[:, None].reshape(-1), None, None])
    monkeypatch.setattr(portio, "backend", lambda: fake)
    monkeypatch.setattr(sys, "platform", "win32")
    times = iter([0.0, 0.1, 0.16, 0.22, 0.3])
    monkeypatch.setattr(portio.time, "monotonic", lambda: next(times))
    out = io.BytesIO()
    assert portio.capture("sink", "default", out) == 0
    data = np.frombuffer(out.getvalue(), dtype="<i2")
    assert len(data) % portio.FRAME_SAMPLES == 0
    assert len(data) >= 1600 + 1600  # the tone, then ~120 ms of silence
    assert np.abs(data[-640:]).max() == 0


def test_capture_without_a_device_says_so(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(portio, "backend", lambda: FakeBackend())
    monkeypatch.setattr(sys, "platform", "darwin")
    assert portio.capture("source", "No Such Mic", io.BytesIO()) == 2
    assert "no device" in capsys.readouterr().err


def test_passthrough_follows_gain_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    gate, first = threading.Event(), threading.Event()

    def blocks() -> Iterator[Any]:
        yield np.ones(480, dtype=np.float32)
        first.set()
        gate.wait(2)
        yield np.ones(480, dtype=np.float32)

    fake = FakeBackend()
    fake.open_input = lambda dev, block: blocks()  # type: ignore[method-assign]
    monkeypatch.setattr(portio, "backend", lambda: fake)

    class Ctl:
        def __iter__(self) -> Iterator[str]:
            first.wait(2)
            yield "gain 0.25\n"
            gate.set()

    assert portio.passthrough("CABLE Output", "Speakers", 1.0, Ctl()) == 0
    assert fake.written[0].max() == pytest.approx(1.0, abs=0.01)
    assert fake.written[-1].max() == pytest.approx(0.25, abs=0.01)


def test_list_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(portio, "backend", lambda: FakeBackend())
    d = portio.list_json()
    assert d["default_sink"] == DEVS[0].name and DEVS[4].name not in d["sources"]


def test_capture_tool_off_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    assert pick_tool("auto", "default") == "portio"
    argv = build_command("portio", "incoming", "default")
    assert argv[-6:] == ["capture", "--kind", "sink", "--device", "default"][-6:] or "sink" in argv
    mic = build_command("portio", "outgoing", "default")
    assert mic[mic.index("--kind") + 1] == "source"
    from callsubs.audio.capture import CaptureUnavailable

    with pytest.raises(CaptureUnavailable, match="only possible on Linux"):
        pick_tool("auto", "app:firefox")


class FakeProc:
    def __init__(self) -> None:
        self.returncode: int | None = None
        self.lines: list[bytes] = []
        proc = self

        class In:
            def write(self, b: bytes) -> None:
                proc.lines.append(b)

            async def drain(self) -> None:
                return None

        self.stdin = In()

    def terminate(self) -> None:
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9

    async def wait(self) -> int:
        return self.returncode or 0


@pytest.fixture
def router_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    env: dict[str, Any] = {"default": "Speakers (Realtek Audio)", "spawned": []}
    monkeypatch.setattr(portio, "backend", lambda: FakeBackend())
    monkeypatch.setattr(portroute, "get_default_output", lambda: env["default"])

    def set_default(name: str) -> None:
        env["default"] = name

    monkeypatch.setattr(portroute, "set_default_output", set_default)

    async def spawn(argv: list[str], **_kw: Any) -> FakeProc:
        env["spawned"].append(argv)
        p = FakeProc()
        env.setdefault("procs", []).append(p)
        return p

    monkeypatch.setattr(portroute.proc, "spawn", spawn)
    return env


async def test_router_intercepts_and_restores(router_env: dict[str, Any], tmp_path: Path) -> None:
    r = portroute.PortRouter(tmp_path / "routing-port.json")
    real = await r.intercept_incoming(30)
    assert real == "Speakers (Realtek Audio)"
    assert router_env["default"].startswith("CABLE Input")
    assert r.capture_device.startswith("CABLE Output")
    saved = json.loads(r.path.read_text())
    assert saved["prev_default"] == "Speakers (Realtek Audio)" and saved["changed"]
    argv = router_env["spawned"][0]
    assert argv[argv.index("--gain") + 1] == "0.300"
    await r.set_original_volume("incoming", 10)
    assert router_env["procs"][0].lines[-1] == b"gain 0.100\n"
    with pytest.raises(portroute.NoVirtualCable):
        await r.virtual_mic(0)  # the only cable is already used for my sound
    await r.restore()
    assert router_env["default"] == "Speakers (Realtek Audio)"
    assert not r.path.exists()


async def test_stale_state_is_restored_at_the_next_start(router_env: dict[str, Any], tmp_path: Path) -> None:
    p = tmp_path / "routing-port.json"
    p.write_text(json.dumps({"prev_default": "Speakers (Realtek Audio)", "changed": True,
                             "cable": "CABLE Input (VB-Audio Virtual Cable)", "real_output": ""}))
    router_env["default"] = "CABLE Input (VB-Audio Virtual Cable)"
    assert await portroute.restore_stale(p)
    assert router_env["default"] == "Speakers (Realtek Audio)" and not p.exists()
    assert not await portroute.restore_stale(p)


async def test_virtual_mic_alone_uses_the_cable(router_env: dict[str, Any], tmp_path: Path) -> None:
    r = portroute.PortRouter(tmp_path / "s.json")
    into = await r.virtual_mic(0)
    assert into.startswith("CABLE Input")
    assert router_env["default"] == "Speakers (Realtek Audio)"  # the default output is not touched
    await r.restore()


def test_missing_cable_message_names_the_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    assert "VB-Audio" in portroute.missing_cable_message()
    monkeypatch.setattr(sys, "platform", "darwin")
    assert "BlackHole" in portroute.missing_cable_message()


def test_player_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs.dub import PacatPlayer, PortPlayer, make_player

    monkeypatch.setattr(sys, "platform", "linux")
    assert type(make_player("x", "incoming")) is PacatPlayer
    monkeypatch.setattr(sys, "platform", "darwin")
    assert type(make_player("x", "incoming")) is PortPlayer


def test_asyncio_import_used() -> None:
    assert asyncio.iscoroutinefunction(portroute.restore_stale)


async def test_a_failed_restore_keeps_the_state_for_the_next_try(router_env: dict[str, Any], tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    r = portroute.PortRouter(tmp_path / "routing-port.json")
    await r.intercept_incoming(30)

    def broken(_name: str) -> None:
        raise OSError("CoInitialize has not been called")

    monkeypatch.setattr(portroute, "set_default_output", broken)
    await r.restore()
    assert r.path.exists()  # the guard / the next start can still put the sound back
    assert not await portroute.restore_stale(r.path) and r.path.exists()
    monkeypatch.setattr(portroute, "set_default_output", lambda name: router_env.__setitem__("default", name))
    assert await portroute.restore_stale(r.path)
    assert router_env["default"] == "Speakers (Realtek Audio)" and not r.path.exists()
