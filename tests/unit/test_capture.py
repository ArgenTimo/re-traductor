from __future__ import annotations

import asyncio
import sys

import pytest

from callsubs.audio import capture as cap
from callsubs.audio.capture import AudioCapture, DefaultDeviceWatcher, build_command
from callsubs.audio.devices import App, Device, Devices, parse_pw_dump


def test_build_command_defaults() -> None:
    assert "--device=@DEFAULT_MONITOR@" in build_command("parec", "incoming", "default")
    assert "--device=@DEFAULT_SOURCE@" in build_command("parec", "outgoing", "default")
    pw = build_command("pw-record", "incoming", "default")
    assert pw[:3] == ["pw-record", "-P", "{ stream.capture.sink=true }"] and pw[-1] == "-"
    assert "stream.capture.sink=true" not in " ".join(build_command("pw-record", "outgoing", "default"))


def test_build_command_named_nodes_and_apps() -> None:
    devs = Devices(sinks=[Device("alsa_out", "Speakers", "40", "sink")],
                   apps=[App("Firefox", "Meet", "77", "firefox", "firefox")])
    assert "--device=alsa_out.monitor" in build_command("parec", "incoming", "alsa_out", devs)
    assert "--device=mic1" in build_command("parec", "outgoing", "mic1", devs)
    app = build_command("pw-record", "incoming", "app:firefox", devs)
    assert app[app.index("--target") + 1] == "77"
    with pytest.raises(cap.CaptureUnavailable):
        build_command("pw-record", "incoming", "app:zoom", devs)


def test_parse_pw_dump() -> None:
    raw = """[
     {"id": 1, "type": "PipeWire:Interface:Node", "info": {"props": {"media.class": "Audio/Sink",
       "node.name": "s1", "node.description": "Speakers", "object.serial": 10}}},
     {"id": 2, "type": "PipeWire:Interface:Node", "info": {"props": {"media.class": "Stream/Output/Audio",
       "node.name": "Firefox", "application.name": "Firefox", "media.name": "Звонок",
       "object.serial": 20, "application.process.binary": "firefox"}}},
     {"id": 3, "type": "PipeWire:Interface:Link", "info": {}}
    ]"""
    sinks, sources, apps = parse_pw_dump(raw)
    assert sinks[0].name == "s1" and not sources
    assert apps[0].media_name == "Звонок" and apps[0].serial == "20"
    assert Devices(apps=apps).find_app("FIREFOX") is apps[0]


FAKE = """
import sys, time
n = int(sys.argv[1])
for i in range(n):
    sys.stdout.buffer.write(bytes([i % 256, 0]) * 320)
sys.stdout.flush()
time.sleep(float(sys.argv[2]))
"""


async def test_capture_frames_drop_oldest_and_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cap, "pick_tool", lambda pref, src: "parec")
    argv = [sys.executable, "-c", FAKE, "30", "0"]
    monkeypatch.setattr(cap, "build_command", lambda tool, lane, src, devs=None: argv)
    backlog: list[float] = []
    reconnects: list[str] = []
    errors: list[str] = []
    c = AudioCapture("incoming", max_queue_sec=0.2, on_backlog=backlog.append,
                     on_reconnect=reconnects.append, on_error=errors.append)  # queue of 10 frames
    task = asyncio.create_task(c.run())
    for _ in range(200):
        await asyncio.sleep(0.02)
        if c.restarts >= 1 and reconnects:
            break
    await c.stop()
    await asyncio.wait_for(task, 5)
    assert c.queue.qsize() == 10
    assert c.dropped_frames >= 20 and backlog
    assert errors and "exited" in errors[0]
    assert reconnects == ["restart"]
    frames = [c.queue.get_nowait() for _ in range(10)]
    assert all(f.pcm.shape == (320,) for f in frames)
    assert frames[-1].t > frames[0].t


async def test_default_watcher_restarts_only_default_followers(monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = iter([("sinkB", "srcA")])

    async def fake_defaults() -> tuple[str, str]:
        return next(defaults)

    monkeypatch.setattr(cap, "get_defaults", fake_defaults)
    inc = AudioCapture("incoming")
    out = AudioCapture("outgoing")
    pinned = AudioCapture("incoming", source="alsa_out")
    w = DefaultDeviceWatcher([inc, out, pinned])
    w._defaults = ("sinkA", "srcA")
    await w.handle_line("Event 'change' on server #0\n")
    assert inc._restart.is_set() and not out._restart.is_set() and not pinned._restart.is_set()


def test_parse_pw_dump_multiple_arrays() -> None:
    def node(i: int, mc: str, name: str) -> str:
        props = f'{{"media.class": "{mc}", "node.name": "{name}"}}'
        return f'{{"id": {i}, "type": "PipeWire:Interface:Node", "info": {{"props": {props}}}}}'

    a = f"[{node(1, 'Audio/Sink', 's')}]"
    b = f'[{{"id": 1, "info": null}}, {node(2, "Audio/Source", "m")}]'
    sinks, sources, _ = parse_pw_dump(a + "\n" + b + "\n")
    assert not sinks and [d.name for d in sources] == ["m"]
