"""Control panel ↔ core process state machine (gui/core.py) with a fake control socket."""

from __future__ import annotations

from typing import Any

import pytest

from callsubs.gui.core import CoreController
from callsubs.ipc import ControlError


class FakeProc:
    def __init__(self) -> None:
        self.returncode: int | None = None
        self.killed = False

    def poll(self) -> int | None:
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


class FakeCore:
    """What the control socket would answer."""

    def __init__(self) -> None:
        self.up = False
        self.paused = False
        self.phase = "starting"
        self.sent: list[str] = []

    def request(self, msg: dict[str, Any], timeout: float) -> dict[str, Any]:
        self.sent.append(msg["cmd"])
        if not self.up:
            raise ControlError("no running callsubs session")
        cmd = msg["cmd"]
        if cmd == "pause":
            self.paused = True
        elif cmd == "resume":
            self.paused = False
        elif cmd == "quit":
            self.up = False
        return {"ok": True, "paused": self.paused, "startup": {"phase": self.phase}}


class Clock:
    t = 0.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def env() -> tuple[CoreController, FakeCore, list[FakeProc], Clock]:
    core = FakeCore()
    procs: list[FakeProc] = []
    clock = Clock()

    def spawn(argv: list[str]) -> FakeProc:
        assert argv[1:5] == ["-m", "callsubs", "start", "--no-tray"]
        p = FakeProc()
        procs.append(p)
        core.up = True
        return p

    return CoreController(None, core.request, spawn, clock), core, procs, clock


def test_switch_on_starts_and_becomes_on_when_ready(env: Any) -> None:
    c, core, procs, _clock = env
    c.switch_on()
    assert c.state == "starting" and len(procs) == 1 and c.switch_checked
    c.poll(10)
    assert c.state == "starting"  # still loading models
    core.phase = "ready"
    c.poll(10)
    assert c.state == "on"


def test_switch_off_keeps_models_warm_then_quits(env: Any) -> None:
    c, core, procs, clock = env
    c.switch_on()
    core.phase = "ready"
    c.poll(10)
    c.switch_off(keep_warm_min=10)
    assert c.state == "paused" and core.paused and not c.switch_checked
    c.switch_on()  # instant: resume, no new process
    assert c.state == "on" and len(procs) == 1 and not core.paused
    c.switch_off(keep_warm_min=10)
    clock.t += 601
    c.poll(10)
    assert c.state == "stopping" and "quit" in core.sent
    procs[0].returncode = 0
    c.poll(10)
    assert c.state == "off"


def test_switch_off_without_warm_period_stops(env: Any) -> None:
    c, core, procs, _clock = env
    c.switch_on()
    core.phase = "ready"
    c.poll(0)
    c.switch_off(keep_warm_min=0)
    assert c.state == "stopping"
    procs[0].returncode = 0
    c.poll(0)
    assert c.state == "off"


def test_core_crash_during_start_is_an_error(env: Any) -> None:
    c, core, procs, _clock = env
    c.switch_on()
    core.up = False
    procs[0].returncode = 2
    c.poll(10)
    assert c.state == "error" and c.error


def test_attaches_to_a_core_started_elsewhere(env: Any) -> None:
    c, core, procs, _clock = env
    core.up = True
    core.phase = "ready"
    c.poll(10)
    assert c.state == "on" and not procs
    c.switch_on()
    assert not procs


def test_restart_stops_then_starts_again(env: Any) -> None:
    c, core, procs, _clock = env
    c.switch_on()
    core.phase = "ready"
    c.poll(10)
    c.restart()
    assert c.state == "stopping"
    procs[0].returncode = 0
    c.poll(10)
    assert c.state == "starting" and len(procs) == 2


def test_stuck_core_is_killed(env: Any) -> None:
    c, core, procs, clock = env
    c.switch_on()
    core.phase = "ready"
    c.poll(10)
    core.request = lambda msg, timeout: (_ for _ in ()).throw(ControlError("hung"))  # type: ignore[method-assign]
    c.request = core.request
    c.stop()
    clock.t += 9
    c.poll(10)
    assert procs[0].killed


def test_crash_during_start_is_retried_then_falls_back_to_cpu(env: Any) -> None:
    c, core, procs, _clock = env
    c.switch_on()
    for n in (1, 2):
        core.up = False
        procs[-1].returncode = -6  # SIGABRT from a CUDA init failure
        c.poll(10)
        assert c.state == "starting" and len(procs) == n + 1
    assert c._env == {"CALLSUBS_ASR__DEVICE": "cpu"} and c.warning
    core.up = False
    procs[-1].returncode = -6
    c.poll(10)
    assert c.state == "error"
