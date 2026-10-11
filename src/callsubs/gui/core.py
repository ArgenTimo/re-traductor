"""The control panel's view of the core process (no Qt here, unit-tested).

The panel does not run the pipeline itself: it starts ``python -m callsubs start --no-tray``
as a child process and talks to it over the control socket (ARCHITECTURE §4). The switch:

- on → resume a warm (paused) core instantly, else start a new one;
- off → pause at once (capture stops, subtitles disappear); the models stay loaded for
  ``ui.keep_warm_min`` minutes so that switching on again is instant, then the core quits.

A core that was started elsewhere (``callsubs start`` in a terminal) is attached to as well.
"""

from __future__ import annotations

import contextlib
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from callsubs import paths, proc
from callsubs.ipc import ControlError, control_request

Request = Callable[[dict[str, Any], float], dict[str, Any]]
LOG_MAX_BYTES = 5_000_000


def core_log_path() -> Path:
    return paths.state_dir() / "callsubs.log"


def _open_log() -> IO[bytes]:
    p = core_log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        if p.stat().st_size > LOG_MAX_BYTES:
            p.replace(p.with_suffix(".log.1"))
    return open(p, "ab")


def _default_request(msg: dict[str, Any], timeout: float) -> dict[str, Any]:
    return control_request(msg, timeout=timeout)


class CoreController:
    """States: off | starting | on | paused | stopping | error."""

    def __init__(self, config_path: Path | None = None, request: Request | None = None,
                 spawn: Callable[[list[str]], Any] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.config_path = config_path
        self.request = request or _default_request
        self._spawn = spawn or self._popen
        self.clock = clock
        self.proc: Any = None
        self.state = "off"
        self.status: dict[str, Any] | None = None
        self.error = ""
        self.paused_at: float | None = None
        self.stop_requested_at: float | None = None
        self._spawned_at: float | None = None
        self._restart_pending = False
        self.retries = 0  # automatic re-starts after a crash during start-up (CUDA init flakes)
        self.warning = ""
        self._env: dict[str, str] = {}

    # ---------------------------------------------------------------- process

    def argv(self) -> list[str]:
        argv = proc.module_argv("callsubs", "start", "--no-tray")
        if self.config_path is not None:
            argv += ["--config", str(self.config_path)]
        return argv

    def _popen(self, argv: list[str]) -> subprocess.Popen[bytes]:
        import os

        log = _open_log()
        try:
            return subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                    start_new_session=False, **proc.no_console(),
                                    env={**os.environ, **self._env} if self._env else None)
        finally:
            log.close()

    def _alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def send(self, msg: dict[str, Any], timeout: float = 1.0) -> dict[str, Any] | None:
        try:
            return self.request(msg, timeout)
        except ControlError:
            return None

    # ---------------------------------------------------------------- switch

    def switch_on(self) -> None:
        self.error = ""
        if self.state == "paused" and self.send({"cmd": "resume"}) is not None:
            self.state, self.paused_at = "on", None
            return
        if self.state in ("on", "starting"):
            return
        if self.send({"cmd": "status"}, 0.5) is not None:  # attached: a core is already running
            self.send({"cmd": "resume"})
            self.state = "on"
            return
        self.retries = 0
        self.warning = ""
        self._env = {}
        self._start()

    def _start(self) -> None:
        self.proc = self._spawn(self.argv())
        self._spawned_at = self.clock()
        self.state = "starting"

    def switch_off(self, keep_warm_min: float) -> None:
        if self.state in ("off", "stopping"):
            return
        if keep_warm_min > 0 and self.state == "on" and self.send({"cmd": "pause"}) is not None:
            self.state, self.paused_at = "paused", self.clock()
            return
        self.stop()

    def stop(self) -> None:
        self.send({"cmd": "quit"})
        self.state = "stopping"
        self.stop_requested_at = self.clock()
        self.paused_at = None

    def restart(self) -> None:
        """Apply settings that need a new process (languages, engines, devices)."""
        self.stop()
        self._restart_pending = True

    # ---------------------------------------------------------------- polling

    def poll(self, keep_warm_min: float) -> dict[str, Any] | None:
        st = self.send({"cmd": "status"}, 0.4)
        self.status = st
        now = self.clock()
        if self.state == "stopping":
            if st is None and not self._alive():
                self.state = "off"
                if self._restart_pending:
                    self._restart_pending = False
                    self.switch_on()
            elif self.stop_requested_at is not None and now - self.stop_requested_at > 8 and self._alive():
                self.proc.kill()  # did not stop in time
            return st
        if st is None:
            if self.state == "starting":
                if self.proc is not None and self.proc.poll() is not None:
                    code = self.proc.returncode
                    if code is not None and (code < 0 or code >= 128) and self.retries < 2:
                        # killed by a signal while loading (seen: a CUDA initialisation abort after the
                        # GPU woke up from power saving): try again, the second time without the GPU ASR
                        self.retries += 1
                        if self.retries == 2:
                            self._env = {"CALLSUBS_ASR__DEVICE": "cpu"}
                            self.warning = "speech recognition fell back to the CPU after a GPU start failure"
                        self._start()
                        return st
                    self.state = "error"
                    self.error = self._last_log_line() or f"exited with code {code}"
                elif self._spawned_at is not None and now - self._spawned_at > 180:
                    self.state = "error"
                    self.error = "the core did not answer for 3 minutes"
            elif self.state in ("on", "paused"):
                self.state = "error" if self.proc is not None and self.proc.poll() not in (None, 0) else "off"
                if self.state == "error":
                    self.error = self._last_log_line() or "the core stopped"
            return st
        if self.state in ("off", "error"):
            self.state = "paused" if st.get("paused") else "on"  # attached to a running core
        elif self.state == "starting" and (st.get("startup") or {}).get("phase") == "ready":
            self.state = "on"
        if self.state == "paused":
            if self.paused_at is None:
                self.paused_at = now
            if keep_warm_min <= 0 or now - self.paused_at >= keep_warm_min * 60:
                self.stop()  # nobody switched it back on: free the memory
        return st

    @staticmethod
    def _last_log_line() -> str:
        try:
            lines = core_log_path().read_text(errors="replace").strip().splitlines()
        except OSError:
            return ""
        for line in reversed(lines[-30:]):
            if "callsubs:" in line or "error" in line.lower():
                return line.strip()[-300:]
        return ""

    @property
    def running(self) -> bool:
        return self.state in ("starting", "on", "paused")

    @property
    def switch_checked(self) -> bool:
        return self.state in ("starting", "on")
