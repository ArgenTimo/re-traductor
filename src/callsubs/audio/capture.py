"""Passive PipeWire capture through ``parec`` / ``pw-record`` subprocesses (AUDIO.md §2, §4).

Output: 20 ms frames (320 samples) of float32 mono 16 kHz in a bounded queue (5 s). When the
consumer falls behind, the OLDEST frames are dropped and ``on_backlog`` is called.
The capture process is restarted with backoff when it exits, and on request (default
device changed, application reappeared).
"""

from __future__ import annotations

import asyncio
import contextlib
import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from callsubs import logs
from callsubs.audio.devices import Devices, get_defaults, list_devices
from callsubs.config import Lane
from callsubs.proc import no_console

log = logs.get("capture")

SR = 16000
FRAME_SAMPLES = 320
FRAME_BYTES = FRAME_SAMPLES * 2
FRAME_SEC = FRAME_SAMPLES / SR
Tool = Literal["parec", "pw-record", "portio"]


@dataclass(frozen=True, slots=True)
class Frame:
    pcm: npt.NDArray[np.float32]
    t: float  # lane audio time at the END of this frame (seconds of delivered audio)


class CaptureUnavailable(RuntimeError):
    pass


def pick_tool(preferred: str, source: str) -> Tool:
    import sys

    if not sys.platform.startswith("linux"):  # Windows / macOS: PortAudio workers (DL-94)
        if source.startswith("app:"):
            raise CaptureUnavailable("capturing a single application is only possible on Linux")
        return "portio"
    has_parec, has_pw = shutil.which("parec") is not None, shutil.which("pw-record") is not None
    if source.startswith("app:"):
        if not has_pw:
            raise CaptureUnavailable("capturing a single application needs pw-record (pipewire-bin)")
        return "pw-record"
    if preferred == "parec" and has_parec:
        return "parec"
    if preferred == "pw-record" and has_pw:
        return "pw-record"
    if preferred not in ("auto", "parec", "pw-record"):
        raise CaptureUnavailable(f"unknown capture tool {preferred!r}")
    if has_parec:
        return "parec"
    if has_pw:
        return "pw-record"
    raise CaptureUnavailable("neither parec nor pw-record found (install pulseaudio-utils or pipewire-bin)")


def build_command(tool: Tool, lane: Lane, source: str, devices: Devices | None = None) -> list[str]:
    """argv for one capture process (never a shell string)."""
    is_sink_node = False
    target: str | None = None
    if source == "default":
        is_sink_node = lane == "incoming"
    elif source.startswith("app:"):
        app = devices.find_app(source[4:]) if devices else None
        if app is None:
            raise CaptureUnavailable(f"application {source[4:]!r} is not playing audio right now")
        target = app.serial
    else:
        target = source
        is_sink_node = devices.is_sink(source) if devices else lane == "incoming"
    if tool == "portio":
        from callsubs.proc import module_argv

        return module_argv("callsubs.audio.portio", "capture", "--kind", "sink" if is_sink_node else "source",
                           "--device", target or "default")
    if tool == "parec":
        if target is None:
            dev = "@DEFAULT_MONITOR@" if is_sink_node else "@DEFAULT_SOURCE@"
        else:
            dev = f"{target}.monitor" if is_sink_node and not target.endswith(".monitor") else target
        return ["parec", f"--device={dev}", "--format=s16le", f"--rate={SR}", "--channels=1", "--raw",
                "--latency-msec=20", f"--client-name=callsubs-{lane}"]
    cmd = ["pw-record"]
    if is_sink_node:
        cmd += ["-P", "{ stream.capture.sink=true }"]
    if target is not None:
        cmd += ["--target", target]
    return [*cmd, "--rate", str(SR), "--channels", "1", "--format", "s16", "--latency", "20ms",
            "-P", f"{{ node.name=callsubs-{lane} }}", "-"]


BacklogCb = Callable[[float], None]
EventCb = Callable[[str], None]


class AudioCapture:
    def __init__(
        self,
        lane: Lane,
        source: str = "default",
        tool: str = "auto",
        max_queue_sec: float = 5.0,
        on_backlog: BacklogCb | None = None,
        on_reconnect: EventCb | None = None,
        on_error: EventCb | None = None,
        on_recovered: Callable[[], None] | None = None,
        devices_provider: Callable[[], Awaitable[Devices]] = list_devices,
    ) -> None:
        self.lane = lane
        self.source = source
        self.tool_pref = tool
        self.queue: asyncio.Queue[Frame] = asyncio.Queue(maxsize=max(1, int(max_queue_sec / FRAME_SEC)))
        self.dropped_frames = 0
        self.samples = 0
        self.restarts = 0
        self.tool: Tool | None = None
        self._on_backlog = on_backlog
        self._on_reconnect = on_reconnect
        self._on_error = on_error
        self._on_recovered = on_recovered
        self._devices = devices_provider
        self._proc: asyncio.subprocess.Process | None = None
        self._restart = asyncio.Event()
        self._stopping = False
        self._failing = False
        self.paused = False

    @property
    def backlog_ms(self) -> float:
        return self.queue.qsize() * FRAME_SEC * 1000

    @property
    def follows_default(self) -> bool:
        return self.source == "default"

    def request_restart(self, reason: str) -> None:
        log.info("capture restart requested", lane=self.lane, reason=reason)
        self._restart.set()

    async def stop(self) -> None:
        self._stopping = True
        self._restart.set()
        await self._kill()

    async def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.returncode is not None:
            return
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), 2.0)
        except TimeoutError:
            proc.kill()
            await proc.wait()

    def _put(self, pcm16: bytes) -> None:
        pcm = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        self.samples += FRAME_SAMPLES
        frame = Frame(pcm, self.samples / SR)
        if self.paused:
            return
        if self.queue.full():
            self.queue.get_nowait()
            self.dropped_frames += 1
            if self._on_backlog and self.dropped_frames % 25 == 1:
                self._on_backlog(self.backlog_ms)
        self.queue.put_nowait(frame)

    async def run(self) -> None:
        """Supervise the capture process until :meth:`stop`."""
        backoff = 0.5
        first = True
        while not self._stopping:
            try:
                devices = await self._devices() if self.source != "default" else None
                self.tool = pick_tool(self.tool_pref, self.source)
                cmd = build_command(self.tool, self.lane, self.source, devices)
            except Exception as e:  # CaptureUnavailable, broken pw-dump output, ...
                self._fail(str(e))
                await self._sleep_or_restart(2.0 if self.source.startswith("app:") else backoff)
                backoff = min(backoff * 2, 5.0)
                continue
            exe = shutil.which(cmd[0]) or cmd[0]
            log.info("capture start", lane=self.lane, tool=self.tool, argv=" ".join(cmd[1:]))
            try:
                self._proc = await asyncio.create_subprocess_exec(
                    exe, *cmd[1:], stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    stdin=asyncio.subprocess.DEVNULL, **no_console())
            except OSError as e:
                self._fail(f"cannot start {cmd[0]}: {e}")
                await self._sleep_or_restart(backoff)
                backoff = min(backoff * 2, 5.0)
                continue
            if not first and self._on_reconnect:
                self._on_reconnect("restart")
            first = False
            started = asyncio.get_running_loop().time()
            reason = await self._pump(self._proc)
            await self._kill()
            ran = asyncio.get_running_loop().time() - started
            if self._stopping:
                break
            if reason == "restart":
                backoff = 0.5
                continue
            self.restarts += 1
            self._fail(f"{cmd[0]} exited ({reason})")
            if ran > 10:
                backoff = 0.5
            await self._sleep_or_restart(backoff)
            backoff = min(backoff * 2, 5.0)

    def _fail(self, msg: str) -> None:
        if not self._failing:
            log.warning("capture problem", lane=self.lane, msg=msg)
        self._failing = True
        if self._on_error:
            self._on_error(msg)

    async def _sleep_or_restart(self, delay: float) -> None:
        self._restart.clear()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._restart.wait(), delay)

    async def _pump(self, proc: asyncio.subprocess.Process) -> str:
        assert proc.stdout is not None
        self._restart.clear()
        restart_wait = asyncio.create_task(self._restart.wait())
        try:
            while True:
                read = asyncio.create_task(proc.stdout.readexactly(FRAME_BYTES))
                done, _ = await asyncio.wait({read, restart_wait}, return_when=asyncio.FIRST_COMPLETED)
                if restart_wait in done:
                    read.cancel()
                    with contextlib.suppress(asyncio.CancelledError, asyncio.IncompleteReadError):
                        await read
                    return "restart"
                try:
                    data = read.result()
                except asyncio.IncompleteReadError:
                    err = b""
                    if proc.stderr is not None:
                        with contextlib.suppress(TimeoutError):
                            err = await asyncio.wait_for(proc.stderr.read(400), 0.5)
                    return err.decode(errors="replace").strip() or f"exit code {proc.returncode}"
                if self._failing:
                    self._failing = False
                    log.info("capture recovered", lane=self.lane)
                    if self._on_recovered:
                        self._on_recovered()
                self._put(data)
        finally:
            restart_wait.cancel()


class DefaultDeviceWatcher:
    """``pactl subscribe`` → restart captures that follow the default sink/source (AUDIO §4)."""

    def __init__(self, captures: list[AudioCapture]) -> None:
        self.captures = captures
        self._proc: asyncio.subprocess.Process | None = None
        self._stopping = False
        self._defaults: tuple[str, str] = ("", "")

    async def stop(self) -> None:
        self._stopping = True
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._proc.wait(), 2)

    async def run(self) -> None:
        exe = shutil.which("pactl")
        import sys

        if exe is None and not sys.platform.startswith("linux"):
            await self._poll()  # Windows / macOS: no event stream, look every 2 s
            return
        if exe is None:
            log.warning("pactl not found: default-device changes will not be followed")
            return
        self._defaults = await get_defaults()
        while not self._stopping:
            self._proc = await asyncio.create_subprocess_exec(
                exe, "subscribe", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            assert self._proc.stdout is not None
            while line := await self._proc.stdout.readline():
                await self.handle_line(line.decode(errors="replace"))
            if not self._stopping:
                await asyncio.sleep(1.0)

    async def _poll(self) -> None:
        self._defaults = await get_defaults()
        while not self._stopping:
            await asyncio.sleep(2.0)
            await self.handle_line("'change' on server")

    async def handle_line(self, line: str) -> None:
        if "on server" in line and "'change'" in line:
            new = await get_defaults()
            old, self._defaults = self._defaults, new
            if new[0] != old[0]:
                self._notify("incoming", f"default sink {old[0]} → {new[0]}")
            if new[1] != old[1]:
                self._notify("outgoing", f"default source {old[1]} → {new[1]}")
        elif "'new' on sink-input" in line:
            for c in self.captures:
                if c.source.startswith("app:") and c._failing:
                    c.request_restart("new sink-input")

    def _notify(self, lane: Lane, reason: str) -> None:
        for c in self.captures:
            if c.lane == lane and c.follows_default:
                c.request_restart(reason)
