"""Sound interception on Windows and macOS (DL-94): the same idea as ``routing.py`` with a virtual cable
instead of PipeWire modules.

incoming — what I hear: the system's default output becomes the cable (VB-Audio Virtual Cable /
  BlackHole), so programs play into it; the incoming lane records the cable; a pass-through worker plays
  the original into my real output at ``original_volume`` %, and the dub plays there too — it never
  reaches the cable, so it is never recognised again. On macOS, which cannot record what the speakers
  play, the subtitles use this even without dubbing (at 100 %).
outgoing — what the other side hears: the dub plays into a (second) cable; the call app uses that cable's
  other end as its microphone ("CABLE Output" / "BlackHole 16ch"). My real microphone stays the default.

Only the default output device is changed. It is written to a state file first; ``restore()`` puts it
back on exit, the guard process (``audio/guard.py``) does it if the core dies, and the next start does it
if both died (power loss).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from callsubs import logs, paths, proc

log = logs.get("portroute")

WINDOWS_CABLE = "https://vb-audio.com/Cable/"
MAC_BLACKHOLE = "https://existential.audio/blackhole/"


class NoVirtualCable(RuntimeError):
    pass


def missing_cable_message() -> str:
    if sys.platform == "win32":
        return ("dubbing needs the free VB-Audio Virtual Cable (" + WINDOWS_CABLE + "): install it, restart the "
                "computer, start again")
    return ("the computer's sound needs the free BlackHole 2ch driver (" + MAC_BLACKHOLE + " or `brew install "
            "--cask blackhole-2ch`): install it, start again")


def state_file() -> Path:
    return paths.state_dir() / "routing-port.json"


@dataclass
class PortState:
    prev_default: str = ""  # the default output before (macOS: a name; Windows: each role's device id)
    changed: bool = False
    cable: str = ""  # the cable we made the default
    real_output: str = ""

    @property
    def real_sink(self) -> str:  # the name the Linux state uses (status, panel)
        return self.real_output


# ---------------------------------------------------------------- the default output device


@contextlib.contextmanager
def _com() -> Iterator[None]:
    """COM for this thread: pycaw is called from executor threads, and comtypes initialises COM only in
    the thread that imported it first."""
    import comtypes  # type: ignore[import-not-found,unused-ignore]

    comtypes.CoInitialize()
    try:
        yield
    finally:
        comtypes.CoUninitialize()


WIN_ROLES = ("eConsole", "eMultimedia", "eCommunications")


def get_default_output() -> str:
    """What to put back later: on Windows the device of each role (a user may have a headset for calls and
    speakers for the rest), as ``win:{json}``; on macOS the device name."""
    if sys.platform == "win32":
        from pycaw.constants import EDataFlow, ERole  # type: ignore[import-not-found,unused-ignore]
        from pycaw.pycaw import AudioUtilities  # type: ignore[import-not-found,unused-ignore]

        with _com():
            en = AudioUtilities.GetDeviceEnumerator()
            ids = {r: str(en.GetDefaultAudioEndpoint(EDataFlow.eRender.value, getattr(ERole, r).value).GetId())
                   for r in WIN_ROLES}
        return "win:" + json.dumps(ids)
    if sys.platform == "darwin":
        return _mac().default_output_name()
    raise RuntimeError("default output switching is for Windows and macOS")


def set_default_output(name: str) -> None:
    """``name``: a device name (all roles), or what ``get_default_output`` returned."""
    if sys.platform == "win32":
        if name.startswith("win:"):
            _win_restore(json.loads(name[4:]))
        else:
            _win_set_default(name)
    elif sys.platform == "darwin":
        _mac().set_default_output(name)
    else:
        raise RuntimeError("default output switching is for Windows and macOS")


def _win_set_default(name: str) -> None:
    from pycaw.constants import EDataFlow, ERole  # type: ignore[import-not-found,unused-ignore]
    from pycaw.pycaw import AudioUtilities  # type: ignore[import-not-found,unused-ignore]

    with _com():
        for dev in AudioUtilities.GetAllDevices(EDataFlow.eRender.value):
            if str(dev.FriendlyName or "") == name and str(dev.state).endswith("Active"):
                AudioUtilities.SetDefaultDevice(dev.id, [ERole.eConsole, ERole.eMultimedia, ERole.eCommunications])
                return
    raise RuntimeError(f"no active output device {name!r}")


def _win_restore(ids: dict[str, str]) -> None:
    from pycaw.constants import ERole  # type: ignore[import-not-found,unused-ignore]
    from pycaw.pycaw import AudioUtilities  # type: ignore[import-not-found,unused-ignore]

    with _com():
        for role, dev_id in ids.items():
            AudioUtilities.SetDefaultDevice(dev_id, [getattr(ERole, role)])


class _CoreAudio:
    """The few Core Audio calls needed, through ctypes (no compiled helper)."""

    def __init__(self) -> None:
        import ctypes

        self.c = ctypes
        self.ca = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        self.cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")

        class Addr(ctypes.Structure):
            _fields_ = [("mSelector", ctypes.c_uint32), ("mScope", ctypes.c_uint32),
                        ("mElement", ctypes.c_uint32)]

        self.Addr = Addr
        u32p = ctypes.POINTER(ctypes.c_uint32)
        self.ca.AudioObjectGetPropertyDataSize.argtypes = [ctypes.c_uint32, ctypes.POINTER(Addr), ctypes.c_uint32,
                                                           ctypes.c_void_p, u32p]
        self.ca.AudioObjectGetPropertyData.argtypes = [ctypes.c_uint32, ctypes.POINTER(Addr), ctypes.c_uint32,
                                                       ctypes.c_void_p, u32p, ctypes.c_void_p]
        self.ca.AudioObjectSetPropertyData.argtypes = [ctypes.c_uint32, ctypes.POINTER(Addr), ctypes.c_uint32,
                                                       ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        self.cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        self.cf.CFStringGetCString.restype = ctypes.c_bool
        self.cf.CFRelease.argtypes = [ctypes.c_void_p]

    @staticmethod
    def code(s: str) -> int:
        return int.from_bytes(s.encode(), "big")

    def _addr(self, sel: str, scope: str = "glob") -> Any:
        return self.Addr(self.code(sel), self.code(scope), 0)

    def devices(self) -> list[int]:
        c = self.c
        a = self._addr("dev#")
        size = c.c_uint32(0)
        if self.ca.AudioObjectGetPropertyDataSize(1, c.byref(a), 0, None, c.byref(size)):
            return []
        n = size.value // 4
        arr = (c.c_uint32 * n)()
        if self.ca.AudioObjectGetPropertyData(1, c.byref(a), 0, None, c.byref(size), arr):
            return []
        return list(arr)

    def name(self, dev: int) -> str:
        c = self.c
        a = self._addr("lnam")
        ref = c.c_void_p()
        size = c.c_uint32(c.sizeof(ref))
        if self.ca.AudioObjectGetPropertyData(dev, c.byref(a), 0, None, c.byref(size), c.byref(ref)) or not ref:
            return ""
        buf = c.create_string_buffer(512)
        ok = self.cf.CFStringGetCString(ref, buf, 512, 0x08000100)  # UTF-8
        self.cf.CFRelease(ref)
        return buf.value.decode() if ok else ""

    def _default(self) -> int:
        c = self.c
        a = self._addr("dOut")
        dev = c.c_uint32(0)
        size = c.c_uint32(4)
        self.ca.AudioObjectGetPropertyData(1, c.byref(a), 0, None, c.byref(size), c.byref(dev))
        return int(dev.value)

    def default_output_name(self) -> str:
        return self.name(self._default())

    def set_default_output(self, name: str) -> None:
        c = self.c
        for dev in self.devices():
            if self.name(dev) == name:
                a = self._addr("dOut")
                v = c.c_uint32(dev)
                if self.ca.AudioObjectSetPropertyData(1, c.byref(a), 0, None, 4, c.byref(v)):
                    raise RuntimeError(f"cannot make {name!r} the default output")
                return
        raise RuntimeError(f"no output device {name!r}")


_ca: _CoreAudio | None = None


def _mac() -> _CoreAudio:
    global _ca
    if _ca is None:
        _ca = _CoreAudio()
    return _ca


# ---------------------------------------------------------------- the router


class PortRouter:
    """The part of ``AudioRouter``'s interface the core uses, for Windows and macOS."""

    def __init__(self, state_path: Path | None = None) -> None:
        self.path = state_path or state_file()
        self.state = PortState()
        self.separator: Any = None  # voice separation is Linux-only (DL-76)
        self.passes: dict[str, asyncio.subprocess.Process] = {}
        self.capture_device = ""  # what the incoming lane records once intercepted
        self._used: list[str] = []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(asdict(self.state), f)
        tmp.replace(self.path)

    async def _devices(self) -> list[Any]:
        from callsubs.audio import portio

        def read() -> list[Any]:
            b = portio.backend()
            try:
                return b.devices()
            finally:
                b.close()

        return await asyncio.get_running_loop().run_in_executor(None, read)

    async def _cable(self) -> tuple[str, str]:
        from callsubs.audio import portio

        pair = portio.virtual_pair(await self._devices(), tuple(self._used))
        if pair is None:
            raise NoVirtualCable(missing_cable_message())
        self._used.append(pair[0].name)
        return pair[0].name, pair[1].name

    async def intercept_incoming(self, original_volume: int, voice_cut_db: float = 0.0,
                                 separate: tuple[str, int] | None = None, real_sink: str = "") -> str:
        from callsubs.audio import portio

        loop = asyncio.get_running_loop()
        def find_real() -> portio.PortDevice | None:
            b = portio.backend()
            try:
                return portio.real_output(b, real_sink)
            finally:
                b.close()

        real = await loop.run_in_executor(None, find_real)
        if real is None:
            raise RuntimeError("cannot find my real audio output")
        play_into, record_from = await self._cable()
        s = self.state
        s.real_output = real.name
        s.prev_default = s.prev_default or await loop.run_in_executor(None, get_default_output)
        s.cable = play_into
        self._save()
        await loop.run_in_executor(None, set_default_output, play_into)
        s.changed = True
        self._save()
        self.capture_device = record_from
        await self._pass("incoming", record_from, real.name, original_volume)
        log.info("incoming sound intercepted", cable=play_into, real_output=real.name)
        return real.name

    async def virtual_mic(self, original_volume: int, original_source: str | None = None,
                          voice_cut_db: float = 0.0, background_volume: int | None = None) -> str:
        play_into, record_from = await self._cable()
        if original_volume > 0:
            src = self.capture_device if original_source and self.capture_device else ""
            if src:  # the film's own sound, quieter, under the dub for the viewer
                await self._pass("outgoing", src, play_into, original_volume)
        log.info("virtual microphone ready", play_into=play_into, call_app_microphone=record_from)
        return play_into

    async def _pass(self, direction: str, src: str, dst: str, volume: int) -> None:
        argv = proc.module_argv("callsubs.audio.portio", "pass", "--src", src, "--dst", dst,
                                "--gain", f"{volume / 100:.3f}")
        self.passes[direction] = await proc.spawn(argv, stdin=asyncio.subprocess.PIPE,
                                                  stdout=asyncio.subprocess.DEVNULL,
                                                  stderr=asyncio.subprocess.DEVNULL)

    async def start_separation(self) -> bool:
        return False

    async def separation_failed(self) -> None:
        return None

    async def set_original_volume(self, direction: str, percent: int) -> None:
        p = self.passes.get(direction)
        if p is not None and p.stdin is not None and p.returncode is None:
            with contextlib.suppress(OSError, ConnectionError):
                p.stdin.write(f"gain {percent / 100:.3f}\n".encode())
                await p.stdin.drain()

    async def follow_new_streams(self) -> int:
        return 0  # programs follow the default output; one pinned to a device is not intercepted

    async def stolen(self) -> list[tuple[str, str]]:
        return []

    async def restore(self) -> None:
        for p in self.passes.values():
            await proc.terminate(p)
        self.passes.clear()
        done = await restore_state(self.state)
        self.state = PortState()
        self._used.clear()
        if done:  # otherwise the guard and the next start try again from the file
            with contextlib.suppress(OSError):
                self.path.unlink()


async def restore_state(s: PortState) -> bool:
    """True when nothing is left to undo; False keeps the state file for the guard / the next start."""
    if not s.changed:
        return True
    loop = asyncio.get_running_loop()
    for back in dict.fromkeys(x for x in (s.prev_default, s.real_output) if x and x != s.cable):
        try:
            await loop.run_in_executor(None, set_default_output, back)
            log.info("default output restored")
            return True
        except Exception as e:  # the device is gone (headphones unplugged): the next one
            log.warning("cannot restore the default output", error=str(e))
    return False


def load_state(path: Path) -> PortState | None:
    try:
        return PortState(**json.loads(path.read_text()))
    except (OSError, ValueError, TypeError):
        return None


async def restore_stale(path: Path | None = None) -> bool:
    p = path or state_file()
    st = load_state(p)
    if st is None:
        return False
    if not await restore_state(st):
        return False
    with contextlib.suppress(OSError):
        p.unlink()
    return True
