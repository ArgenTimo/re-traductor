"""Device and playing-application enumeration (AUDIO.md §3).

The graph comes from ``pw-dump`` (always valid JSON). ``pactl -f json`` is not used for
listing: on PipeWire 1.0.5 it aborts with "Invalid non-ASCII character" when a stream has a
non-ASCII media name (e.g. Cyrillic browser tab titles). Defaults come from
``pactl get-default-sink/source`` (plain text).
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Device:
    name: str
    description: str
    serial: str
    kind: str  # "sink" | "source"


@dataclass(frozen=True, slots=True)
class App:
    app_name: str
    media_name: str
    serial: str
    node_name: str
    binary: str


@dataclass
class Devices:
    default_sink: str = ""
    default_source: str = ""
    sinks: list[Device] = field(default_factory=list)
    sources: list[Device] = field(default_factory=list)
    apps: list[App] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def find_app(self, name: str) -> App | None:
        """Match ``app:<name>`` against application.name / binary, case-insensitive."""
        key = name.lower()
        for a in self.apps:
            if key in (a.app_name.lower(), a.binary.lower()):
                return a
        for a in self.apps:
            if key in a.app_name.lower() or key in a.binary.lower():
                return a
        return None

    def is_sink(self, name: str) -> bool:
        return any(d.name == name for d in self.sinks)


def _json_arrays(raw: str) -> list[dict[str, Any]]:
    """pw-dump may print several JSON arrays back to back when the graph changes mid-dump."""
    dec = json.JSONDecoder()
    objs: dict[Any, dict[str, Any]] = {}
    pos = 0
    raw = raw.strip()
    while pos < len(raw):
        try:
            chunk, end = dec.raw_decode(raw, pos)
        except json.JSONDecodeError:
            break
        for obj in chunk if isinstance(chunk, list) else []:
            if isinstance(obj, dict):
                if obj.get("info") is None and obj.get("id") in objs:
                    del objs[obj["id"]]  # removal notice
                else:
                    objs[obj.get("id")] = obj
        pos = end
        while pos < len(raw) and raw[pos].isspace():
            pos += 1
    return list(objs.values())


def parse_pw_dump(raw: str) -> tuple[list[Device], list[Device], list[App]]:
    sinks: list[Device] = []
    sources: list[Device] = []
    apps: list[App] = []
    for obj in _json_arrays(raw):
        if obj.get("type") != "PipeWire:Interface:Node":
            continue
        props: dict[str, Any] = (obj.get("info") or {}).get("props") or {}
        mc = str(props.get("media.class", ""))
        serial = str(props.get("object.serial", obj.get("id", "")))
        name = str(props.get("node.name", ""))
        desc = str(props.get("node.description") or props.get("node.nick") or name)
        if mc == "Audio/Sink":
            sinks.append(Device(name, desc, serial, "sink"))
        elif mc in ("Audio/Source", "Audio/Source/Virtual"):
            sources.append(Device(name, desc, serial, "source"))
        elif mc == "Stream/Output/Audio":
            apps.append(App(
                app_name=str(props.get("application.name") or props.get("node.name") or "?"),
                media_name=str(props.get("media.name") or ""),
                serial=serial,
                node_name=name,
                binary=str(props.get("application.process.binary") or ""),
            ))
    return sinks, sources, apps


async def _run(*cmd: str, limit_sec: float = 5.0) -> str:
    exe = shutil.which(cmd[0])
    if exe is None:
        return ""
    proc = await asyncio.create_subprocess_exec(exe, *cmd[1:], stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.DEVNULL)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), limit_sec)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return ""
    return out.decode(errors="replace")


def native() -> bool:
    """PipeWire on Linux; Windows and macOS go through ``audio/portio.py`` (DL-94)."""
    import sys

    return sys.platform.startswith("linux")


def port_devices() -> Devices:
    from callsubs.audio import portio

    try:
        d = portio.list_json()
    except Exception:  # no audio library / no device: an empty list, the panel says so
        return Devices()
    return Devices(d["default_sink"], d["default_source"],
                   [Device(n, n, n, "sink") for n in d["sinks"]], [Device(n, n, n, "source") for n in d["sources"]])


async def get_defaults() -> tuple[str, str]:
    if not native():
        d = await asyncio.get_running_loop().run_in_executor(None, port_devices)
        return d.default_sink, d.default_source
    sink, source = await asyncio.gather(_run("pactl", "get-default-sink"), _run("pactl", "get-default-source"))
    return sink.strip(), source.strip()


async def list_devices() -> Devices:
    if not native():
        return await asyncio.get_running_loop().run_in_executor(None, port_devices)
    raw, (sink, source) = await asyncio.gather(_run("pw-dump"), get_defaults())
    sinks, sources, apps = parse_pw_dump(raw)
    return Devices(sink, source, sinks, sources, apps)


def list_devices_sync() -> Devices:
    if not native():
        return port_devices()

    def run(*cmd: str) -> str:
        exe = shutil.which(cmd[0])
        if not exe:
            return ""
        try:
            return subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            return ""

    sinks, sources, apps = parse_pw_dump(run("pw-dump"))
    return Devices(run("pactl", "get-default-sink").strip(), run("pactl", "get-default-source").strip(),
                   sinks, sources, apps)
