"""Audio interception for dubbing (DL-55): temporary PipeWire devices, never config files.

incoming — what I hear:
  a null sink ``callsubs_in`` ("CallSubs — speaker") becomes the default output and the apps'
  streams are moved into it, so the original sound no longer reaches my speakers directly; the
  incoming lane records ``callsubs_in.monitor``; a loopback plays the original into my real output
  at ``original_volume`` %; the synthesised translation is played into the real output.
outgoing — what the other side hears:
  a null sink ``callsubs_out`` + a virtual source ``callsubs_mic`` ("CallSubs Microphone") on its
  monitor; the synthesised speech (and, at ``original_volume`` %, my real microphone) go into it.
  The call app has to use "CallSubs Microphone"; my real microphone stays the default source, so
  the outgoing lane still records my voice.

Everything is runtime state of pipewire-pulse (``pactl load-module`` …), gone after unloading or
a PipeWire restart. What was changed is written to a state file before it is changed; ``restore()``
undoes it on exit, and the guard process (``audio/guard.py``) does it if the core dies.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from callsubs import logs, paths

log = logs.get("routing")

IN_SINK = "callsubs_in"
OUT_SINK = "callsubs_out"
MIC = "callsubs_mic"
OWN_CLIENTS = re.compile(r"^callsubs")

Runner = Callable[..., Awaitable[str]]


async def pactl(*args: str) -> str:
    exe = shutil.which("pactl")
    if exe is None:
        raise RuntimeError("pactl not found (install pulseaudio-utils / pipewire-pulse)")
    p = await asyncio.create_subprocess_exec(exe, *args, stdout=asyncio.subprocess.PIPE,
                                             stderr=asyncio.subprocess.PIPE)
    out, err = await asyncio.wait_for(p.communicate(), 10)
    if p.returncode != 0:
        raise RuntimeError(f"pactl {' '.join(args)}: {err.decode(errors='replace').strip()[:200]}")
    return out.decode(errors="replace")


def state_file() -> Path:
    return paths.runtime_dir() / "routing.json"


@dataclass
class RoutingState:
    real_sink: str = ""  # my real output (headphones/speakers) before interception
    real_source: str = ""  # my real microphone
    modules: list[int] = field(default_factory=list)  # loaded by us, in load order
    moved: dict[str, str] = field(default_factory=dict)  # sink-input id → sink it came from
    default_sink_changed: bool = False
    prev_default_sink: str = ""  # the default output before (may be another app's virtual sink): put back


@dataclass(frozen=True, slots=True)
class SinkInput:
    id: int
    sink: str  # sink name (resolved)
    app: str
    owner_module: int | None


def parse_sink_inputs(text: str, sink_names: dict[str, str]) -> list[SinkInput]:
    """``pactl list sink-inputs`` (plain text: robust with non-ASCII names, unlike its JSON)."""
    out: list[SinkInput] = []
    for block in re.split(r"\n(?=Sink Input #)", text.strip()):
        m = re.match(r"Sink Input #(\d+)", block)
        if not m:
            continue
        sink = re.search(r"^\s*Sink:\s*(\S+)", block, re.M)
        owner = re.search(r"^\s*Owner Module:\s*(\d+)", block, re.M)
        app = re.search(r'application\.name = "([^"]*)"', block) or re.search(r'node\.name = "([^"]*)"', block)
        sid = sink.group(1) if sink else ""
        out.append(SinkInput(int(m.group(1)), sink_names.get(sid, sid), app.group(1) if app else "",
                             int(owner.group(1)) if owner else None))
    return out


def parse_short_sinks(text: str) -> dict[str, str]:
    """``pactl list short sinks`` → {index: name}."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            out[parts[0]] = parts[1]
    return out


@dataclass(frozen=True, slots=True)
class Device:
    name: str
    state: str
    api: str  # "alsa", "bluez5" … — empty for virtual devices (null sinks of CallSubs or other apps)


def parse_sinks(text: str) -> list[Device]:
    """``pactl list sinks``: name, state and device.api of each output."""
    out: list[Device] = []
    for block in re.split(r"\n(?=Sink #)", text.strip()):
        name = re.search(r"^\s*Name:\s*(\S+)", block, re.M)
        if not name:
            continue
        state = re.search(r"^\s*State:\s*(\S+)", block, re.M)
        api = re.search(r'device\.api = "([^"]*)"', block)
        out.append(Device(name.group(1), state.group(1) if state else "", api.group(1) if api else ""))
    return out


def pick_real_sink(default: str, sinks: list[Device], configured: str = "") -> str:
    """My headphones / speakers. The default output, unless it is a virtual sink (ours or another app's,
    e.g. left behind by a voice app that was closed): then a hardware output — one that is playing,
    Bluetooth before built-in, as listed."""
    names = {d.name for d in sinks}
    if configured and configured in names:
        return configured
    by_name = {d.name: d for d in sinks}
    d = by_name.get(default)
    if d is not None and d.api and not OWN_CLIENTS.match(d.name):
        return default
    hw = [d for d in sinks if d.api and not OWN_CLIENTS.match(d.name)]
    if not hw:
        return "" if OWN_CLIENTS.match(default) else default
    hw.sort(key=lambda d: (d.state != "RUNNING", d.api != "bluez5"))
    return hw[0].name


def volume_arg(percent: int) -> str:
    """Loudness as an amplitude share: pactl's "%" is a cubic scale (15 % ≈ −49 dB, nearly silent);
    15 % of the amplitude is −16.5 dB — the original clearly audible under the dubbed voice."""
    import math

    p = max(0, min(100, percent))
    return "0%" if p == 0 else f"{20 * math.log10(p / 100):.1f}dB"


class AudioRouter:
    def __init__(self, run: Runner = pactl, state_path: Path | None = None) -> None:
        self.run = run
        self.path = state_path or state_file()
        self.state = RoutingState()
        self.loopback: dict[str, int] = {}  # direction → module id of the original-sound loopback
        self.filters: dict[str, Any] = {}  # lane → VoiceFilter (DL-75)
        self.separator: Any = None  # SeparatorProcess (DL-76)
        self._sep_model: str | None = None
        self._sep_outputs: list[tuple[str, float, float, Any]] = []  # (sink, voice gain, bg gain, fallback)
        self._sep_fallbacks: list[Any] = []

    # ---------------------------------------------------------------- state file

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | paths.SAFE_OPEN, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(asdict(self.state), f)
        tmp.replace(self.path)

    @staticmethod
    def load_state(path: Path) -> RoutingState | None:
        try:
            data = json.loads(path.read_text())
            return RoutingState(**data)
        except (OSError, ValueError, TypeError):
            return None

    async def _load(self, *args: str) -> int:
        out = await self.run("load-module", *args)
        mid = int(out.strip().split()[0])
        self.state.modules.append(mid)
        self._save()
        return mid

    async def _sinks(self) -> dict[str, str]:
        return parse_short_sinks(await self.run("list", "short", "sinks"))

    async def sink_inputs(self) -> list[SinkInput]:
        return parse_sink_inputs(await self.run("list", "sink-inputs"), await self._sinks())

    # ---------------------------------------------------------------- set-up

    async def real_output(self, configured: str = "") -> str:
        default = (await self.run("get-default-sink")).strip()
        try:
            sinks = parse_sinks(await self.run("list", "sinks"))
        except RuntimeError:
            sinks = []
        real = pick_real_sink(default, sinks, configured) if sinks else default
        if real and real != default:
            log.warning("the default output is not a real device: dubbing plays into another one",
                        default=default, real=real)
        self.state.prev_default_sink = self.state.prev_default_sink or default
        return real

    async def intercept_incoming(self, original_volume: int, voice_cut_db: float = 0.0,
                                 separate: tuple[str, int] | None = None, real_sink: str = "") -> str:
        """Returns the real output, where the dubbed speech must be played. ``separate``: (model path,
        background volume %) — the original's voice and background are separated (DL-76) instead of the
        plain loopback; falls back to it if the separation cannot start."""
        s = self.state
        s.real_sink = s.real_sink or await self.real_output(real_sink)
        if not s.real_sink or s.real_sink == IN_SINK:
            raise RuntimeError("cannot find my real audio output (default sink)")
        self._save()
        await self._load("module-null-sink", f"sink_name={IN_SINK}",
                         "sink_properties=device.description='CallSubs-intercepted-sound'")
        await self.run("set-default-sink", IN_SINK)
        s.default_sink_changed = True
        self._save()
        for si in await self.sink_inputs():
            if OWN_CLIENTS.match(si.app) or si.sink in (IN_SINK, OUT_SINK) or si.owner_module in s.modules:
                continue
            with contextlib.suppress(RuntimeError):  # the stream may have just ended
                await self.run("move-sink-input", str(si.id), IN_SINK)
                s.moved[str(si.id)] = si.sink
                self._save()
        if separate is None:
            await self.original_loopback(original_volume, voice_cut_db)
        else:  # started by start_separation(), once lane 2 has added its output too
            self._sep_model = separate[0]
            self._sep_outputs.append((s.real_sink, original_volume / 100, separate[1] / 100,
                                      lambda: self.original_loopback(original_volume, voice_cut_db)))
        log.info("incoming sound intercepted", real_sink=s.real_sink, moved=len(s.moved))
        return s.real_sink

    async def original_loopback(self, original_volume: int, voice_cut_db: float = 0.0) -> None:
        """The original into my real output, quieter (and through the voice filter if asked)."""
        s = self.state
        into = await self._voice_filter("incoming", s.real_sink, voice_cut_db)
        self.loopback["incoming"] = await self._load(
            "module-loopback", f"source={IN_SINK}.monitor", f"sink={into}", "latency_msec=60",
            "source_dont_move=true", "sink_dont_move=true")
        await self.set_original_volume("incoming", original_volume)

    async def start_separation(self) -> bool:
        """One worker for every output asking for the separated sound (DL-76); on failure each output
        gets its plain loopback."""
        from callsubs.audio.separate import SeparatorProcess

        outputs, self._sep_outputs = self._sep_outputs, []
        if not outputs or self._sep_model is None:
            return False
        sp = SeparatorProcess()
        try:
            await sp.start(sp.argv(f"{IN_SINK}.monitor", [(o, vg, bg) for o, vg, bg, _ in outputs],
                                   self._sep_model, "cuda"))
        except (RuntimeError, OSError) as e:
            log.warning("voice separation failed: the original plays as it is", error=str(e))
            for *_, fallback in outputs:
                await fallback()
            return False
        self.separator = sp
        self._sep_fallbacks = [f for *_, f in outputs]
        return True

    async def separation_failed(self) -> None:
        """The worker died: the plain original on every output it fed."""
        self.separator = None
        fallbacks, self._sep_fallbacks = self._sep_fallbacks, []
        for f in fallbacks:
            with contextlib.suppress(RuntimeError):
                await f()

    async def _voice_filter(self, lane: str, target: str, cut_db: float) -> str:
        """The original goes through the voice filter (DL-75) when asked; straight to ``target`` otherwise
        or if the filter cannot start."""
        if cut_db <= 0:
            return target
        from callsubs.audio.voicefilter import VoiceFilter

        if not VoiceFilter.available():
            log.warning("voice filter needs the pipewire binary: the original stays as it is")
            return target
        vf = VoiceFilter(f"callsubs_vf_{lane}", self.run)
        try:
            sink = await vf.start(target, cut_db)
        except (RuntimeError, OSError) as e:
            log.warning("voice filter failed: the original stays as it is", error=str(e))
            return target
        self.filters[lane] = vf
        return sink

    async def virtual_mic(self, original_volume: int, original_source: str | None = None,
                          voice_cut_db: float = 0.0, background_volume: int | None = None) -> str:
        """Returns the sink the dubbed speech must be played into (it feeds "CallSubs Microphone").
        ``original_source``: what is mixed in quieter — my real microphone by default, or the
        computer's sound when lane 2 dubs the same sound in a second language."""
        s = self.state
        s.real_source = s.real_source or (await self.run("get-default-source")).strip()
        self._save()
        await self._load("module-null-sink", f"sink_name={OUT_SINK}",
                         "sink_properties=device.description='CallSubs-microphone-feed'")
        await self._load("module-remap-source", f"master={OUT_SINK}.monitor", f"source_name={MIC}",
                         "source_properties=device.description='CallSubs-Microphone'")
        source = original_source or s.real_source
        if background_volume is not None and self._sep_model is not None and original_source == f"{IN_SINK}.monitor":
            # the film's sound for the other side, separated too: its background, its voice quieter (DL-76)
            self._sep_outputs.append((OUT_SINK, original_volume / 100, background_volume / 100,
                                      lambda: self._mic_loopback(source, original_volume, voice_cut_db, True)))
        elif original_volume > 0 and source:
            await self._mic_loopback(source, original_volume, voice_cut_db, original_source is not None)
        log.info("virtual microphone ready", name="CallSubs Microphone", real_source=s.real_source)
        return OUT_SINK

    async def _mic_loopback(self, source: str, original_volume: int, voice_cut_db: float, computer: bool) -> None:
        if original_volume > 0:
            # the voice filter only for the computer's sound (lane 2), never for my own microphone
            into = await self._voice_filter("outgoing", OUT_SINK, voice_cut_db) if computer else OUT_SINK
            self.loopback["outgoing"] = await self._load(
                "module-loopback", f"source={source}", f"sink={into}", "latency_msec=40",
                "source_dont_move=true", "sink_dont_move=true")
            await self.set_original_volume("outgoing", original_volume)

    async def set_original_volume(self, direction: str, percent: int) -> None:
        mid = self.loopback.get(direction)
        if mid is None:
            return
        for si in await self.sink_inputs():
            if si.owner_module == mid:
                await self.run("set-sink-input-volume", str(si.id), volume_arg(percent))

    async def follow_new_streams(self) -> int:
        """Streams that started on my real output after the interception (some apps pin their device)."""
        s = self.state
        if not s.default_sink_changed:
            return 0
        n = 0
        for si in await self.sink_inputs():
            if si.sink == s.real_sink and not OWN_CLIENTS.match(si.app) and si.owner_module not in s.modules:
                with contextlib.suppress(RuntimeError):
                    await self.run("move-sink-input", str(si.id), IN_SINK)
                    s.moved[str(si.id)] = si.sink
                    n += 1
        if n:
            self._save()
        return n

    async def stolen(self) -> list[tuple[str, str]]:
        """CallSubs' own streams (the dub, the separated original) that someone else moved to another output
        (e.g. a voice app that intercepts all sound, DL-85): [(stream, where it is now)]."""
        s = self.state
        if not s.real_sink:
            return []
        ours = {s.real_sink, IN_SINK, OUT_SINK, *(f"callsubs_vf_{x}" for x in ("incoming", "outgoing"))}
        out = []
        for si in await self.sink_inputs():
            if OWN_CLIENTS.match(si.app) and si.owner_module not in s.modules and si.sink and si.sink not in ours:
                out.append((si.app, si.sink))
        return out

    # ---------------------------------------------------------------- undo

    async def restore(self) -> None:
        sep, self.separator = self.separator, None  # first: a stop on purpose is not a crash to recover from
        if sep is not None:
            await sep.stop()
        await restore_state(self.state, self.run)
        for vf in self.filters.values():
            await vf.stop()
        self.filters.clear()
        self.state = RoutingState()
        self.loopback.clear()
        with contextlib.suppress(OSError):
            self.path.unlink()


async def restore_state(s: RoutingState, run: Runner = pactl) -> None:
    """Undo an interception (also from a stale state file of a crashed session)."""
    if s.default_sink_changed:
        for back in dict.fromkeys(x for x in (s.prev_default_sink, s.real_sink) if x):  # gone → my real output
            try:
                await run("set-default-sink", back)
                break
            except RuntimeError:
                continue
    if s.real_sink:
        with contextlib.suppress(RuntimeError):
            names = parse_short_sinks(await run("list", "short", "sinks"))
            for si in parse_sink_inputs(await run("list", "sink-inputs"), names):
                if si.sink in (IN_SINK, OUT_SINK) and si.owner_module not in s.modules:
                    with contextlib.suppress(RuntimeError):
                        await run("move-sink-input", str(si.id), s.moved.get(str(si.id), s.real_sink))
    for mid in reversed(s.modules):
        with contextlib.suppress(RuntimeError):
            await run("unload-module", str(mid))
    if s.modules or s.default_sink_changed:
        log.info("audio routing restored", real_sink=s.real_sink, modules=len(s.modules))


async def restore_stale(path: Path | None = None, run: Runner = pactl) -> bool:
    """At start: a previous session died without restoring (the guard missed it, e.g. a power loss
    while PipeWire kept running) → restore now."""
    p = path or state_file()
    st = AudioRouter.load_state(p)
    if st is None:
        return False
    await restore_state(st, run)
    with contextlib.suppress(OSError):
        p.unlink()
    return True
