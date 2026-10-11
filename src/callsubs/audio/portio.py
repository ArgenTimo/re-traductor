"""Sound on Windows and macOS (DL-94): devices, capture, playback and pass-through without PipeWire.

Libraries: PyAudioWPatch on Windows (PortAudio with WASAPI loopback: "what the speakers play" without any
driver), sounddevice on macOS (PortAudio over Core Audio). Every stream is opened in the device's own
rate and channel count; mixing down to mono and resampling are done here, so no device setting matters.

The audio runs in small worker processes started like ``parec`` / ``pacat`` on Linux, so the core's
supervision (restart with backoff, kill on exit) is the same everywhere:

    python -m callsubs.audio.portio capture --kind sink|source [--device NAME]  → s16le 16 kHz mono on stdout
    python -m callsubs.audio.portio play [--device NAME] --rate R               ← float32le mono on stdin
    python -m callsubs.audio.portio pass --src NAME --dst NAME --gain G         (stdin: "gain 0.3" lines)
    python -m callsubs.audio.portio list                                        → JSON of the devices

``capture`` keeps delivering frames (silence) while nothing plays: WASAPI loopback sends no data then,
and the voice detector needs time to pass to end a phrase.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import queue
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]
SR = 16000
FRAME_SAMPLES = 320  # 20 ms at 16 kHz, as the Linux capture

# virtual devices that carry sound between programs: (output name part, input name part)
VIRTUAL = (
    ("CABLE-A Input", "CABLE-A Output"), ("CABLE-B Input", "CABLE-B Output"),
    ("CABLE Input", "CABLE Output"),  # VB-Audio Virtual Cable (Windows)
    ("BlackHole 2ch", "BlackHole 2ch"), ("BlackHole 16ch", "BlackHole 16ch"),
    ("BlackHole 64ch", "BlackHole 64ch"),  # BlackHole (macOS): the same device both ways
)


@dataclass(frozen=True, slots=True)
class PortDevice:
    index: int
    name: str
    inputs: int
    outputs: int
    rate: int
    loopback: bool = False  # Windows: the "what it plays" twin of an output


# ---------------------------------------------------------------- resampling


def lowpass(taps: int, cutoff: float) -> F32:
    """Windowed-sinc low-pass; ``cutoff`` in cycles per sample (0 … 0.5)."""
    n = np.arange(taps) - (taps - 1) / 2
    h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)
    out: F32 = (h / h.sum()).astype(np.float32)
    return out


class Resampler:
    """Streaming resampler: blocks of any size in, the same signal at ``dst`` out, no clicks between blocks.
    Down-sampling first filters out what ``dst`` cannot carry (48 kHz → 16 kHz would alias otherwise)."""

    def __init__(self, src: int, dst: int, taps: int = 63) -> None:
        self.src, self.dst = src, dst
        self.step = src / dst
        self.h = lowpass(taps, 0.45 * dst / src) if dst < src else None
        self.tail = np.zeros((taps - 1) if self.h is not None else 0, dtype=np.float32)
        self.buf = np.zeros(0, dtype=np.float32)
        self.pos = 0.0

    def __call__(self, x: F32) -> F32:
        if self.src == self.dst:
            return x.astype(np.float32, copy=False)
        if self.h is not None:
            joined = np.concatenate([self.tail, x.astype(np.float32, copy=False)])
            self.tail = joined[len(joined) - len(self.tail):] if len(self.tail) else self.tail
            x = np.convolve(joined, self.h, mode="valid").astype(np.float32)
        self.buf = np.concatenate([self.buf, x])
        last = len(self.buf) - 1
        if last < 1 or self.pos >= last:
            return np.zeros(0, dtype=np.float32)
        count = int(np.floor((last - self.pos) / self.step)) + 1
        t = self.pos + np.arange(count) * self.step
        t = t[t < last]
        i = t.astype(np.int64)
        f = (t - i).astype(np.float32)
        out = self.buf[i] * (1 - f) + self.buf[i + 1] * f
        nxt = self.pos + len(t) * self.step
        drop = int(np.floor(nxt))
        self.buf = self.buf[drop:]
        self.pos = nxt - drop
        return out.astype(np.float32)


def to_mono(block: F32, channels: int) -> F32:
    if channels <= 1:
        return block.reshape(-1).astype(np.float32, copy=False)
    return block.reshape(-1, channels).mean(axis=1).astype(np.float32)


# ---------------------------------------------------------------- the two libraries


class Backend:
    """What capture / play / pass need from the system's audio library."""

    def devices(self) -> list[PortDevice]:
        raise NotImplementedError

    def default_output(self) -> PortDevice | None:
        raise NotImplementedError

    def default_input(self) -> PortDevice | None:
        raise NotImplementedError

    def loopback_of(self, output: PortDevice) -> PortDevice | None:
        return None

    def open_input(self, dev: PortDevice, block: int) -> Iterator[F32 | None]:
        """Mono blocks at ``dev.rate``; None when no data came for a while (WASAPI loopback in silence)."""
        raise NotImplementedError

    def open_output(self, dev: PortDevice) -> Any:
        """An object with ``write(mono float32 at dev.rate)`` and ``close()``."""
        raise NotImplementedError

    def close(self) -> None:
        """Let PortAudio go: it lists the devices only when it starts, so a long-lived process that keeps
        it would never see headphones plugged in or a cable installed later."""
        return None


class _QueueInput:
    def __init__(self) -> None:
        self.q: queue.Queue[F32] = queue.Queue(maxsize=200)

    def push(self, block: F32) -> None:
        with contextlib.suppress(queue.Full):
            self.q.put_nowait(block)

    def blocks(self, idle: float) -> Iterator[F32 | None]:
        while True:
            try:
                yield self.q.get(timeout=idle)
            except queue.Empty:
                yield None


class WasapiBackend(Backend):
    """Windows: PyAudioWPatch, the WASAPI host API only (MME/DirectSound list every device again)."""

    def __init__(self) -> None:
        import pyaudiowpatch as pa  # type: ignore[import-not-found,unused-ignore]

        self.pa = pa
        self.p = pa.PyAudio()  # a fresh device list each time (see Backend.close)
        self.api = self.p.get_host_api_info_by_type(pa.paWASAPI)

    def _dev(self, info: dict[str, Any]) -> PortDevice:
        return PortDevice(int(info["index"]), str(info["name"]), int(info["maxInputChannels"]),
                          int(info["maxOutputChannels"]), int(info["defaultSampleRate"]),
                          bool(info.get("isLoopbackDevice", False)))

    def devices(self) -> list[PortDevice]:
        out = []
        for i in range(self.p.get_device_count()):
            info = self.p.get_device_info_by_index(i)
            if int(info["hostApi"]) == int(self.api["index"]):
                out.append(self._dev(info))
        return out

    def default_output(self) -> PortDevice | None:
        i = int(self.api.get("defaultOutputDevice", -1))
        return self._dev(self.p.get_device_info_by_index(i)) if i >= 0 else None

    def default_input(self) -> PortDevice | None:
        i = int(self.api.get("defaultInputDevice", -1))
        return self._dev(self.p.get_device_info_by_index(i)) if i >= 0 else None

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.p.terminate()

    def loopback_of(self, output: PortDevice) -> PortDevice | None:
        if output.loopback:
            return output
        for info in self.p.get_loopback_device_info_generator():
            if output.name in str(info["name"]):
                return self._dev(info)
        return None

    def open_input(self, dev: PortDevice, block: int) -> Iterator[F32 | None]:
        ch = max(1, dev.inputs)
        qi = _QueueInput()

        def cb(data: bytes, frames: int, _t: Any, _s: int) -> tuple[None, int]:
            qi.push(to_mono(np.frombuffer(data, dtype=np.float32), ch))
            return None, self.pa.paContinue

        stream = self.p.open(format=self.pa.paFloat32, channels=ch, rate=dev.rate, input=True,
                             input_device_index=dev.index, frames_per_buffer=block, stream_callback=cb)
        stream.start_stream()
        try:
            yield from qi.blocks(0.06)
        finally:
            with contextlib.suppress(Exception):
                stream.stop_stream()
                stream.close()

    def open_output(self, dev: PortDevice) -> Any:
        ch = max(1, dev.outputs)
        stream = self.p.open(format=self.pa.paFloat32, channels=ch, rate=dev.rate, output=True,
                             output_device_index=dev.index, frames_per_buffer=max(256, dev.rate // 50))

        class Out:
            def write(self, mono: F32) -> None:
                stream.write(np.repeat(mono.astype(np.float32), ch).tobytes())

            def close(self) -> None:
                with contextlib.suppress(Exception):
                    stream.stop_stream()
                    stream.close()

        return Out()


class SoundDeviceBackend(Backend):
    """macOS (and anywhere else PortAudio works): sounddevice."""

    def __init__(self) -> None:
        import sounddevice as sd  # type: ignore[import-untyped,import-not-found,unused-ignore]

        self.sd = sd
        if not getattr(sd, "_callsubs_streams", False):  # nothing open here: re-read the device list
            sd._terminate()
            sd._initialize()

    def _dev(self, i: int) -> PortDevice:
        info = self.sd.query_devices(i)
        return PortDevice(i, str(info["name"]), int(info["max_input_channels"]),
                          int(info["max_output_channels"]), int(info["default_samplerate"]))

    def devices(self) -> list[PortDevice]:
        return [self._dev(i) for i in range(len(self.sd.query_devices()))]

    def default_output(self) -> PortDevice | None:
        i = self.sd.default.device[1]
        return self._dev(int(i)) if i is not None and int(i) >= 0 else None

    def default_input(self) -> PortDevice | None:
        i = self.sd.default.device[0]
        return self._dev(int(i)) if i is not None and int(i) >= 0 else None

    def open_input(self, dev: PortDevice, block: int) -> Iterator[F32 | None]:
        ch = max(1, min(2, dev.inputs))
        self.sd._callsubs_streams = True
        qi = _QueueInput()

        def cb(data: Any, _frames: int, _t: Any, _status: Any) -> None:
            qi.push(to_mono(np.asarray(data, dtype=np.float32), ch))

        with self.sd.InputStream(device=dev.index, channels=ch, samplerate=dev.rate, dtype="float32",
                                 blocksize=block, latency="low", callback=cb):
            yield from qi.blocks(0.06)

    def open_output(self, dev: PortDevice) -> Any:
        ch = max(1, min(2, dev.outputs))
        self.sd._callsubs_streams = True
        stream = self.sd.OutputStream(device=dev.index, channels=ch, samplerate=dev.rate, dtype="float32",
                                      latency="low")
        stream.start()

        class Out:
            def write(self, mono: F32) -> None:
                stream.write(np.repeat(mono.astype(np.float32).reshape(-1, 1), ch, axis=1))

            def close(self) -> None:
                with contextlib.suppress(Exception):
                    stream.stop()
                    stream.close()

        return Out()


def backend() -> Backend:
    return WasapiBackend() if sys.platform == "win32" else SoundDeviceBackend()


# ---------------------------------------------------------------- device choice


def find(devs: list[PortDevice], name: str, want: str) -> PortDevice | None:
    """A device by exact name, then by a part of it; ``want``: "input" or "output"."""
    ok = [d for d in devs if (d.inputs if want == "input" else d.outputs) > 0 and not d.loopback]
    key = name.lower()
    for d in ok:
        if d.name.lower() == key:
            return d
    for d in ok:
        if key in d.name.lower():
            return d
    return None


def virtual_pair(devs: list[PortDevice], skip: tuple[str, ...] = ()) -> tuple[PortDevice, PortDevice] | None:
    """An installed virtual cable: (its output — where programs play, its input — where we record)."""
    for out_part, in_part in VIRTUAL:
        o, i = find(devs, out_part, "output"), find(devs, in_part, "input")
        if o is not None and i is not None and o.name not in skip:  # ``skip``: cables already in use
            return o, i
    return None


def is_virtual(name: str) -> bool:
    return any(p.lower() in name.lower() for pair in VIRTUAL for p in pair)


def real_output(b: Backend, configured: str = "") -> PortDevice | None:
    """Where I really hear: the configured one, else the default unless it is a virtual cable, else the first
    real output."""
    devs = b.devices()
    if configured:
        d = find(devs, configured, "output")
        if d is not None:
            return d
    default = b.default_output()
    if default is not None and not is_virtual(default.name):
        return default
    return next((d for d in devs if d.outputs > 0 and not d.loopback and not is_virtual(d.name)), None)


# ---------------------------------------------------------------- workers


def capture(kind: str, device: str, out: Any = None) -> int:
    """``kind`` sink: what an output plays (Windows: loopback; macOS: the virtual cable's input, which
    receives what is played into it); source: a microphone."""
    out = out or sys.stdout.buffer
    b = backend()
    devs = b.devices()
    dev: PortDevice | None
    if kind == "source":
        dev = find(devs, device, "input") if device not in ("", "default") else b.default_input()
    elif sys.platform == "win32":
        o = find(devs, device, "output") if device not in ("", "default") else b.default_output()
        dev = b.loopback_of(o) if o is not None else None
    else:
        pair = virtual_pair(devs)
        dev = find(devs, device, "input") if device not in ("", "default") else (pair[1] if pair else None)
    if dev is None:
        print(f"no device to record ({kind}, {device or 'default'})", file=sys.stderr, flush=True)
        return 2
    rs = Resampler(dev.rate, SR)
    pending = np.zeros(0, dtype=np.float32)
    last = time.monotonic()
    for block in b.open_input(dev, max(256, dev.rate // 50)):
        now = time.monotonic()
        # nothing played: silence for the time that passed
        pcm = np.zeros(int((now - last) * SR), dtype=np.float32) if block is None else rs(block)
        last = now
        pending = np.concatenate([pending, pcm])
        whole = len(pending) // FRAME_SAMPLES * FRAME_SAMPLES
        if whole:
            chunk, pending = pending[:whole], pending[whole:]
            try:
                out.write((np.clip(chunk, -1, 1) * 32767).astype("<i2").tobytes())
                out.flush()
            except (BrokenPipeError, OSError):
                return 0
    return 0


def play(device: str, rate: int, src: Any = None) -> int:
    src = src or sys.stdin.buffer
    b = backend()
    dev = real_output(b, "") if device in ("", "default") else find(b.devices(), device, "output")
    if dev is None:
        print(f"no output device {device!r}", file=sys.stderr, flush=True)
        return 2
    rs = Resampler(rate, dev.rate)
    o = b.open_output(dev)
    try:
        while data := src.read(4 * max(1, rate // 50)):
            data = data[: len(data) // 4 * 4]
            o.write(rs(np.frombuffer(data, dtype="<f4")))
    finally:
        o.close()
    return 0


def passthrough(src_name: str, dst_name: str, gain: float, ctl: Any = None) -> int:
    """The intercepted original into my real output, at ``gain`` (changed by "gain X" lines on stdin)."""
    ctl = ctl or sys.stdin
    b = backend()
    devs = b.devices()
    src = find(devs, src_name, "input")
    dst = find(devs, dst_name, "output") if dst_name else real_output(b)
    if src is None or dst is None:
        print(f"pass-through devices not found ({src_name} → {dst_name})", file=sys.stderr, flush=True)
        return 2
    level = [max(0.0, min(2.0, gain))]

    def read_ctl() -> None:
        for line in ctl:
            parts = line.split()
            if len(parts) == 2 and parts[0] == "gain":
                with contextlib.suppress(ValueError):
                    level[0] = max(0.0, min(2.0, float(parts[1])))

    threading.Thread(target=read_ctl, name="pass-ctl", daemon=True).start()
    rs = Resampler(src.rate, dst.rate)
    o = b.open_output(dst)
    try:
        for block in b.open_input(src, max(128, src.rate // 100)):
            if block is not None:
                o.write(rs(block) * level[0])
    finally:
        o.close()
    return 0


def list_json() -> dict[str, Any]:
    b = backend()
    try:
        devs = b.devices()
        do, di = b.default_output(), b.default_input()
    finally:
        b.close()
    return {"default_sink": do.name if do else "", "default_source": di.name if di else "",
            "sinks": [d.name for d in devs if d.outputs > 0 and not d.loopback],
            "sources": [d.name for d in devs if d.inputs > 0 and not d.loopback]}


def main(argv: list[str] | None = None) -> int:
    from callsubs.proc import exit_with_parent

    ap = argparse.ArgumentParser(prog="callsubs-portio")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--kind", choices=["sink", "source"], required=True)
    c.add_argument("--device", default="default")
    p = sub.add_parser("play")
    p.add_argument("--device", default="default")
    p.add_argument("--rate", type=int, required=True)
    t = sub.add_parser("pass")
    t.add_argument("--src", required=True)
    t.add_argument("--dst", default="")
    t.add_argument("--gain", type=float, default=1.0)
    sub.add_parser("list")
    a = ap.parse_args(argv)
    if a.cmd != "list":
        exit_with_parent()
    if a.cmd == "capture":
        return capture(a.kind, a.device)
    if a.cmd == "play":
        return play(a.device, a.rate)
    if a.cmd == "pass":
        return passthrough(a.src, a.dst, a.gain)
    print(json.dumps(list_json(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
