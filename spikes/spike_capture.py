"""Spike 1: PipeWire capture via parec / pw-record at 16 kHz mono s16le.

1. Passive: read 2 s from @DEFAULT_MONITOR@ and @DEFAULT_SOURCE@ and print dBFS
   (does not touch the user's devices).
2. Active (isolated): load a temporary null sink, play a test WAV into it with
   pw-play --target, capture its monitor with parec and pw-record, compare levels.
   The null sink is unloaded at the end; the default sink is never changed.

Usage: uv run python spikes/spike_capture.py [test.wav]
"""

from __future__ import annotations

import asyncio
import math
import sys
import time
from pathlib import Path

import numpy as np

SINK = "callsubs_spike"


def dbfs(pcm: bytes) -> float:
    a = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if a.size == 0:
        return -math.inf
    rms = float(np.sqrt(np.mean(a**2)))
    return 20 * math.log10(rms) if rms > 0 else -math.inf


async def run(cmd: list[str], seconds: float) -> tuple[bytes, float]:
    t0 = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    assert proc.stdout
    buf = bytearray()
    first: float | None = None
    try:
        async with asyncio.timeout(seconds):
            while True:
                chunk = await proc.stdout.read(640)
                if not chunk:
                    break
                if first is None:
                    first = time.monotonic() - t0
                buf += chunk
    except TimeoutError:
        pass
    proc.terminate()
    _, err = await proc.communicate()
    if err.strip():
        print("   stderr:", err.decode(errors="replace").strip()[:200])
    return bytes(buf), first if first is not None else -1.0


def parec(dev: str) -> list[str]:
    return ["parec", f"--device={dev}", "--format=s16le", "--rate=16000", "--channels=1",
            "--raw", "--latency-msec=20"]


def pwrec(target: str | None, sink: bool) -> list[str]:
    cmd = ["pw-record"]
    if sink:
        cmd += ["-P", "{ stream.capture.sink=true }"]
    if target:
        cmd += ["--target", target]
    return cmd + ["--rate", "16000", "--channels", "1", "--format", "s16", "--latency", "20ms", "-"]


async def sh(*cmd: str) -> str:
    p = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE)
    out, _ = await p.communicate()
    return out.decode().strip()


def report(name: str, data: bytes, first: float, secs: float) -> None:
    n = len(data) // 2
    print(f"  {name:<44} {n / 16000:5.2f}s of {secs:.1f}s  first_byte={first * 1000:6.1f} ms  "
          f"level={dbfs(data):6.1f} dBFS")


async def main() -> None:
    wav = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    print("== passive (user devices, nothing played) ==")
    for dev in ("@DEFAULT_MONITOR@", "@DEFAULT_SOURCE@"):
        d, f = await run(parec(dev), 2.0)
        report(f"parec {dev}", d, f, 2.0)
    d, f = await run(pwrec(None, True), 2.0)
    report("pw-record stream.capture.sink=true", d, f, 2.0)

    if wav is None:
        return
    print("== isolated null sink + pw-play ==")
    mod = await sh("pactl", "load-module", "module-null-sink", f"sink_name={SINK}",
                   "sink_properties=device.description=CallSubsSpike")
    try:
        await asyncio.sleep(0.5)
        for name, cmd in (("parec <null>.monitor", parec(f"{SINK}.monitor")),
                          ("pw-record --target <null> capture.sink", pwrec(SINK, True))):
            cap = asyncio.create_task(run(cmd, 4.0))
            await asyncio.sleep(0.3)
            play = await asyncio.create_subprocess_exec("pw-play", "--target", SINK, str(wav))
            d, f = await cap
            await play.wait()
            report(name, d, f, 4.0)
    finally:
        await sh("pactl", "unload-module", mod)
        print("  null sink unloaded")


if __name__ == "__main__":
    asyncio.run(main())
