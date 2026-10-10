"""The original's voice quieter, its background as it is (DL-75) — a step towards separating the voice
from music and noise (ROADMAP). Speech lives mostly in 300–3400 Hz; three wide peaking filters cut that
band by ``cut_db`` while bass (music, effects) and highs (cymbals, air) pass unchanged.

It is a PipeWire ``filter-chain`` in its own ``pipewire -c <temp conf>`` process — a virtual sink that
filters and plays into ``target``. Nothing is written to PipeWire's configs; the process gets PDEATHSIG,
so the sink disappears with the core even after ``kill -9`` (and the loopback into it with it).
Measured with noise (PipeWire 1.0.5): −15 dB at 300–2500 Hz, −10 dB at 2500–4000, −4 dB at 150–300,
outside it 0 to −2 dB.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shutil
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path

from callsubs import logs, proc

log = logs.get("routing")

BANDS = ((400.0, 1.2), (1000.0, 1.2), (2500.0, 1.2))  # centre Hz, Q


def filter_conf(name: str, target: str, cut_db: float, description: str) -> str:
    def esc(s: str) -> str:  # names come from pactl; keep only what a node name / description needs
        return re.sub(r"[^\w.:()\- ]", "", s)

    nodes = "\n".join(
        f'          {{ type = builtin name = p{i} label = bq_peaking '
        f'control = {{ "Freq" = {f} "Q" = {q} "Gain" = {-abs(cut_db):.1f} }} }}'
        for i, (f, q) in enumerate(BANDS))
    links = " ".join(f'{{ output = "p{i}:Out" input = "p{i + 1}:In" }}' for i in range(len(BANDS) - 1))
    return f'''context.properties = {{ log.level = 0 }}
context.spa-libs = {{ audio.convert.* = audioconvert/libspa-audioconvert support.* = support/libspa-support }}
context.modules = [
  {{ name = libpipewire-module-rt flags = [ ifexists nofail ] }}
  {{ name = libpipewire-module-protocol-native }}
  {{ name = libpipewire-module-client-node }}
  {{ name = libpipewire-module-adapter }}
  {{ name = libpipewire-module-filter-chain
    args = {{
      node.description = "{esc(description)}"
      media.name = "{esc(description)}"
      filter.graph = {{
        nodes = [
{nodes}
        ]
        links = [ {links} ]
      }}
      audio.channels = 2
      audio.position = [ FL FR ]
      capture.props = {{ node.name = "{esc(name)}" media.class = Audio/Sink }}
      playback.props = {{ node.name = "{esc(name)}.out" node.passive = true target.object = "{esc(target)}"
                         stream.dont-reconnect = true }}
    }}
  }}
]
'''


Runner = Callable[..., Awaitable[str]]


class VoiceFilter:
    def __init__(self, name: str, run: Runner) -> None:
        self.name = name
        self.run = run
        self._proc: asyncio.subprocess.Process | None = None
        self._conf: Path | None = None

    @staticmethod
    def available() -> bool:
        return shutil.which("pipewire") is not None

    async def start(self, target: str, cut_db: float, timeout: float = 4.0) -> str:
        """The sink to play the original into; raises RuntimeError if it does not appear."""
        fd, path = tempfile.mkstemp(prefix=f"{self.name}-", suffix=".conf",
                                    dir=os.environ.get("XDG_RUNTIME_DIR") or None)
        with os.fdopen(fd, "w") as f:
            f.write(filter_conf(self.name, target, cut_db, f"CallSubs-voice-quieter ({self.name})"))
        self._conf = Path(path)
        self._proc = await proc.spawn(["pipewire", "-c", path], stdin=asyncio.subprocess.DEVNULL,
                                      stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        while loop.time() < end:
            if self._proc.returncode is not None:
                break
            with contextlib.suppress(RuntimeError):
                if any(line.split("\t")[1:2] == [self.name]
                       for line in (await self.run("list", "short", "sinks")).splitlines()):
                    log.info("voice filter on", sink=self.name, target=target, cut_db=cut_db)
                    self._drop_conf()  # read already: nothing is left behind even after kill -9
                    return self.name
            await asyncio.sleep(0.1)
        await self.stop()
        raise RuntimeError("the voice filter (pipewire filter-chain) did not start")

    async def stop(self) -> None:
        await proc.terminate(self._proc)
        self._proc = None
        self._drop_conf()

    def _drop_conf(self) -> None:
        if self._conf is not None:
            with contextlib.suppress(OSError):
                self._conf.unlink()
            self._conf = None
