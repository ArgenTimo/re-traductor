"""Play a short sound now (voice previews, the calibration sample) on every system (DL-94): ``pacat`` on
Linux, the ``portio play`` worker on Windows and macOS."""

from __future__ import annotations

import asyncio
import shutil
import sys
from pathlib import Path

import numpy as np

from callsubs import proc


async def play_pcm(pcm: np.ndarray, rate: int, client: str = "callsubs-voice-preview") -> None:
    if sys.platform.startswith("linux"):
        exe = shutil.which("pacat")
        if exe is None:
            raise RuntimeError("pacat not found (install pulseaudio-utils)")
        argv = [exe, "--playback", "--format=float32le", f"--rate={rate}", "--channels=1", "--raw",
                f"--client-name={client}"]
    else:
        argv = proc.module_argv("callsubs.audio.portio", "play", "--rate", str(rate))
    p = await proc.spawn(argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
                         stderr=asyncio.subprocess.DEVNULL)
    await p.communicate(np.asarray(pcm, dtype="<f4").tobytes())


async def play_wav(path: Path) -> None:
    import soundfile as sf  # type: ignore[import-untyped]

    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    await play_pcm(data.mean(axis=1), int(rate))
