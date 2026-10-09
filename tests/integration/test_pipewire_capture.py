"""Real PipeWire: play a WAV into a temporary null sink and capture its monitor (TESTING §1)."""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import wave
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pytest

from callsubs.audio.capture import AudioCapture
from tests.fakes import tone_bursts

pytestmark = pytest.mark.pipewire


async def _sh(*cmd: str) -> str:
    p = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE)
    out, _ = await p.communicate()
    assert p.returncode == 0, cmd
    return out.decode().strip()


@pytest.fixture
async def null_sink() -> AsyncIterator[str]:
    if not (shutil.which("pactl") and shutil.which("pw-play")):
        pytest.skip("pactl/pw-play not available")
    name = "callsubs_test_sink"
    mod = await _sh("pactl", "load-module", "module-null-sink", f"sink_name={name}",
                    "sink_properties=device.description=CallSubsTest")
    try:
        await asyncio.sleep(0.3)
        yield name
    finally:
        await _sh("pactl", "unload-module", mod)


@pytest.mark.parametrize("tool", ["parec", "pw-record"])
async def test_capture_null_sink_monitor(null_sink: str, tool: str, tmp_path: Path) -> None:
    wav = tmp_path / "t.wav"
    pcm = (tone_bursts([(0.2, 1.5)], total=1.8) * 32767).astype(np.int16)
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())
    cap = AudioCapture("incoming", source=null_sink, tool=tool)
    task = asyncio.create_task(cap.run())
    await asyncio.sleep(0.4)
    play = await asyncio.create_subprocess_exec("pw-play", "--target", null_sink, str(wav))
    await play.wait()
    await asyncio.sleep(0.3)
    await cap.stop()
    with contextlib.suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, 3)
    frames = []
    while not cap.queue.empty():
        frames.append(cap.queue.get_nowait().pcm)
    audio = np.concatenate(frames)
    rms_db = 20 * np.log10(np.sqrt(np.mean(audio ** 2)) + 1e-9)
    assert audio.size / 16000 > 1.5
    assert rms_db > -40, rms_db
