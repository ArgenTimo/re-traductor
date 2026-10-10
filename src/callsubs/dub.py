"""Dubbing (DL-55): the finished subtitles of a lane spoken by a synthesiser into a device.

incoming → my real speakers/headphones (the original is intercepted, see audio/routing.py);
outgoing → the virtual microphone "CallSubs Microphone". The text is the fast final translation
of each utterance (or the transcript itself without a translator). One continuous playback stream
per lane (``pacat``, no shell); its fill level tells how far the speech is behind: then the next
phrases are synthesised faster, and if it is still more than ``max_lag_sec`` behind, the oldest
waiting phrases are skipped — late speech is worse than missing speech in a conversation.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import shutil
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from callsubs import logs
from callsubs.config import DubLane, Lane
from callsubs.tts.base import PCM, TTSEngine, TTSError, resample

log = logs.get("dub")

PLAY_RATE = 24000
MAX_SPEEDUP = 1.6
AHEAD_SEC = 0.4  # synthesise the next phrase only when the current one has this much left to play
FIT_SLACK = 1.1  # synthesised speech may be this much longer than the original before it is re-made faster
_SENTENCES = re.compile(r"(?<=[.!?…。？！])\s+")


def split_sentences(text: str, max_chars: int = 220) -> list[str]:
    """Speak sentence by sentence: the first one starts sooner and stale ones can be skipped singly."""
    out: list[str] = []
    for sent in _SENTENCES.split(text.strip()):
        while len(sent) > max_chars:  # an endless sentence: cut at the last comma/space before the limit
            cut = max(sent.rfind(", ", 0, max_chars), sent.rfind(" ", 0, max_chars))
            cut = cut if cut > max_chars // 3 else max_chars
            out.append(sent[:cut + 1].strip())
            sent = sent[cut + 1:]
        if sent.strip():
            out.append(sent.strip())
    return out


class Player(Protocol):
    async def write(self, pcm: PCM) -> None: ...
    async def close(self) -> None: ...


class PacatPlayer:
    """Raw float32 mono into one PulseAudio/PipeWire playback stream on a chosen sink."""

    def __init__(self, sink: str, lane: Lane, rate: int = PLAY_RATE) -> None:
        self.sink = sink
        self.lane = lane
        self.rate = rate
        self._p: asyncio.subprocess.Process | None = None

    async def _ensure(self) -> asyncio.subprocess.Process:
        if self._p is None or self._p.returncode is not None:
            exe = shutil.which("pacat")
            if exe is None:
                raise RuntimeError("pacat not found (install pulseaudio-utils)")
            self._p = await asyncio.create_subprocess_exec(
                exe, "--playback", f"--device={self.sink}", "--format=float32le", f"--rate={self.rate}",
                "--channels=1", "--raw", "--latency-msec=60", f"--client-name=callsubs-dub-{self.lane}",
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        return self._p

    async def write(self, pcm: PCM) -> None:
        p = await self._ensure()
        assert p.stdin is not None
        p.stdin.write(pcm.astype("<f4").tobytes())
        await p.stdin.drain()

    async def close(self) -> None:
        if self._p is not None and self._p.returncode is None:
            with contextlib.suppress(Exception):
                assert self._p.stdin is not None
                self._p.stdin.close()
                await asyncio.wait_for(self._p.wait(), 2)
            if self._p.returncode is None:
                self._p.kill()


@dataclass
class Phrase:
    utt: int
    text: str
    at: float
    src_sec: float | None = None  # how long the original took to say it (the dub tries to fit)


class Dubber:
    def __init__(self, lane: Lane, engine: TTSEngine, player: Player, cfg: DubLane, max_lag_sec: float,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.lane = lane
        self.engine = engine
        self.player = player
        self.cfg = cfg
        self.max_lag = max_lag_sec
        self.clock = clock
        self.queue: deque[Phrase] = deque()
        self._wake = asyncio.Event()
        self._play_end = 0.0  # when the audio written so far finishes playing
        self.ready = False
        self.spoken = 0
        self.skipped = 0
        self.failed = 0
        self.refits = 0
        self.synth_ms: deque[float] = deque(maxlen=100)

    async def start(self) -> None:
        await self.engine.start()
        self.ready = True
        log.info("dubbing on", lane=self.lane, engine=self.engine.name)

    def say(self, utt: int, text: str, src_sec: float | None = None) -> None:
        parts = split_sentences(text)
        if not parts:
            return
        total = sum(len(p) for p in parts)
        now = self.clock()
        for p in parts:
            share = src_sec * len(p) / total if src_sec else None
            self.queue.append(Phrase(utt, p, now, share))
        self._wake.set()

    @property
    def lag_sec(self) -> float:
        """Audio already queued for playback (how far behind the speech is)."""
        return max(0.0, self._play_end - self.clock())

    def behind_sec(self, ph: Phrase) -> float:
        """How late this phrase would start: its age now + what is still playing."""
        return self.clock() - ph.at + self.lag_sec

    def _speed(self, ph: Phrase) -> float:
        """Faster when behind: by how late this phrase is and how many are still waiting after it."""
        behind = self.behind_sec(ph) + 1.5 * len(self.queue)
        speed = self.cfg.speed
        if behind > self.max_lag / 3:
            speed *= min(MAX_SPEEDUP, 1.0 + (behind - self.max_lag / 3) / self.max_lag)
        return min(2.0, speed)

    def _drop_stale(self) -> None:
        """Older phrases that would start more than ``max_lag`` late are skipped (the newest is kept)."""
        while len(self.queue) > 1 and self.behind_sec(self.queue[0]) > self.max_lag:
            self.queue.popleft()
            self.skipped += 1

    async def run(self) -> None:
        while True:
            if not self.queue:
                self._wake.clear()
                await self._wake.wait()
                continue
            if self.lag_sec > AHEAD_SEC:
                # do not pile audio into the player (it could not be skipped there): wait, new phrases
                # keep arriving and the stale ones are dropped before they cost a synthesis
                await asyncio.sleep(min(0.2, self.lag_sec - AHEAD_SEC))
                continue
            self._drop_stale()
            ph = self.queue.popleft()
            t0 = time.monotonic()
            speed = self._speed(ph)
            try:
                speech = await self.engine.synthesize(ph.text, speed)
                if ph.src_sec and speech.seconds > ph.src_sec * FIT_SLACK and speed < MAX_SPEEDUP:
                    # longer than the original: say it again faster so the dub keeps pace with the speaker
                    faster = min(MAX_SPEEDUP, speed * speech.seconds / ph.src_sec)
                    speech = await self.engine.synthesize(ph.text, faster)
                    self.refits += 1
            except TTSError as e:
                self.failed += 1
                log.warning("synthesis failed", lane=self.lane, error=str(e))
                continue
            except Exception as e:  # a plugin may raise anything: keep dubbing
                self.failed += 1
                log.warning("synthesis failed", lane=self.lane, error=repr(e)[:200])
                continue
            self.synth_ms.append((time.monotonic() - t0) * 1000)
            pcm = resample(speech.pcm, speech.sample_rate, PLAY_RATE)
            if self.cfg.volume != 100:
                pcm = np.clip(pcm * (self.cfg.volume / 100), -1.0, 1.0).astype(np.float32)
            try:
                await self.player.write(pcm)
            except (OSError, RuntimeError) as e:
                self.failed += 1
                log.warning("playback failed", lane=self.lane, error=str(e))
                continue
            now = self.clock()
            self._play_end = max(self._play_end, now) + len(pcm) / PLAY_RATE
            self.spoken += 1

    def stats(self) -> dict[str, object]:
        lat = sorted(self.synth_ms)
        return {"engine": self.engine.name, "spoken": self.spoken, "skipped": self.skipped, "failed": self.failed,
                "refits": self.refits,
                "queue": len(self.queue), "lag_sec": round(self.lag_sec, 2),
                "synth_p50_ms": round(lat[len(lat) // 2]) if lat else None}

    async def close(self) -> None:
        await self.player.close()
        await self.engine.close()
