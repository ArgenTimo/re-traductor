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
from typing import TYPE_CHECKING, Protocol

import numpy as np

from callsubs import logs
from callsubs.config import DubLane, Lane
from callsubs.tts.base import PCM, TTSEngine, TTSError, resample, trim_silence

if TYPE_CHECKING:
    from callsubs.tts.voiceset import SpeakerVoices

log = logs.get("dub")

PLAY_RATE = 24000
MAX_SPEEDUP = 1.6
AHEAD_SEC = 0.4  # synthesise the next phrase at the latest when the current one has this much left to play
HANDOVER_SEC = 0.08  # the next sentence goes to the player when the current one has this much left
BOOST_ABOVE_SEC = 2.0  # sentences starting later than this after their text appeared → speed up overall
FIT_SLACK = 1.1  # synthesised speech may be this much longer than the original before it is re-made faster
_SENTENCES = re.compile(r"(?<=[.!?…。？！])\s+")


def _ends(sentence: str) -> bool:
    return bool(re.search(r"[.!?…。？！][\"'»”)\]]*$", sentence.strip()))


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


class PortPlayer(PacatPlayer):
    """Windows / macOS (DL-94): the same raw stream into ``callsubs.audio.portio play`` on a device."""

    async def _ensure(self) -> asyncio.subprocess.Process:
        if self._p is None or self._p.returncode is not None:
            from callsubs import proc

            argv = proc.module_argv("callsubs.audio.portio", "play", "--device", self.sink or "default",
                                    "--rate", str(self.rate))
            self._p = await proc.spawn(argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
                                       stderr=asyncio.subprocess.DEVNULL)
        return self._p


def make_player(sink: str, lane: Lane, rate: int = PLAY_RATE) -> PacatPlayer:
    import sys

    return PacatPlayer(sink, lane, rate) if sys.platform.startswith("linux") else PortPlayer(sink, lane, rate)


@dataclass
class Phrase:
    utt: int
    text: str
    at: float
    src_sec: float | None = None  # how long the original took to say it (the dub tries to fit)
    pause: float = 0.0  # silence before it, as the speaker paused (DL-71)
    pos: float = 0.0  # where it starts in its utterance's text, 0…1 (whose voice, DL-74)


FADE_SEC = 0.008


def fade_edges(pcm: PCM, sec: float = FADE_SEC, rate: int = PLAY_RATE) -> PCM:
    """A few ms fade in/out: trimmed sentences played back to back would click at the cut."""
    n = min(int(sec * rate), len(pcm) // 2)
    if n < 2:
        return pcm
    out = pcm.astype(np.float32, copy=True)
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


@dataclass
class PausePolicy:
    """How the speaker's pauses become pauses in the dub (DL-71)."""

    follow: bool = True
    scale: float = 0.6
    max_sec: float = 1.2
    sentence_sec: float = 0.15

    def between(self, gap_sec: float | None) -> float:
        """Before the first sentence of a phrase: the speaker's silence before it, scaled and capped."""
        if not self.follow or gap_sec is None or gap_sec <= 0:
            return 0.0
        return min(self.max_sec, gap_sec * self.scale)

    def sentence(self) -> float:
        return self.sentence_sec if self.follow else 0.0


class Dubber:
    def __init__(self, lane: Lane, engine: TTSEngine, player: Player, cfg: DubLane, max_lag_sec: float,
                 clock: Callable[[], float] = time.monotonic, pauses: PausePolicy | None = None,
                 voices: SpeakerVoices | None = None,
                 speaker_of: Callable[[int, float], int | None] | None = None) -> None:
        self.lane = lane
        self.engine = engine
        self.player = player
        self.cfg = cfg
        self.max_lag = max_lag_sec
        self.clock = clock
        self.queue: deque[Phrase] = deque()
        self.pauses = pauses or PausePolicy()
        self.voices = voices  # a voice per speaker (DL-72)
        self.speaker_of = speaker_of
        self._begun: deque[int] = deque(maxlen=200)  # utterances whose first sentence is queued
        self.paused_sec = 0.0
        self._wake = asyncio.Event()
        self._play_end = 0.0  # when the audio written so far finishes playing
        self.ready = False
        self.spoken = 0
        self.skipped = 0
        self.failed = 0
        self.refits = 0
        self._early: dict[int, int] = {}  # utterance → sentences already spoken from partials
        self._rate: float | None = None  # characters per second of original speech (moving average)
        self.boost = 1.0
        self.synth_ms: deque[float] = deque(maxlen=100)
        self.start_delay: deque[float] = deque(maxlen=100)

    async def start(self) -> None:
        await self.engine.start()
        self.ready = True
        log.info("dubbing on", lane=self.lane, engine=self.engine.name)

    def say(self, utt: int, text: str, src_sec: float | None = None, gap_sec: float | None = None) -> None:
        """A finished utterance: the sentences not spoken early (``say_early``) yet."""
        parts = split_sentences(text)
        if src_sec and text.strip():
            # how fast the speaker goes, in characters of this lane's text per second of original speech:
            # sentences spoken early (no timing of their own) are fitted with it
            rate = len(text.strip()) / src_sec
            self._rate = rate if self._rate is None else 0.7 * self._rate + 0.3 * rate
        done = self._early.pop(utt, 0)
        whole = len(text) or 1
        start = sum(len(p) + 1 for p in parts[:done]) / whole
        if done:
            parts = parts[done:]
            src_sec = None
        self._enqueue(utt, parts, src_sec, gap_sec, start, whole)

    def say_early(self, utt: int, stable_text: str, gap_sec: float | None = None) -> None:
        """The stable part of a translation still in progress: complete sentences are spoken at once
        instead of waiting for the end of a long utterance (DL-57). The last piece may still grow."""
        parts = split_sentences(stable_text)
        complete = parts[:-1] if parts and not _ends(parts[-1]) else parts
        done = self._early.get(utt, 0)
        new = complete[done:]
        whole = len(stable_text) or 1
        start = sum(len(p) + 1 for p in complete[:done]) / whole
        if new:
            self._early[utt] = done + len(new)
            if len(self._early) > 100:
                for k in sorted(self._early)[:50]:
                    del self._early[k]
            self._enqueue(utt, new, None, gap_sec, start, whole)

    def _enqueue(self, utt: int, parts: list[str], src_sec: float | None, gap_sec: float | None = None,
                 start: float = 0.0, whole: int = 0) -> None:
        if not parts:
            return
        total = sum(len(p) for p in parts)
        now = self.clock()
        first = utt not in self._begun
        if first:
            self._begun.append(utt)
        for i, p in enumerate(parts):
            if src_sec:
                share: float | None = src_sec * len(p) / total
            else:
                share = len(p) / self._rate if self._rate else None
            pause = self.pauses.between(gap_sec) if first and i == 0 else self.pauses.sentence()
            self.queue.append(Phrase(utt, p, now, share, pause, min(1.0, start)))
            start += (len(p) + 1) / (whole or total)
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
        speed = self.cfg.speed * self.boost
        if behind > self.max_lag / 3:
            speed *= min(MAX_SPEEDUP, 1.0 + (behind - self.max_lag / 3) / self.max_lag)
        return min(2.0, speed)

    def _drop_stale(self) -> None:
        """Older phrases that would start more than ``max_lag`` late are skipped (the newest is kept)."""
        while len(self.queue) > 1 and self.behind_sec(self.queue[0]) > self.max_lag:
            self.queue.popleft()
            self.skipped += 1

    async def run(self) -> None:
        """Two stages so the speech is continuous (DL-62): while one sentence plays, the next one is
        synthesised and waits; it is handed to the player just before the current one ends — the only
        pauses left are the speaker's own (an empty queue)."""
        pending: tuple[Phrase, PCM] | None = None
        while True:
            if pending is None:
                if not self.queue:
                    self._wake.clear()
                    await self._wake.wait()
                    continue
                if self.lag_sec > self._prefetch_sec():
                    await asyncio.sleep(min(0.1, self.lag_sec - self._prefetch_sec()))
                    continue
                self._drop_stale()
                ph = self.queue.popleft()
                pcm = await self._render(ph)
                if pcm is not None:
                    pending = (ph, pcm)
                continue
            if self.lag_sec > HANDOVER_SEC:
                await asyncio.sleep(min(0.05, self.lag_sec - HANDOVER_SEC))
                continue
            ph, pcm = pending
            pending = None
            pcm = self._with_pause(ph, pcm)
            try:
                await self.player.write(pcm)
            except (OSError, RuntimeError) as e:
                self.failed += 1
                log.warning("playback failed", lane=self.lane, error=str(e))
                continue
            self._played(ph, pcm)

    def _with_pause(self, ph: Phrase, pcm: PCM) -> PCM:
        """Silence before a phrase so the dub pauses where the speaker did — only what the queue has not
        already left (an idle player is a pause too); shortened when the dub is far behind."""
        idle = max(0.0, self.clock() - self._play_end)
        need = ph.pause - idle
        behind = self.behind_sec(ph)
        if behind > self.max_lag / 2:
            need *= 0.5
        if need < 0.03:
            return pcm
        self.paused_sec += need
        return np.concatenate([np.zeros(round(need * PLAY_RATE), np.float32), pcm])

    def _prefetch_sec(self) -> float:
        """Start the next synthesis this long before the current sentence ends."""
        lat = sorted(self.synth_ms)
        p50 = lat[len(lat) // 2] / 1000 if lat else 0.5
        return max(AHEAD_SEC, 2 * p50 + HANDOVER_SEC)

    async def _render(self, ph: Phrase) -> PCM | None:
        t0 = time.monotonic()
        speed = self._speed(ph)
        engine = self.engine
        if self.voices is not None and self.speaker_of is not None:
            engine = self.voices.get(self.speaker_of(ph.utt, ph.pos))
        try:
            speech = await engine.synthesize(ph.text, speed)
            spoken_sec = len(trim_silence(speech.pcm, speech.sample_rate)) / max(1, speech.sample_rate)
            if ph.src_sec and spoken_sec > ph.src_sec * FIT_SLACK and speed < MAX_SPEEDUP:
                # longer than the original: say it again faster so the dub keeps pace with the speaker
                faster = min(MAX_SPEEDUP, speed * spoken_sec / ph.src_sec)
                speech = await engine.synthesize(ph.text, faster)
                self.refits += 1
        except TTSError as e:
            self.failed += 1
            log.warning("synthesis failed", lane=self.lane, error=str(e))
            return None
        except Exception as e:  # a plugin may raise anything: keep dubbing
            self.failed += 1
            log.warning("synthesis failed", lane=self.lane, error=repr(e)[:200])
            return None
        self.synth_ms.append((time.monotonic() - t0) * 1000)
        pcm = resample(trim_silence(speech.pcm, speech.sample_rate), speech.sample_rate, PLAY_RATE)
        if len(pcm) == 0:
            return None
        pcm = fade_edges(pcm)
        if self.cfg.volume != 100:
            pcm = np.clip(pcm * (self.cfg.volume / 100), -1.0, 1.0).astype(np.float32)
        return pcm

    def _played(self, ph: Phrase, pcm: PCM) -> None:
        now = self.clock()
        starts = max(self._play_end, now)
        delay = starts - ph.at  # text appeared → its sound starts
        self.start_delay.append(delay)
        # steady pace control: the synthetic speech runs longer than the speaker → speak faster overall,
        # back to normal once it keeps up (catches what per-phrase fitting misses)
        if delay > BOOST_ABOVE_SEC:
            self.boost = min(MAX_SPEEDUP / self.cfg.speed, self.boost * 1.06)
        elif delay < BOOST_ABOVE_SEC / 2:
            self.boost = max(1.0, self.boost * 0.97)
        self._play_end = starts + len(pcm) / PLAY_RATE
        self.spoken += 1

    def stats(self) -> dict[str, object]:
        lat = sorted(self.synth_ms)
        dl = sorted(self.start_delay)
        return {"engine": self.engine.name, "spoken": self.spoken, "skipped": self.skipped, "failed": self.failed,
                "refits": self.refits, "boost": round(self.boost, 2),
                "queue": len(self.queue), "lag_sec": round(self.lag_sec, 2),
                "synth_p50_ms": round(lat[len(lat) // 2]) if lat else None,
                "start_delay_p50_sec": round(dl[len(dl) // 2], 2) if dl else None}

    async def close(self) -> None:
        await self.player.close()
        if self.voices is not None:
            await self.voices.close()
        await self.engine.close()
