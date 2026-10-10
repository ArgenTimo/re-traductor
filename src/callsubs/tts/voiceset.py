"""A voice for each speaker (DL-72, diarization step 2): speaker 1 keeps the lane's voice, every new
speaker gets another voice of the same language — of the same sex as the speaker when that can be told
from the pitch, a different one from the voices already in use otherwise. A new voice loads in the
background; until it is ready the lane's voice speaks."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from callsubs import logs
from callsubs.tts.base import TTSEngine

log = logs.get("dub")


class SpeakerVoices:
    def __init__(self, main: TTSEngine, main_voice: str, candidates: list[tuple[str, str | None]],
                 make: Callable[[str], TTSEngine], max_voices: int = 4) -> None:
        self.main = main
        self.main_voice = main_voice
        self.candidates = [(v, g) for v, g in candidates if v != main_voice]
        self.make = make
        self.max_voices = max_voices
        self.assigned: dict[int, str] = {1: main_voice}
        self.pitches: dict[int, list[float]] = {}
        self._asked: dict[int, int] = {}
        self._engines: dict[str, TTSEngine] = {main_voice: main}
        self._ready: set[str] = {main_voice}
        self._failed: set[str] = set()
        self._tasks: dict[str, asyncio.Task[Any]] = {}

    def add_pitch(self, speaker: int, hz: float | None) -> None:
        if hz is not None:
            p = self.pitches.setdefault(speaker, [])
            if len(p) < 20:
                p.append(hz)

    def gender(self, speaker: int) -> str | None:
        from callsubs.speakers import gender_of

        return gender_of(self.pitches.get(speaker, []))

    def voice_for(self, speaker: int) -> str | None:
        """Chosen once two phrases of the speaker are measured (one is too noisy to tell the sex) or on the
        second request; None until then."""
        if speaker in self.assigned:
            return self.assigned[speaker]
        self._asked[speaker] = self._asked.get(speaker, 0) + 1
        if len(self.pitches.get(speaker, [])) < 2 and self._asked[speaker] < 2:
            return None
        used = set(self.assigned.values()) | self._failed
        free = [(v, g) for v, g in self.candidates if v not in used]
        if not free or len(set(self.assigned.values())) >= self.max_voices:
            pool = sorted(set(self.assigned.values()) - self._failed) or [self.main_voice]
            voice = pool[(speaker - 1) % len(pool)]
        else:
            want = self.gender(speaker)
            voice = next((v for v, g in free if want is not None and g == want), free[0][0])
        self.assigned[speaker] = voice
        log.info("speaker voice", speaker=speaker, voice=voice, gender=self.gender(speaker))
        return voice

    def get(self, speaker: int | None) -> TTSEngine:
        """The engine for this speaker if it is loaded; the lane's voice meanwhile."""
        if speaker is None:
            return self.main
        voice = self.voice_for(speaker)
        if voice is None:
            return self.main
        if voice in self._ready:
            return self._engines[voice]
        if voice not in self._failed and voice not in self._tasks:
            self._tasks[voice] = asyncio.get_running_loop().create_task(self._load(voice))
        return self.main

    async def _load(self, voice: str) -> None:
        try:
            eng = self.make(voice)
            await eng.start()
        except Exception as e:
            log.warning("speaker voice failed to load", voice=voice, error=str(e)[:200])
            self._failed.add(voice)
            return
        self._engines[voice] = eng
        self._ready.add(voice)

    async def close(self) -> None:
        for t in self._tasks.values():
            t.cancel()
        for v, e in self._engines.items():
            if v != self.main_voice:
                await e.close()
