"""Core event bus and event types (ARCHITECTURE §3).

Audio frames do not go through the bus: each lane moves PCM through its own bounded queue
(see ``audio/capture.py``). The bus carries everything that several components observe:
VAD/ASR/MT/subtitle/control/health events.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import numpy.typing as npt

from callsubs.config import Lane

TranslatorTag = Literal["local", "claude-cli", "claude-api", "api", "none"]


@dataclass(slots=True)
class Utterance:
    lane: Lane
    id: int
    started_at: float
    src_lang: str
    dst_lang: str
    src_text: str = ""
    src_stable_len: int = 0
    dst_text: str = ""
    is_final: bool = False
    translator: TranslatorTag = "none"
    revision: int = 0
    unstable_from: int | None = None
    untranslated: bool = False

    def copy(self) -> Utterance:
        return replace(self)


@dataclass(frozen=True, slots=True)
class AudioFrames:
    lane: Lane
    pcm: npt.NDArray[np.float32]
    t: float


@dataclass(frozen=True, slots=True)
class SpeechStart:
    lane: Lane
    t: float


@dataclass(frozen=True, slots=True)
class SpeechEnd:
    lane: Lane
    t: float


@dataclass(frozen=True, slots=True)
class AsrPartial:
    lane: Lane
    utt_id: int
    text: str
    stable_len: int
    t: float


@dataclass(frozen=True, slots=True)
class AsrFinal:
    lane: Lane
    utt_id: int
    text: str
    t: float
    revision: int = 0  # >0 for a late-tail revision of an already finalised utterance


@dataclass(frozen=True, slots=True)
class MtResult:
    lane: Lane
    utt_id: int
    revision: int
    text: str
    final: bool
    translator: TranslatorTag
    streaming: bool = False
    src_text: str = ""
    src_stable_len: int = 0
    unstable_from: int | None = None  # char index in ``text`` where the not-yet-stable tail begins
    untranslated: bool = False  # backend failed: ``text`` is the source text


@dataclass(frozen=True, slots=True)
class SubtitleUpdate:
    utterance: Utterance


@dataclass(frozen=True, slots=True)
class SubtitleClear:
    lane: Lane


ControlCmd = Literal["toggle", "show", "hide", "share_mode", "pause", "resume", "quit", "reload_style"]


@dataclass(frozen=True, slots=True)
class Control:
    cmd: ControlCmd
    lane: Lane | None = None
    arg: str | None = None


@dataclass(frozen=True, slots=True)
class HealthBacklog:
    lane: Lane
    backlog_ms: float


@dataclass(frozen=True, slots=True)
class HealthBackendError:
    component: str
    msg: str


@dataclass(frozen=True, slots=True)
class HealthBackendRecovered:
    component: str


@dataclass(frozen=True, slots=True)
class HealthStatus:
    state: Literal["ok", "degraded", "error"]
    msg: str = ""


Event = (
    AudioFrames | SpeechStart | SpeechEnd | AsrPartial | AsrFinal | MtResult | SubtitleUpdate
    | SubtitleClear | Control | HealthBacklog | HealthBackendError | HealthBackendRecovered | HealthStatus
)


@dataclass(eq=False)
class Subscription:
    types: tuple[type, ...]
    queue: asyncio.Queue[Event]
    dropped: int = 0
    _bus: EventBus | None = field(default=None, repr=False)

    async def get(self) -> Event:
        return await self.queue.get()

    def close(self) -> None:
        if self._bus is not None:
            self._bus.unsubscribe(self)
            self._bus = None


class EventBus:
    """Fan-out pub/sub over bounded asyncio queues; a slow subscriber loses its oldest events."""

    def __init__(self) -> None:
        self._subs: list[Subscription] = []

    def subscribe(self, types: Iterable[type] | None = None, maxsize: int = 1000) -> Subscription:
        sub = Subscription(tuple(types or ()), asyncio.Queue(maxsize=maxsize))
        sub._bus = self
        self._subs.append(sub)
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        if sub in self._subs:
            self._subs.remove(sub)

    def publish(self, event: Event) -> None:
        for sub in self._subs:
            if sub.types and not isinstance(event, sub.types):
                continue
            q = sub.queue
            if q.full():
                q.get_nowait()
                sub.dropped += 1
            q.put_nowait(event)
