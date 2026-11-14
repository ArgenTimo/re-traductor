"""Utterance segmentation (ARCHITECTURE §5, ASR.md §3, DL-4/DL-5).

Pure state machine, no I/O, driven in lane audio time:

- ``speech_start`` / ``speech_end`` come from the VAD gate;
- ``text`` is the full ASR stream text since the last ASR reset (append-mostly for RNNT);
- an utterance is ``stream_text[offset:]``; the ASR stream is NOT reset between utterances;
- text arriving within ``late_tail_ms`` after a final is appended to that final (new revision);
- long utterances are force-cut at the last sentence boundary inside the stable prefix.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from callsubs.asr.base import PCM, RtfMeter, StreamingASR
from callsubs.bus import AsrFinal, AsrPartial, Event, SpeechEnd, SpeechStart
from callsubs.config import Lane

if TYPE_CHECKING:
    from callsubs.audio.vad import VadModel

SegEvent = AsrPartial | AsrFinal

_SENTENCE_END = re.compile(r"[.?!…。？！]+[\"'»”)\]]*\s+")
_COMMA = re.compile(r"[,;:—–]\s+")
_SPACE = re.compile(r"\s+")
_ENDS_SENTENCE = re.compile(r"[.?!…。？！][\"'»”)\]]*\s*$")


def normalize_text(text: str) -> str:
    """Whitespace/punctuation cleanup before display and translation (ASR.md §4)."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.?!…;:])", r"\1", text)
    text = re.sub(r"([,;:])\1+", r"\1", text)
    text = re.sub(r"([?!])\1+", r"\1", text)
    text = re.sub(r"(?<!\.)\.\.(?!\.)", ".", text)
    text = re.sub(r"^[,.;:—–\-]+\s*", "", text)
    return text


@dataclass(slots=True)
class SegmentParams:
    max_utt_sec: float = 12.0
    max_words: int = 40
    late_tail_ms: int = 1000


@dataclass(slots=True)
class _Open:
    id: int
    start_t: float
    offset: int  # index in stream text where this utterance begins
    last_text: str = ""
    last_stable: int = -1


@dataclass(slots=True)
class _Closed:
    id: int
    offset: int
    end_t: float
    text: str
    revision: int = 0


@dataclass
class Segmenter:
    lane: Lane
    params: SegmentParams = field(default_factory=SegmentParams)
    next_id: int = 1
    _text: str = ""
    _stable: int = 0
    _offset: int = 0
    _open: _Open | None = None
    _closed: _Closed | None = None

    @property
    def in_speech(self) -> bool:
        return self._open is not None

    @property
    def current_id(self) -> int | None:
        return self._open.id if self._open else None

    # ------------------------------------------------------------------ inputs

    def speech_start(self, t: float) -> list[SegEvent]:
        if self._open is not None:
            return []
        self._open = _Open(self.next_id, t, len(self._text))
        self.next_id += 1
        self._closed = None
        return []

    def speech_end(self, t: float) -> list[SegEvent]:
        u = self._open
        if u is None:
            return []
        self._open = None
        text = normalize_text(self._text[u.offset:])
        self._offset = len(self._text)
        self._closed = _Closed(u.id, u.offset, t, text)
        return [AsrFinal(self.lane, u.id, text, t)]

    def text(self, text: str, stable_len: int, t: float) -> list[SegEvent]:
        self._text = text
        self._stable = min(stable_len, len(text))
        if self._open is None:
            return self._late_tail(t)
        events: list[SegEvent] = []
        cut = self._maybe_cut(t)
        if cut is not None:
            events.append(cut)
        u = self._open
        cur = normalize_text(text[u.offset:])
        stable_rel = len(normalize_text(text[u.offset:max(u.offset, self._stable)]))
        if cur and (cur != u.last_text or stable_rel != u.last_stable):
            u.last_text, u.last_stable = cur, stable_rel
            events.append(AsrPartial(self.lane, u.id, cur, min(stable_rel, len(cur)), t))
        return events

    def asr_reset(self) -> None:
        """The ASR stream was reset: its text restarts from empty."""
        self._text = ""
        self._stable = 0
        self._offset = 0
        self._closed = None
        if self._open is not None:
            self._open.offset = 0

    def force_end(self, t: float) -> list[SegEvent]:
        """Close the open utterance now (device switch, pause, shutdown)."""
        events = self.speech_end(t)
        self._closed = None
        return events

    # ------------------------------------------------------------------ internals

    def _late_tail(self, t: float) -> list[SegEvent]:
        c = self._closed
        if c is None or len(self._text) <= self._offset:
            return []
        if (t - c.end_t) * 1000 > self.params.late_tail_ms:
            self._closed = None
            self._offset = len(self._text)
            return []
        text = normalize_text(self._text[c.offset:])
        self._offset = len(self._text)
        if text == c.text:
            return []
        c.text = text
        c.revision += 1
        return [AsrFinal(self.lane, c.id, text, t, revision=c.revision)]

    def _maybe_cut(self, t: float) -> AsrFinal | None:
        u = self._open
        assert u is not None
        raw = self._text[u.offset:]
        words = len(raw.split())
        dur = t - u.start_t
        p = self.params
        if dur <= p.max_utt_sec and words <= p.max_words:
            return None
        stable_raw = raw[: max(0, self._stable - u.offset)]
        pos = _last_boundary(_SENTENCE_END, stable_raw)
        if pos is None:
            pos = _last_boundary(_COMMA, stable_raw)
        if pos is None and (dur > 2 * p.max_utt_sec or words > 2 * p.max_words):
            pos = _last_boundary(_SPACE, stable_raw)
        if pos is None:
            return None
        head = normalize_text(raw[:pos])
        if not head:
            return None
        final = AsrFinal(self.lane, u.id, head, t)
        self._open = _Open(self.next_id, t, u.offset + pos)
        self.next_id += 1
        return final


def _last_boundary(rx: re.Pattern[str], s: str) -> int | None:
    last = None
    for m in rx.finditer(s):
        last = m.end()
    return last


# ---------------------------------------------------------------------------- lane front-end


@dataclass(slots=True)
class PipelineParams:
    vad_threshold: float = 0.5
    min_speech_ms: int = 96
    pause_ms: int = 600
    sentence_pause_ms: int = 350
    preroll_ms: int = 200
    feed_tail_ms: int = 1500
    reset_after_silence_sec: float = 3.0
    reset_min_stream_sec: float = 60.0
    reset_force_stream_sec: float = 120.0
    segment: SegmentParams = field(default_factory=SegmentParams)


class SpeechPipeline:
    """VAD → ASR feed gate → StreamingASR → Segmenter for one lane.

    Synchronous and single-threaded: the app runs ``process`` in the lane's ASR thread, tests
    and benchmarks call it directly. Returns bus events in order.
    """

    def __init__(self, lane: Lane, asr: StreamingASR, vad: VadModel, params: PipelineParams | None = None) -> None:
        from callsubs.audio.vad import AsrFeedGate, VadGate, Windower

        self.lane = lane
        self.asr = asr
        self.vad = vad
        self.p = params or PipelineParams()
        self.gate = VadGate(self.p.vad_threshold, self.p.min_speech_ms, self.p.pause_ms, self.p.sentence_pause_ms)
        self.gate.sentence_done = self.seg_sentence_done
        self.feed = AsrFeedGate(self.p.preroll_ms, self.p.feed_tail_ms)
        self.windows = Windower()
        self.seg = Segmenter(lane, self.p.segment)
        self.partials_enabled = True
        self.rtf = RtfMeter()
        self.level_db = -120.0  # input level of the last block (mic gate, AUDIO §5.4)
        self._t = 0.0
        self._stream_audio = 0.0
        self._last_speech_end = 0.0
        self._language: str | None = None  # a new language hint, applied in the next pause (DL-99)

    @property
    def speaking(self) -> bool:
        return self.gate.speaking

    def seg_sentence_done(self) -> bool:
        """The open utterance's recognised text ends with a sentence terminator."""
        u = self.seg._open
        return u is not None and bool(_ENDS_SENTENCE.search(u.last_text))

    def process(self, pcm: PCM, t_end: float) -> list[Event]:
        events: list[Event] = []
        if pcm.size:
            import numpy as np

            rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))
            self.level_db = 20 * float(np.log10(rms + 1e-12))
        t0 = t_end - pcm.size / 16000
        if abs(t0 - self._t) > 1e-3:  # dropped frames → jump in audio time
            self._t = t0
        from callsubs.audio.vad import WINDOW_SEC

        pos = self._t - self.windows.pending / 16000
        for w in self.windows.push(pcm):
            pos += WINDOW_SEC
            d = self.gate.update(self.vad.prob(w), pos)
            if d is None:
                continue
            if d.kind == "start":
                self.feed.speech(True, pos)
                events.append(SpeechStart(self.lane, d.t))
                events.extend(self.seg.speech_start(d.t))
            else:
                self.feed.speech(False, pos)
                self._last_speech_end = d.t  # actual end of speech, not the VAD decision time
                events.append(SpeechEnd(self.lane, d.t))
                events.extend(self._end_utterance(pos))
        self._t = t_end
        chunk = self.feed.push(pcm, t_end)
        if chunk is not None:
            with self.rtf.timed() as tm:
                tm.audio = chunk.size / 16000
                self.asr.accept(chunk)
                upd = self.asr.poll()
            self._stream_audio += chunk.size / 16000
            if upd is not None:
                events.extend(self._filter(self.seg.text(upd.text, upd.stable_len, t_end)))
        if self._language is not None and not self.gate.speaking and self.seg.current_id is None \
                and t_end - self._last_speech_end >= self.p.segment.late_tail_ms / 1000:
            self._switch_language(self._language)  # after the late tail of the last utterance
        elif self._should_reset(t_end):
            self.asr.reset()
            self.seg.asr_reset()
            self._stream_audio = 0.0
        return events

    def set_language(self, language: str) -> None:
        """The language hint of the recogniser, from the next pause on (thread-safe: only stored here)."""
        if language != getattr(self.asr, "language", None):
            self._language = language

    def _switch_language(self, language: str) -> None:
        self._language = None
        setter = getattr(self.asr, "set_language", None)
        if setter is None or not setter(language):
            return
        self.asr.reset()
        self.seg.asr_reset()
        self._stream_audio = 0.0

    def _end_utterance(self, t: float) -> list[Event]:
        if self.asr.continuous:
            return list(self.seg.speech_end(t))
        text = self.asr.finalize()
        out: list[Event] = list(self._filter(self.seg.text(text, len(text), t)))
        out.extend(self.seg.speech_end(t))
        self.asr.reset()
        self.seg.asr_reset()
        return out

    def _filter(self, evs: list[SegEvent]) -> list[SegEvent]:
        if self.partials_enabled:
            return evs
        return [e for e in evs if not isinstance(e, AsrPartial)]

    def _should_reset(self, t: float) -> bool:
        """Bound the continuous stream (memory, decode cost): reset in a long pause, or — when the
        speaker never pauses that long — in any pause longer than the late-tail window once the
        stream is older than ``reset_force_stream_sec`` (DL-27)."""
        if not self.asr.continuous or self.gate.speaking or self._stream_audio <= 0:
            return False
        silence = t - self._last_speech_end
        if self._stream_audio >= self.p.reset_min_stream_sec and silence >= self.p.reset_after_silence_sec:
            return True
        tail = self.p.segment.late_tail_ms / 1000
        return self._stream_audio >= self.p.reset_force_stream_sec and silence >= tail

    def force_end(self, t: float) -> list[Event]:
        """Close the open utterance (device switch, pause, shutdown)."""
        if not self.gate.speaking:
            return []
        self.gate.reset()
        self.feed.speech(False, t)
        out: list[Event] = [SpeechEnd(self.lane, t)]
        out.extend(self.seg.force_end(t))
        return out
