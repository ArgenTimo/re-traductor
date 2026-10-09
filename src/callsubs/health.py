"""Health: stage latencies, backlog/RTF and degradation (FR-15/16, ASR.md §5, ARCHITECTURE §6).

Degradation ladder (incoming always has priority):
1. outgoing backlog > 1.5 s → outgoing partial translations and partial ASR events are switched
   off (finals only);
2. incoming backlog > 1.5 s → status ``degraded`` with a hint to disable the outgoing lane;
recovery when the backlog stays < 0.5 s for 10 s.
Backend errors set ``error`` (subtitles keep showing the original) until the backend recovers.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from callsubs import logs
from callsubs.config import LANES, Lane

log = logs.get("health")

DEGRADE_MS = 1500.0
MT_SLOW_MS = 1500.0  # p50 of the last incoming translations above this → outgoing partials off (DL-37)
MT_OK_MS = 700.0
MT_WINDOW = 8
RECOVER_MS = 500.0
RECOVER_HOLD_SEC = 10.0


def _pct(xs: deque[float], q: float) -> float | None:
    return round(float(np.percentile(np.array(xs), q)), 3) if xs else None


@dataclass
class Series:
    values: deque[float] = field(default_factory=lambda: deque(maxlen=1000))

    def add(self, v: float) -> None:
        self.values.append(v)

    def summary(self) -> dict[str, Any]:
        return {"n": len(self.values), "p50": _pct(self.values, 50), "p95": _pct(self.values, 95)}


@dataclass
class _UttTimes:
    speech_start: float | None = None
    first_partial: float | None = None
    speech_end: float | None = None
    asr_final: float | None = None
    first_text: float | None = None
    final_text: float | None = None


class Health:
    STAGES = ("asr_first_partial", "asr_final_after_end", "first_text", "final_text_after_end",
              "mt_first_token_ms", "mt_last_token_ms")

    def __init__(self, on_status: Callable[[str, str], None],
                 set_partials: Callable[[Lane, bool], None],
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.on_status = on_status
        self.set_partials = set_partials
        self.clock = clock
        self.series: dict[tuple[Lane, str], Series] = {(ln, s): Series() for ln in LANES for s in self.STAGES}
        self.utts: dict[tuple[Lane, int], _UttTimes] = {}
        self._open_start: dict[Lane, float] = {}
        self.backlog_ms: dict[Lane, float] = {ln: 0.0 for ln in LANES}
        self.rtf: dict[Lane, float] = {ln: 0.0 for ln in LANES}
        self.dropped: dict[Lane, int] = {ln: 0 for ln in LANES}
        self.degraded: dict[Lane, bool] = {ln: False for ln in LANES}
        self._calm_since: dict[Lane, float | None] = {ln: None for ln in LANES}
        self.errors: dict[str, str] = {}
        self.mt_slow = False
        self.state = ("ok", "")

    # ---------------------------------------------------------------- latency marks (wall clock)

    def _u(self, lane: Lane, utt: int) -> _UttTimes:
        key = (lane, utt)
        if key not in self.utts:
            if len(self.utts) > 400:
                for k in sorted(self.utts, key=lambda k: k[1])[:200]:
                    del self.utts[k]
            # only the first utterance after a VAD speech start gets the onset; utterances produced by
            # a forced cut inside continuous speech have no onset of their own (not measured)
            self.utts[key] = _UttTimes(speech_start=self._open_start.pop(lane, None))
        return self.utts[key]

    def speech_start(self, lane: Lane, wall: float) -> None:
        self._open_start[lane] = wall

    def speech_end(self, lane: Lane, utt: int | None, wall: float) -> None:
        if utt is not None:
            self._u(lane, utt).speech_end = wall

    def asr_partial(self, lane: Lane, utt: int) -> None:
        u = self._u(lane, utt)
        if u.first_partial is None:
            u.first_partial = self.clock()
            if u.speech_start is not None:
                self.series[(lane, "asr_first_partial")].add(u.first_partial - u.speech_start)

    def asr_final(self, lane: Lane, utt: int) -> None:
        u = self._u(lane, utt)
        if u.asr_final is None:
            u.asr_final = self.clock()
            if u.speech_end is not None:
                self.series[(lane, "asr_final_after_end")].add(u.asr_final - u.speech_end)

    def text_shown(self, lane: Lane, utt: int, final: bool) -> None:
        u = self._u(lane, utt)
        now = self.clock()
        if u.first_text is None and u.speech_start is not None:
            u.first_text = now
            self.series[(lane, "first_text")].add(now - u.speech_start)
        if final and u.final_text is None and u.speech_end is not None:
            u.final_text = now
            self.series[(lane, "final_text_after_end")].add(now - u.speech_end)

    def mt_times(self, lane: Lane, first_ms: list[float], last_ms: list[float]) -> None:
        for v in first_ms:
            self.series[(lane, "mt_first_token_ms")].add(v)
        for v in last_ms:
            self.series[(lane, "mt_last_token_ms")].add(v)
        if lane == "incoming" and last_ms:
            self._check_mt_speed()

    def _check_mt_speed(self) -> None:
        """A slow translator (battery, busy CPU) is shared by both lanes: give it to incoming."""
        recent = list(self.series[("incoming", "mt_last_token_ms")].values)[-MT_WINDOW:]
        if len(recent) < 3:
            return
        p50 = float(np.median(recent))
        if not self.mt_slow and p50 > MT_SLOW_MS:
            self.mt_slow = True
            log.warning("translation is slow: outgoing partial translations off", p50_ms=round(p50))
            self.set_partials("outgoing", False)
        elif self.mt_slow and p50 < MT_OK_MS:
            self.mt_slow = False
            log.info("translation fast again")
            if not self.degraded["outgoing"]:
                self.set_partials("outgoing", True)
        self._publish()

    # ---------------------------------------------------------------- load / backends

    def update_load(self, lane: Lane, backlog_ms: float, rtf: float, dropped: int) -> None:
        self.backlog_ms[lane] = backlog_ms
        self.rtf[lane] = rtf
        self.dropped[lane] = dropped
        now = self.clock()
        if backlog_ms > DEGRADE_MS and not self.degraded[lane]:
            self.degraded[lane] = True
            self._calm_since[lane] = None
            log.warning("lane is falling behind", lane=lane, backlog_ms=round(backlog_ms), rtf=round(rtf, 2))
            if lane == "outgoing":
                self.set_partials("outgoing", False)
        elif self.degraded[lane]:
            if backlog_ms < RECOVER_MS:
                since = self._calm_since[lane]
                if since is None:
                    self._calm_since[lane] = now
                elif now - since >= RECOVER_HOLD_SEC:
                    self.degraded[lane] = False
                    log.info("lane recovered", lane=lane)
                    if lane == "outgoing" and not self.mt_slow:
                        self.set_partials("outgoing", True)
            else:
                self._calm_since[lane] = None
        self._publish()

    def backend(self, component: str, ok: bool, msg: str) -> None:
        if ok:
            if self.errors.pop(component, None) is not None:
                log.info("backend recovered", component=component)
        elif self.errors.get(component) != msg:
            log.warning("backend error", component=component, msg=msg)
            self.errors[component] = msg
        self._publish()

    def _publish(self) -> None:
        if self.errors:
            comp, msg = next(iter(self.errors.items()))
            state = ("error", f"{comp}: {msg}"[:200])
        elif self.degraded["incoming"]:
            state = ("degraded", "incoming lane is behind real time: disable the outgoing lane (ctl hide outgoing / "
                                 "restart with --no-outgoing)")
        elif self.degraded["outgoing"]:
            state = ("degraded", "outgoing lane behind real time: outgoing shows finals only")
        elif self.mt_slow:
            state = ("degraded", "translation is slow (battery or busy CPU?): outgoing shows finals only")
        else:
            state = ("ok", "")
        if state != self.state:
            self.state = state
            self.on_status(*state)

    def stats(self) -> dict[str, Any]:
        return {
            "lanes": {
                ln: {
                    "rtf": round(self.rtf[ln], 3), "backlog_ms": round(self.backlog_ms[ln]),
                    "dropped_frames": self.dropped[ln], "degraded": self.degraded[ln],
                    **{s: self.series[(ln, s)].summary() for s in self.STAGES},
                }
                for ln in LANES
            },
            "errors": dict(self.errors),
            "state": self.state[0],
        }
