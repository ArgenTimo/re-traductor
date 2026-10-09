"""SubtitleStore: what each lane shows (FR-7…FR-10, ARCHITECTURE §5, OVERLAY §3–4).

Source of truth for subtitles and lane visibility/placement; the overlay only draws.

- current utterance = everything said since the last pause, translated as it grows;
- when the next utterance starts, the finished one moves to the dimmed "previous" line;
- ``fade_after_sec`` of silence after a final → ``clear`` (overlay fades out);
- translation results with an older revision, or partials after the final, are dropped;
  a late Claude refinement of the previous utterance updates the "previous" line;
- share mode (``ctl share-mode``) applies ``[share_mode]`` and restores the saved views.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from callsubs.bus import AsrFinal, AsrPartial, MtResult
from callsubs.config import LANES, Config, Lane, LaneStyle
from callsubs.mt.languages import short_tag
from callsubs.overlay.protocol import Message

Send = Callable[[Message], None]


@dataclass(slots=True)
class Shown:
    id: int
    src: str = ""
    dst: str = ""
    final: bool = False  # translation final
    asr_final: bool = False
    rev: int = 0
    unstable_from: int | None = None
    untranslated: bool = False
    final_at: float = 0.0


@dataclass(slots=True)
class LaneView:
    visible: bool
    monitor: str
    anchor: str
    margin_pct: float


def style_dict(style: LaneStyle) -> dict[str, Any]:
    return style.model_dump()


class SubtitleStore:
    def __init__(self, cfg: Config, send: Send, clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.send = send
        self.clock = clock
        self.cur: dict[Lane, Shown | None] = {ln: None for ln in LANES}
        self.prev: dict[Lane, tuple[int, str] | None] = {ln: None for ln in LANES}
        self.views: dict[Lane, LaneView] = {}
        for ln in LANES:
            st = cfg.overlay.lane(ln)
            self.views[ln] = LaneView(st.visible and cfg.lane_enabled(ln), st.monitor, st.anchor, st.margin_pct)
        self.saved_views: dict[Lane, LaneView] | None = None
        self.monitors: list[dict[str, Any]] = []
        self.status: tuple[str, str] = ("ok", "")
        self.paused = False
        self.labels = {ln: self._label(ln) for ln in LANES}

    def _label(self, lane: Lane) -> str | None:
        st = self.cfg.overlay.lane(lane)
        if not st.label:
            return None
        src, dst = self.cfg.lane_langs(lane)
        return f"{short_tag(dst)} ⟵ {short_tag(src)}"

    # ------------------------------------------------------------------ snapshot for (re)connect

    def snapshot(self) -> list[Message]:
        msgs: list[Message] = [{
            "t": "hello", "v": 1, "font_family": self.cfg.overlay.font_family,
            "x11_bypass_wm": self.cfg.overlay.x11_bypass_wm,
            "lanes": {ln: style_dict(self.cfg.overlay.lane(ln)) for ln in LANES},
        }]
        for ln in LANES:
            v = self.views[ln]
            msgs.append(self._placement(ln))
            msgs.append({"t": "visibility", "lane": ln, "visible": v.visible})
            if self.cur[ln] is not None:
                msgs.append(self._sub(ln))
        msgs.append({"t": "status", "state": self.status[0], "msg": self.status[1]})
        return msgs

    # ------------------------------------------------------------------ subtitle inputs

    def _is_new(self, ln: Lane, utt_id: int) -> bool:
        cur = self.cur[ln]
        return cur is None or cur.id != utt_id

    def on_asr(self, ev: AsrPartial | AsrFinal) -> None:
        ln = ev.lane
        if isinstance(ev, AsrFinal) and not ev.text and self._is_new(ln, ev.utt_id):
            return  # noise: nothing was shown for it, keep the screen as is
        cur = self._ensure(ln, ev.utt_id)
        if cur is None:
            return
        cur.src = ev.text
        if isinstance(ev, AsrFinal):
            cur.asr_final = True
            cur.final_at = self.clock()
            if not ev.text and not cur.dst:
                self.cur[ln] = None  # nothing was said (noise): keep the previous state
                return
        self._emit(ln)

    def on_mt(self, r: MtResult) -> None:
        ln = r.lane
        cur = self.cur[ln]
        p = self.prev[ln]
        if cur is not None and r.utt_id < cur.id:
            # late refinement of the previous utterance
            if r.final and p is not None and p[0] == r.utt_id and r.text:
                self.prev[ln] = (r.utt_id, r.text)
                self._emit(ln)
            return
        if r.final and not r.text and self._is_new(ln, r.utt_id):
            return
        cur = self._ensure(ln, r.utt_id)
        if cur is None or r.revision < cur.rev or (cur.final and not r.final):
            return
        cur.rev = r.revision
        cur.dst = r.text
        cur.final = r.final
        cur.unstable_from = None if r.final else r.unstable_from
        cur.untranslated = r.untranslated
        if r.final:
            cur.final_at = self.clock()
            if r.src_text:
                cur.src = r.src_text
            if not r.text and not cur.src:
                self.cur[ln] = None
                return
        self._emit(ln)

    def discard(self, lane: Lane, utt_id: int) -> None:
        """Bleed filter: drop an utterance that was the other side's voice."""
        cur = self.cur[lane]
        if cur is not None and cur.id == utt_id:
            self.cur[lane] = None
            if self.prev[lane] is None:
                self.send({"t": "clear", "lane": lane})
            else:
                pid, ptext = self.prev[lane]  # type: ignore[misc]
                self.cur[lane] = Shown(pid, dst=ptext, final=True, asr_final=True, final_at=self.clock())
                self.prev[lane] = None
                self._emit(lane)

    def _ensure(self, ln: Lane, utt_id: int) -> Shown | None:
        if self.paused:
            return None
        cur = self.cur[ln]
        if cur is not None and cur.id == utt_id:
            return cur
        if cur is not None and utt_id < cur.id:
            return None  # stale event of an older utterance
        if cur is not None:
            keep = self.cfg.overlay.lane(ln).show_previous and (cur.dst or cur.src)
            self.prev[ln] = (cur.id, cur.dst or cur.src) if keep else None
        new = Shown(utt_id)
        self.cur[ln] = new
        return new

    def tick(self) -> None:
        """Fade lanes that have been silent for ``fade_after_sec`` after a final."""
        now = self.clock()
        fade = self.cfg.segment.fade_after_sec
        for ln in LANES:
            cur = self.cur[ln]
            if cur is not None and cur.asr_final and now - cur.final_at >= fade:
                self.cur[ln] = None
                self.prev[ln] = None
                self.send({"t": "clear", "lane": ln})

    def clear_all(self) -> None:
        for ln in LANES:
            if self.cur[ln] is not None or self.prev[ln] is not None:
                self.cur[ln] = None
                self.prev[ln] = None
                self.send({"t": "clear", "lane": ln})

    def _sub(self, ln: Lane) -> Message:
        cur = self.cur[ln]
        assert cur is not None
        prev = self.prev[ln]
        return {
            "t": "sub", "lane": ln, "id": cur.id, "rev": cur.rev, "text": cur.dst, "src": cur.src,
            "final": cur.final, "unstable_from": cur.unstable_from, "untranslated": cur.untranslated,
            "prev": prev[1] if prev else None, "label": self.labels[ln],
        }

    def _emit(self, ln: Lane) -> None:
        if self.cur[ln] is not None:
            self.send(self._sub(ln))

    # ------------------------------------------------------------------ visibility / placement

    def _placement(self, ln: Lane) -> Message:
        v = self.views[ln]
        return {"t": "placement", "lane": ln, "monitor": v.monitor, "anchor": v.anchor, "margin_pct": v.margin_pct}

    def set_visible(self, ln: Lane, visible: bool) -> None:
        if not self.cfg.lane_enabled(ln):
            visible = False
        self.views[ln].visible = visible
        self.send({"t": "visibility", "lane": ln, "visible": visible})

    def toggle(self, ln: Lane) -> bool:
        self.set_visible(ln, not self.views[ln].visible)
        return self.views[ln].visible

    @property
    def share_active(self) -> bool:
        return self.saved_views is not None

    def primary_monitor(self) -> str | None:
        for m in self.monitors:
            if m.get("primary"):
                return str(m["name"])
        return str(self.monitors[0]["name"]) if self.monitors else None

    def _resolve(self, monitor: str) -> str | None:
        names = [str(m["name"]) for m in self.monitors]
        if monitor in names:
            return monitor
        return self.primary_monitor()

    def share_mode(self, state: str = "toggle") -> bool:
        on = (not self.share_active) if state == "toggle" else state == "on"
        if on and not self.share_active:
            self.saved_views = {ln: replace(v) for ln, v in self.views.items()}
            for ln in LANES:
                self._apply_share(ln)
        elif not on and self.saved_views is not None:
            saved, self.saved_views = self.saved_views, None
            for ln in LANES:
                self.views[ln] = saved[ln]
                self.send(self._placement(ln))
                self.send({"t": "visibility", "lane": ln, "visible": self.views[ln].visible})
        return self.share_active

    def _apply_share(self, ln: Lane) -> None:
        action = self.cfg.share_mode.incoming if ln == "incoming" else self.cfg.share_mode.outgoing
        if action == "auto":
            if ln == "outgoing":
                action = "keep"
            else:
                out_mon = self._resolve(self.views["outgoing"].monitor)
                others = [str(m["name"]) for m in self.monitors if str(m["name"]) != out_mon]
                action = f"move:{others[0]}" if others else "hide"
        if action == "hide":
            self.set_visible(ln, False)
        elif action.startswith("move:"):
            target = action[5:]
            if self.monitors and target not in [str(m["name"]) for m in self.monitors]:
                self.set_visible(ln, False)  # requested monitor is not connected: hide instead
                return
            self.views[ln].monitor = target
            self.send(self._placement(ln))

    def set_status(self, state: str, msg: str = "") -> None:
        if (state, msg) != self.status:
            self.status = (state, msg)
            self.send({"t": "status", "state": state, "msg": msg})

    def state(self) -> dict[str, Any]:
        return {
            "lanes": {ln: {"enabled": self.cfg.lane_enabled(ln), "visible": v.visible, "monitor": v.monitor}
                      for ln, v in self.views.items()},
            "share_mode": self.share_active,
            "paused": self.paused,
            "status": {"state": self.status[0], "msg": self.status[1]},
            "monitors": [m.get("name") for m in self.monitors],
        }
