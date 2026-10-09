"""SubtitleStore: what each lane shows (FR-7…FR-10, ARCHITECTURE §5, OVERLAY §3–4).

Source of truth for subtitles and lane visibility/placement; the overlay only draws.

- current utterance = everything said since the last pause, translated as it grows;
- when the next utterance starts, the finished one moves to the dimmed "previous" line;
- ``fade_after_sec`` of silence after a final → ``clear`` (overlay fades out; 0 = never);
- translation results with an older revision, or partials after the final, are dropped;
  a late Claude refinement of the previous utterance updates the "previous" line;
- share mode (``ctl share-mode``) applies ``[share_mode]`` and restores the saved views;
- scope per lane: ``sentence`` (last sentence), ``utterance`` (since the last pause) or ``turn``
  (all utterances until the other side speaks or ``turn_gap_sec`` of silence);
- ``hide_all`` hides every overlay (both lanes and suggestions) without touching the views;
- the ``assist`` overlay shows reply suggestions to me only: hidden in share mode and by hide_all.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from callsubs.bus import AsrFinal, AsrPartial, MtResult
from callsubs.config import LANES, SCOPES, Config, Lane, LaneStyle, Scope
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


_SENT_END = re.compile(r"[.?!…。？！]+[\"'»”)\]]*(?=\s|$)")


def last_sentence(text: str) -> tuple[str, int]:
    """(last sentence, its start offset): the unfinished tail if there is one, else the last
    complete sentence."""
    ends = [m.end() for m in _SENT_END.finditer(text)]
    if not ends:
        return text, 0
    unfinished = ends[-1] < len(text.rstrip())  # words after the last terminator
    previous_end = ends[-2] if len(ends) > 1 else 0
    start = ends[-1] if unfinished else previous_end
    while start < len(text) and text[start].isspace():
        start += 1
    return text[start:], start


@dataclass(slots=True)
class Turn:
    """Finished utterances of the current turn of a lane (scope ``turn``)."""

    dst: list[str]
    src: list[str]
    broken: bool = False  # the other lane spoke: the next utterance starts a new turn
    gen: int = 0
    refined: tuple[int, str] | None = None  # whole-turn re-translation of the first N utterances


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
        self.scope: dict[Lane, Scope] = {ln: cfg.overlay.lane(ln).scope for ln in LANES}
        self._turn_gen = 0
        self.turn: dict[Lane, Turn] = {ln: self._new_turn() for ln in LANES}
        self.hidden_all = False
        self.assist_on = cfg.assist.enabled
        self.assist_text: str | None = None
        self.assist_at = 0.0

    def _new_turn(self) -> Turn:
        self._turn_gen += 1
        return Turn([], [], gen=self._turn_gen)

    # ------------------------------------------------------------------ whole-turn refinement

    def turn_job(self, ln: Lane) -> tuple[int, int, str] | None:
        """(turn gen, utterances covered, joined source) when a turn of ≥ 2 finished utterances can be
        re-translated as one coherent text; None otherwise."""
        cur = self.cur[ln]
        if self.scope[ln] != "turn" or cur is None or not cur.final:
            return None
        t = self.turn[ln]
        if not t.dst:
            return None
        src = " ".join(x for x in [*t.src, cur.src] if x)
        return (t.gen, len(t.dst) + 1, src) if src else None

    def apply_turn_refined(self, ln: Lane, gen: int, count: int, text: str) -> bool:
        t = self.turn[ln]
        if t.gen != gen or not text.strip():
            return False  # the turn has ended meanwhile
        t.refined = (count, text.strip())
        self._emit(ln)
        return True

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
            "lanes": {**{ln: style_dict(self.cfg.overlay.lane(ln)) for ln in LANES},
                      "assist": style_dict(self.cfg.overlay.assist)},
        }]
        for ln in LANES:
            msgs.append(self._placement(ln))
            msgs.append({"t": "visibility", "lane": ln, "visible": self._effective(ln)})
            if self.cur[ln] is not None:
                msgs.append(self._sub(ln))
        a = self.cfg.overlay.assist
        msgs.append({"t": "placement", "lane": "assist", "monitor": a.monitor, "anchor": a.anchor,
                     "margin_pct": a.margin_pct})
        msgs.append({"t": "visibility", "lane": "assist", "visible": self._assist_visible()})
        if self.assist_text:
            msgs.append(self._assist_msg())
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
        other: Lane = "outgoing" if ln == "incoming" else "incoming"
        self.turn[other].broken = True  # this lane speaks now: the other side's turn is over
        t = self.turn[ln]
        gap = cur is not None and self.clock() - cur.final_at > self.cfg.overlay.lane(ln).turn_gap_sec
        new_turn = t.broken or gap or cur is None
        if new_turn:
            self.turn[ln] = self._new_turn()
        if cur is not None:
            if self.scope[ln] == "turn" and not new_turn and (cur.dst or cur.src):
                t.dst.append(cur.dst or cur.src)
                t.src.append(cur.src)
                self.prev[ln] = None
            elif self.scope[ln] == "turn":
                # the finished turn stays visible as the dimmed "previous" line: context is not lost
                whole = self._turn_text(t, cur)
                keep = self.cfg.overlay.lane(ln).show_previous and whole
                self.prev[ln] = (cur.id, whole) if keep else None
            else:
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
            if fade > 0 and cur is not None and cur.asr_final and now - cur.final_at >= fade:
                self.cur[ln] = None
                self.prev[ln] = None
                self.turn[ln] = self._new_turn()
                self.send({"t": "clear", "lane": ln})
        if self.assist_text and now - self.assist_at >= self.cfg.assist.show_sec:
            self.clear_assist()

    def clear_all(self) -> None:
        for ln in LANES:
            if self.cur[ln] is not None or self.prev[ln] is not None:
                self.cur[ln] = None
                self.prev[ln] = None
                self.turn[ln] = self._new_turn()
                self.send({"t": "clear", "lane": ln})
        self.clear_assist()

    @staticmethod
    def _turn_text(t: Turn, cur: Shown) -> str:
        parts = [*t.dst, cur.dst or cur.src]
        start, lead = 0, ""
        if t.refined is not None and t.refined[0] <= len(parts):
            start, lead = t.refined  # coherent re-translation replaces the piecewise one
        return " ".join(([lead] if lead else []) + [p for p in parts[start:] if p])

    def _sub(self, ln: Lane) -> Message:
        cur = self.cur[ln]
        assert cur is not None
        prev = self.prev[ln]
        text, src, unstable = cur.dst, cur.src, cur.unstable_from
        style = self.cfg.overlay.lane(ln)
        max_lines = style.max_lines
        scope = self.scope[ln]
        if scope == "turn":
            t = self.turn[ln]
            text = self._turn_text(t, Shown(cur.id, dst=cur.dst))
            refined_all = t.refined is not None and t.refined[0] > len(t.dst)
            if unstable is not None:
                unstable = None if refined_all or not cur.dst else unstable + len(text) - len(cur.dst)
            src = " ".join([*(x for x in t.src if x), cur.src]).strip()
            max_lines = style.turn_max_lines
        elif scope == "sentence":
            text, start = last_sentence(text)
            if unstable is not None:
                unstable = max(0, unstable - start)
            src, _ = last_sentence(src)
        if src == text:
            src = ""  # no translation (translator "none" or same language): don't repeat the line
        return {
            "t": "sub", "lane": ln, "id": cur.id, "rev": cur.rev, "text": text, "src": src,
            "final": cur.final, "unstable_from": unstable, "untranslated": cur.untranslated,
            "prev": prev[1] if prev else None, "label": self.labels[ln], "max_lines": max_lines,
        }

    def _emit(self, ln: Lane) -> None:
        if self.cur[ln] is not None:
            self.send(self._sub(ln))

    # ------------------------------------------------------------------ visibility / placement

    def _placement(self, ln: Lane) -> Message:
        v = self.views[ln]
        return {"t": "placement", "lane": ln, "monitor": v.monitor, "anchor": v.anchor, "margin_pct": v.margin_pct}

    def _effective(self, ln: Lane) -> bool:
        return self.views[ln].visible and not self.hidden_all

    def _assist_visible(self) -> bool:
        return self.assist_on and not self.hidden_all and not self.share_active

    def set_visible(self, ln: Lane, visible: bool) -> None:
        if not self.cfg.lane_enabled(ln):
            visible = False
        self.views[ln].visible = visible
        self.send({"t": "visibility", "lane": ln, "visible": self._effective(ln)})

    def hide_all(self, state: str = "toggle") -> bool:
        """Hide every overlay (screen sharing, screenshots, recordings) and restore it later."""
        self.hidden_all = (not self.hidden_all) if state == "toggle" else state == "on"
        for ln in LANES:
            self.send({"t": "visibility", "lane": ln, "visible": self._effective(ln)})
        self.send({"t": "visibility", "lane": "assist", "visible": self._assist_visible()})
        return self.hidden_all

    def set_scope(self, lanes: list[Lane], scope: str) -> dict[str, str]:
        for ln in lanes:
            cur = self.scope[ln]
            new = SCOPES[(SCOPES.index(cur) + 1) % len(SCOPES)] if scope == "next" else scope
            if new not in SCOPES:
                raise ValueError(f"scope must be one of {', '.join(SCOPES)} or next")
            self.scope[ln] = new
            self._emit(ln)
        return {ln: self.scope[ln] for ln in lanes}

    # ------------------------------------------------------------------ reply suggestions (assist)

    def _assist_msg(self) -> Message:
        return {"t": "sub", "lane": "assist", "id": 0, "rev": 0, "text": self.assist_text or "", "src": "",
                "final": True, "unstable_from": None, "untranslated": False, "prev": None,
                "label": "подсказка" if self.cfg.session.mine == "ru" else "suggestion",
                "max_lines": self.cfg.overlay.assist.max_lines}

    def show_assist(self, text: str) -> None:
        self.assist_text = text
        self.assist_at = self.clock()
        if self.assist_on:
            self.send(self._assist_msg())

    def clear_assist(self) -> None:
        if self.assist_text:
            self.assist_text = None
            self.send({"t": "clear", "lane": "assist"})

    def set_assist(self, state: str = "toggle") -> bool:
        self.assist_on = (not self.assist_on) if state == "toggle" else state == "on"
        self.send({"t": "visibility", "lane": "assist", "visible": self._assist_visible()})
        return self.assist_on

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
                self.send({"t": "visibility", "lane": ln, "visible": self._effective(ln)})
        self.send({"t": "visibility", "lane": "assist", "visible": self._assist_visible()})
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
            "hidden_all": self.hidden_all,
            "scope": dict(self.scope),
            "assist": self.assist_on,
            "paused": self.paused,
            "status": {"state": self.status[0], "msg": self.status[1]},
            "monitors": [m.get("name") for m in self.monitors],
        }
