"""SubtitleStore: what each lane shows (FR-7…FR-10, ARCHITECTURE §5, OVERLAY §3–4, DL-42).

Source of truth for subtitles and lane visibility/placement; the overlay only draws.

Model: per lane, the open utterance (``cur``, translated as it grows) and the history of finished
ones (``Piece``: source, fast translation, careful translation once the refine pass is done).
What a lane shows is a window over that history (``scope``):

- ``line`` — one live line: the tail of the speech flow, constantly updated;
- ``sentence`` — the last (or unfinished) sentence;
- ``utterance`` — everything since the last pause; the finished one above it dimmed;
- ``turn`` — every utterance until the other side speaks or ``turn_gap_sec`` of silence;
- ``all`` — everything since the start (or since the last clear); the overlay keeps the last lines.

Text the careful pass has re-translated is marked with ``refined`` char ranges so the overlay
can draw it in ``refined_color``. ``fade_after_sec`` of silence → ``clear`` (0 = never).
Translation results with an older revision, or partials after the final, are dropped; a late final
of an already finished utterance (hybrid: Claude) updates it in the history.
Share mode, hide-all and reply suggestions (``assist``) are handled here as well.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from callsubs.bus import AsrFinal, AsrPartial, MtResult
from callsubs.config import LANES, SCOPES, Config, Lane, LaneStyle, Scope
from callsubs.i18n import Tr, ui_lang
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
    rise: float | None = None  # pitch at the end of the phrase, semitones (questions, DL-68)
    speaker: int | None = None  # voice number in this lane (DL-69)
    rewrite_at: float = -1e9  # when a partial last changed words already shown (DL-83)
    src_rewrite_at: float = -1e9
    turns: list[tuple[float, int]] = field(default_factory=list)  # another speaker from this share of time on


@dataclass(slots=True)
class LaneView:
    visible: bool
    monitor: str
    anchor: str
    margin_pct: float
    position: str = "anchor"
    x_pct: float = 50.0
    y_pct: float = 90.0

    @classmethod
    def of(cls, st: LaneStyle, visible: bool) -> LaneView:
        return cls(visible, st.monitor, st.anchor, st.margin_pct, st.position, st.x_pct, st.y_pct)

    def placement(self) -> dict[str, Any]:
        return {"monitor": self.monitor, "anchor": self.anchor, "margin_pct": self.margin_pct,
                "position": self.position, "x_pct": self.x_pct, "y_pct": self.y_pct}


def style_dict(style: LaneStyle) -> dict[str, Any]:
    return style.model_dump()


_SENT_END = re.compile(r"[.?!…。？！]+[\"'»”)\]]*(?=\s|$)")


def _ends_sentence(text: str) -> bool:
    return bool(_SENT_END.search(text.rstrip()[-4:] + " ")) if text.strip() else False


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
class Piece:
    """A finished utterance in the lane history."""

    id: int
    src: str
    dst: str  # fast translation (the source itself without a translator)
    untranslated: bool = False
    refined: str | None = None  # careful translation; "" = merged into the refined text of a previous piece
    refine_done: bool = False  # the careful pass has handled it (refined, merged, failed or skipped)
    at: float = 0.0  # when it became final (store clock)
    ver: int = 0  # store version of the last change (control panel history sync)
    rise: float | None = None
    speaker: int | None = None
    turns: list[tuple[float, int]] = field(default_factory=list)  # (share of time, speaker), DL-74
    questions: list[tuple[int, int]] = field(default_factory=list)  # char ranges in ``shown``
    asked: bool = False  # on_question already announced it (DL-80)

    @property
    def shown(self) -> str:
        return self.refined if self.refined is not None else (self.dst or self.src)


@dataclass(slots=True)
class RefineJob:
    lane: Lane
    ids: list[int]
    src: str
    fast: str
    context: list[tuple[str, str]]


def _merged_turns(pieces: list[Piece]) -> list[tuple[float, int]]:
    """Speaker changes of pieces joined into one careful block, as shares of the block's original text."""
    total = sum(len(p.src) + 1 for p in pieces) or 1
    out: list[tuple[float, int]] = []
    pos, prev = 0, pieces[0].speaker
    for p in pieces:
        share = (len(p.src) + 1) / total
        if pos and p.speaker is not None and p.speaker != prev:
            out.append((pos / total, p.speaker))
        out += [(pos / total + f * share, s) for f, s in p.turns]
        prev = p.turns[-1][1] if p.turns else (p.speaker if p.speaker is not None else prev)
        pos += len(p.src) + 1
    return out


HIST_MAX = 2000
REWRITE_HOLD_SEC = 0.6  # live words already shown are rewritten at most this often (DL-83)
REFINE_SCOPES: tuple[Scope, ...] = ("utterance", "turn", "all")  # scopes that show finished text


class SubtitleStore:
    def __init__(self, cfg: Config, send: Send, clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.send = send
        self.clock = clock
        self.cur: dict[Lane, Shown | None] = {ln: None for ln in LANES}
        self.hist: dict[Lane, list[Piece]] = {ln: [] for ln in LANES}
        self.dropped: dict[Lane, int] = {ln: 0 for ln in LANES}  # pieces trimmed from the front
        self.last_speaker: dict[Lane, int] = {}
        self.speaker_names: dict[Lane, dict[int, str]] = {ln: {} for ln in LANES}  # this session only
        # absolute piece numbers (dropped + index)
        self.view_start: dict[Lane, int] = {ln: 0 for ln in LANES}  # after a clear
        self.turn_start: dict[Lane, int] = {ln: 0 for ln in LANES}
        self.prev_turn_start: dict[Lane, int] = {ln: 0 for ln in LANES}
        self.turn_broken: dict[Lane, bool] = {ln: False for ln in LANES}
        self.last_final_at: dict[Lane, float | None] = {ln: None for ln in LANES}
        self.ver = 0
        self.views: dict[Lane, LaneView] = {}
        for ln in LANES:
            st = cfg.overlay.lane(ln)
            self.views[ln] = LaneView.of(st, st.visible and cfg.lane_enabled(ln))
        self.saved_views: dict[Lane, LaneView] | None = None
        self.monitors: list[dict[str, Any]] = []
        self.status: tuple[str, str] = ("ok", "")
        self.paused = False
        self.labels = {ln: self._label(ln) for ln in LANES}
        self.scope: dict[Lane, Scope] = {ln: cfg.overlay.lane(ln).scope for ln in LANES}
        self.hidden_all = False
        self.assist_on = cfg.assist.enabled
        self.assist_text: str | None = None
        self.assist_at = 0.0
        self.on_finished: Callable[[Lane], None] | None = None  # a piece entered the history
        self.on_question: Callable[[Lane, int, str], None] | None = None  # a phrase turned out a question
        self.refine_enabled = False  # set by the app when a careful translator is available
        self.refine_lanes: set[Lane] = set(LANES)
        self.notice_text: str | None = None  # start-up progress, drawn where the subtitles appear
        self.mirror_lanes: set[Lane] = set()  # lanes translating the same speech: no turn-taking between them
        self.preview_until: float | None = None
        self.move_mode = False  # overlays take the mouse and can be dragged (DL-47)
        self.hotkeys: dict[str, str] = {}  # macOS: global hotkeys registered by the overlay (DL-95)
        self.broadcast_lost = False  # the broadcast source window closed (the panel asks to choose again)
        self.placement_ver = 0  # bumped when a drag changed a saved position (the panel re-reads it)
        # conversation panel (DL-98): the overlay lanes are hidden while it is on (the views are kept,
        # so switching it off restores exactly what was there); lanes in chat_keep stay (Windows / macOS:
        # my translation shown in the shared picture on request)
        self.chat_mode = False
        self.chat_keep: set[str] = set()
        self.on_change: Callable[[Lane], None] | None = None  # the lane's text changed (conversation panel)
        self.on_removed: Callable[[Lane, int], None] | None = None  # an utterance was dropped (echo)

    def _label(self, lane: Lane) -> str | None:
        st = self.cfg.overlay.lane(lane)
        if not st.label:
            return None
        src, dst = self.cfg.lane_langs(lane)
        return f"{short_tag(dst)} ⟵ {short_tag(src)}"

    # ------------------------------------------------------------------ history helpers

    def _end(self, ln: Lane) -> int:
        return self.dropped[ln] + len(self.hist[ln])

    def _slice(self, ln: Lane, a: int, b: int | None = None) -> list[Piece]:
        off = self.dropped[ln]
        lo = max(0, a - off)
        hi = len(self.hist[ln]) if b is None else max(0, b - off)
        return self.hist[ln][lo:hi]

    def _find(self, ln: Lane, utt_id: int) -> Piece | None:
        for p in reversed(self.hist[ln][-20:]):
            if p.id == utt_id:
                return p
        return None

    def _bump(self, p: Piece) -> None:
        self.ver += 1
        p.ver = self.ver

    def _finish(self, ln: Lane, cur: Shown) -> None:
        """The open utterance becomes a history piece."""
        self.cur[ln] = None
        if not (cur.dst or cur.src):
            return
        p = Piece(cur.id, cur.src, cur.dst or cur.src, cur.untranslated, at=self.clock(), rise=cur.rise,
                  speaker=cur.speaker, turns=list(cur.turns))
        p.refine_done = cur.untranslated or not self.refine_enabled or ln not in self.refine_lanes
        self._fast_questions(ln, p)
        self._bump(p)
        h = self.hist[ln]
        h.append(p)
        if len(h) > HIST_MAX:
            cut = len(h) - HIST_MAX
            del h[:cut]
            self.dropped[ln] += cut
        self.last_final_at[ln] = p.at
        if self.on_finished is not None:
            self.on_finished(ln)

    # ------------------------------------------------------------------ snapshot for (re)connect

    def snapshot(self) -> list[Message]:
        msgs: list[Message] = [{
            "t": "hello", "v": 1, "font_family": self.cfg.overlay.font_family,
            "x11_bypass_wm": self.cfg.overlay.x11_bypass_wm, "ru": self.cfg.session.mine in ("ru", "uk", "be"),
            "lang": ui_lang(self.cfg.ui.language, self.cfg.session.mine),
            "lanes": {**{ln: style_dict(self.cfg.overlay.lane(ln)) for ln in LANES},
                      "assist": style_dict(self.cfg.overlay.assist), "notice": self._notice_style()},
            "broadcast": self.broadcast_config(),
            "hotkeys": self.hotkeys,  # macOS: the overlay registers them (DL-95)
        }]
        for ln in LANES:
            msgs.append(self._placement(ln))
            msgs.append({"t": "visibility", "lane": ln, "visible": self._effective(ln)})
            sub = self._sub(ln)
            if sub is not None:
                msgs.append(sub)
        msgs.append(self._assist_placement())
        msgs.append({"t": "visibility", "lane": "assist", "visible": self._assist_visible()})
        msgs.append({"t": "move_mode", "on": self.move_mode})
        if self.assist_text:
            msgs.append(self._assist_msg())
        if self.notice_text:
            msgs += self._notice_msgs()
        msgs.append({"t": "status", "state": self.status[0], "msg": self.status[1]})
        return msgs

    # ------------------------------------------------------------------ start-up notice

    def _notice_style(self) -> dict[str, Any]:
        inc = self.cfg.overlay.incoming
        return {**style_dict(inc), "font_px": max(12, round(inc.font_px * 0.6)), "color": "#E8E8E8",
                "background": "rgba(0,0,0,0.5)", "show_source": False, "show_previous": False,
                "max_lines": 2, "label": False}

    def _notice_visible(self) -> bool:
        return not self.hidden_all and not self.chat_mode \
            and not (self.share_active and self.cfg.share_mode.notice == "hide")

    def _notice_msgs(self) -> list[Message]:
        v = self.views["incoming"]
        return [{"t": "placement", "lane": "notice", **v.placement()},
                {"t": "visibility", "lane": "notice", "visible": self._notice_visible()},
                {"t": "sub", "lane": "notice", "id": 0, "rev": 0, "text": self.notice_text or "", "src": "",
                 "final": True, "unstable_from": None, "untranslated": False, "prev": None, "label": None,
                 "max_lines": 2, "refined": []}]

    def set_notice(self, text: str | None) -> None:
        self.notice_text = text
        if text:
            for m in self._notice_msgs():
                self.send(m)
        else:
            self.send({"t": "clear", "lane": "notice"})

    # ------------------------------------------------------------------ subtitle inputs

    def _is_new(self, ln: Lane, utt_id: int) -> bool:
        cur = self.cur[ln]
        return cur is None or cur.id != utt_id

    def _known(self, ln: Lane, utt_id: int) -> bool:
        h = self.hist[ln]
        return bool(h) and utt_id <= h[-1].id

    def on_asr(self, ev: AsrPartial | AsrFinal) -> None:
        ln = ev.lane
        if isinstance(ev, AsrFinal) and not ev.text and self._is_new(ln, ev.utt_id):
            return  # noise: nothing was shown for it, keep the screen as is
        if self._is_new(ln, ev.utt_id) and self._known(ln, ev.utt_id):
            return  # late ASR event of an utterance that is already finished
        cur = self._ensure(ln, ev.utt_id)
        if cur is None:
            return
        if isinstance(ev, AsrPartial) and not self._steady(ln, cur.src, ev.text, cur, "src_rewrite_at"):
            return  # a rewrite too soon after the last one: keep the words being read (DL-83)
        cur.src = ev.text
        if isinstance(ev, AsrFinal):
            cur.asr_final = True
            cur.final_at = self.clock()
            if not ev.text and not cur.dst:
                self.cur[ln] = None  # nothing was said (noise): keep the previous state
                self._emit(ln)
                return
        self._emit(ln)

    def on_mt(self, r: MtResult) -> None:
        ln = r.lane
        cur = self.cur[ln]
        if self._is_new(ln, r.utt_id) and self._known(ln, r.utt_id):
            # late final of a finished utterance (hybrid: Claude after local)
            p = self._find(ln, r.utt_id)
            if r.final and p is not None and r.text and p.refined is None:
                p.dst, p.untranslated = r.text, r.untranslated
                self._fast_questions(ln, p)
                self._bump(p)
                self._emit(ln)
            return
        if cur is not None and r.utt_id < cur.id:
            return
        if r.final and not r.text and self._is_new(ln, r.utt_id):
            return
        cur = self._ensure(ln, r.utt_id)
        if cur is None or r.revision < cur.rev or (cur.final and not r.final):
            return
        if not r.final and not self._steady(ln, cur.dst, r.text, cur, "rewrite_at"):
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
            self._finish(ln, cur)
        self._emit(ln)

    def _steady(self, ln: Lane, old: str, new: str, cur: Shown, attr: str) -> bool:
        """Steady live text (DL-83): a partial that only adds words shows at once; one that changes words
        already on screen waits until REWRITE_HOLD_SEC passed since the last such change (the tail of
        live translation is rewritten several times a second — readable only if it settles). Finals
        always show."""
        if not self.cfg.overlay.lane(ln).stable:
            return True
        ow, nw = old.split(), new.split()
        if len(nw) >= len(ow) and nw[:max(0, len(ow) - 1)] == ow[:max(0, len(ow) - 1)]:
            return True  # more words (the last one may still be growing)
        now = self.clock()
        if now - getattr(cur, attr) < REWRITE_HOLD_SEC:
            return False
        setattr(cur, attr, now)
        return True

    def discard(self, lane: Lane, utt_id: int) -> None:
        """Bleed filter: drop an utterance that was the other side's voice."""
        cur = self.cur[lane]
        if cur is not None and cur.id == utt_id:
            self.cur[lane] = None
        else:
            p = self._find(lane, utt_id)
            if p is None:
                return
            self.hist[lane].remove(p)
            self.ver += 1
        if self.on_removed is not None:
            self.on_removed(lane, utt_id)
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
        if not self.mirror_lanes:
            self.turn_broken[other] = True  # this lane speaks now: the other side's turn is over
        if cur is not None:
            self._finish(ln, cur)  # its translation final may still arrive (then it updates the piece)
        last = self.last_final_at[ln]
        gap = last is not None and self.clock() - last > self.cfg.overlay.lane(ln).turn_gap_sec
        if self.turn_broken[ln] or gap:
            self.prev_turn_start[ln] = self.turn_start[ln]
            self.turn_start[ln] = self._end(ln)
            self.turn_broken[ln] = False
        new = Shown(utt_id)
        self.cur[ln] = new
        return new

    def tick(self) -> None:
        """Fade lanes that have been silent for ``fade_after_sec`` after a final (0 = never)."""
        now = self.clock()
        fade = self.cfg.segment.fade_after_sec
        for ln in LANES:
            last = self.last_final_at[ln]
            if fade > 0 and self.cur[ln] is None and last is not None and now - last >= fade \
                    and self.view_start[ln] < self._end(ln):
                self._clear(ln)
        if self.assist_text and now - self.assist_at >= self.cfg.assist.show_sec:
            self.clear_assist()
        if self.preview_until is not None and now >= self.preview_until:
            self.preview_until = None
            for ln in LANES:
                self.send({"t": "visibility", "lane": ln, "visible": self._effective(ln)})
                self._emit(ln)

    def _clear(self, ln: Lane) -> None:
        self.cur[ln] = None
        end = self._end(ln)
        self.view_start[ln] = self.turn_start[ln] = self.prev_turn_start[ln] = end
        self.send({"t": "clear", "lane": ln})

    def clear_all(self) -> None:
        for ln in LANES:
            if self.cur[ln] is not None or self.view_start[ln] < self._end(ln):
                self._clear(ln)
        self.clear_assist()

    # ------------------------------------------------------------------ careful second pass (DL-42)

    def refine_job(self, ln: Lane) -> RefineJob | None:
        """The oldest block of finished, settled pieces the careful pass has not handled yet."""
        rc = self.cfg.mt.refine
        if self.scope[ln] not in REFINE_SCOPES or ln not in self.refine_lanes:
            return None
        h = self.hist[ln]
        i = next((k for k, p in enumerate(h) if not p.refine_done), None)
        if i is None:
            return None
        now = self.clock()
        speaking = self.cur[ln] is not None
        block: list[Piece] = []
        chars = 0
        waiting = False  # the block stopped mid-sentence before a piece that is not ready yet
        full = False
        for k in range(i, len(h)):
            p = h[k]
            if k == len(h) - 1 and not speaking and now - p.at < rc.settle_sec:
                waiting = True  # the newest piece is fresh: the speaker may go on with the same sentence
                break
            if block and chars + len(p.src) > rc.max_chars:
                full = True
                break
            block.append(p)
            chars += len(p.src) + 1
            if _ends_sentence(p.src):
                break
        else:
            waiting = speaking or now - h[-1].at < 3 * rc.settle_sec
        if not block or (waiting and not full and not _ends_sentence(block[-1].src)):
            return None  # mid-sentence: the next utterance probably finishes it
        ctx: list[tuple[str, str]] = []
        for p in reversed(h[:i]):
            if len(ctx) >= rc.context_blocks:
                break
            if p.refined:
                ctx.append((p.src, p.refined))
        ctx.reverse()
        return RefineJob(ln, [p.id for p in block], " ".join(p.src for p in block if p.src),
                         " ".join(p.dst for p in block if p.dst), ctx)

    def set_rise(self, ln: Lane, utt: int, rise: float | None) -> None:
        """The intonation of a finished phrase (measured in the background)."""
        cur = self.cur[ln]
        if cur is not None and cur.id == utt:
            cur.rise = rise
            return
        p = self._find(ln, utt)
        if p is not None:
            p.rise = rise
            if self._fast_questions(ln, p):
                self._bump(p)
                self._emit(ln)

    def _fast_questions(self, ln: Lane, p: Piece) -> bool:
        """Questions on the instant translation of a finished phrase (DL-70): the right sign and the colour
        right away, from the words and — once measured — the voice; the careful pass redoes it on its text."""
        if not (self.cfg.mt.refine.questions and self.cfg.mt.refine.questions_fast) or p.refined is not None \
                or not p.dst:
            return False
        text, ranges = self._mark_questions(ln, [p], p.dst)
        if text == p.dst and ranges == p.questions:
            return False
        if p.untranslated or p.dst == p.src:
            p.src = text
        p.dst, p.questions = text, ranges
        self._announce_question(ln, p)
        return True

    def _announce_question(self, ln: Lane, p: Piece) -> None:
        if p.questions and not p.asked:
            p.asked = True
            if self.on_question is not None:
                self.on_question(ln, p.id, p.src)

    def speaker_of(self, ln: Lane, utt: int, pos: float = 0.0) -> int | None:
        """Who said ``utt`` (at ``pos``, a share of its text: another person may take over, DL-74);
        not measured yet (still speaking) → whoever spoke last in this lane."""
        cur = self.cur[ln]
        p: Piece | Shown | None = cur if cur is not None and cur.id == utt else self._find(ln, utt)
        if p is not None and p.speaker is not None:
            if not p.turns:
                return p.speaker
            from callsubs.speakers import split_by_turns

            text = (p.refined or p.dst or p.src) if isinstance(p, Piece) else (p.dst or p.src)
            at = pos * len(text)
            who = p.speaker
            for off, _chunk, spk in split_by_turns(text, p.turns, p.speaker):  # the same cuts as on screen
                if off <= at + 1 and spk is not None:
                    who = spk
            return who
        return self.last_speaker.get(ln)

    def set_speaker(self, ln: Lane, utt: int, speaker: int | None,
                    turns: list[tuple[float, int]] | None = None) -> None:
        """Which voice said a finished phrase (measured in the background); ``turns`` — where another
        person took over inside it (share of the phrase's time, voice), DL-74."""
        turns = list(turns or [])
        last = turns[-1][1] if turns else speaker
        if last is not None:
            self.last_speaker[ln] = last
        cur = self.cur[ln]
        if cur is not None and cur.id == utt:
            cur.speaker, cur.turns = speaker, turns
        else:
            p = self._find(ln, utt)
            if p is None or (p.speaker == speaker and p.turns == turns):
                return
            p.speaker, p.turns = speaker, turns
            self._bump(p)
        self._emit(ln)

    def name_speaker(self, ln: Lane, speaker: int, name: str) -> str:
        """"Voice 2" → "Anna" (empty: back to the number). Names live for the session, as the numbers do."""
        name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()[:40]
        names = self.speaker_names[ln]
        if name:
            names[speaker] = name
        else:
            names.pop(speaker, None)
        for p in self.hist[ln]:
            if p.speaker == speaker:
                self._bump(p)  # the panel re-reads them
        self._emit(ln)
        return name

    def _speaker_colour(self, speaker: int) -> str:
        pal = self.cfg.speakers.palette or ["#FFFFFF"]
        return pal[(speaker - 1) % len(pal)]

    def _mark_questions(self, ln: Lane, pieces: list[Piece], text: str) -> tuple[str, list[tuple[int, int]]]:
        """Per source sentence: question or not (words, "?", the voice); the refined text gets the right
        sign and the ranges of its questions (DL-68)."""
        from callsubs import questions as q

        lang = self.cfg.lane_langs(ln)[0]
        flags: list[bool] = []
        strip: list[bool] = []  # the recogniser's "?" on what is clearly a statement
        for p in pieces:
            sents = q.split_sentences(p.src)
            fixed = []
            for i, sent in enumerate(sents):
                rise = p.rise if i == len(sents) - 1 else None
                ask = q.is_question(sent, lang, rise)
                flags.append(ask)
                plain = q.text_score(q.as_statement(sent), lang) == 0 and rise is not None and rise <= -2
                strip.append(plain and not ask)
                fixed.append(q.as_question(sent) if ask else (q.as_statement(sent) if plain else sent))
            if fixed:
                p.src = " ".join(fixed)
        out = q.split_sentences(text)
        if not out:
            return text, []
        if len(out) == len(flags):
            pairs = list(zip(range(len(out)), flags, strip, strict=True))
        else:  # the translator merged/split sentences: only the last one is mapped for sure
            pairs = [(len(out) - 1, flags[-1] if flags else False, strip[-1] if strip else False)]
        for i, ask, plain in pairs:
            out[i] = q.as_question(out[i]) if ask else (q.as_statement(out[i]) if plain else out[i])
        joined = ""
        ranges: list[tuple[int, int]] = []
        for sent in out:
            if joined:
                joined += " "
            start = len(joined)
            joined += sent
            if sent.rstrip("»\"')]").endswith("?"):
                ranges.append((start, len(joined)))
        return joined, ranges

    def apply_refined(self, ln: Lane, ids: list[int], text: str | None) -> bool:
        """Careful translation of the pieces ``ids`` (None/empty = failed: keep the fast text)."""
        h = self.hist[ln]
        by_id = {p.id: p for p in h[-200:]}
        pieces = [by_id[i] for i in ids if i in by_id]
        if len(pieces) != len(ids):
            return False  # trimmed meanwhile
        # the merged block was joined from several pieces: src of the first piece keeps them all
        if text and text.strip():
            refined = text.strip()
            qranges: list[tuple[int, int]] = []
            if self.cfg.mt.refine.questions:
                refined, qranges = self._mark_questions(ln, pieces, refined)
            pieces[0].refined = refined
            pieces[0].questions = qranges
            self._announce_question(ln, pieces[0])
            if len(pieces) > 1:
                pieces[0].turns = _merged_turns(pieces)
                pieces[0].src = " ".join(p.src for p in pieces if p.src)
            for p in pieces[1:]:
                p.refined = ""
                p.src = ""
        for p in pieces:
            p.refine_done = True
            self._bump(p)
        self._emit(ln)
        return True

    # ------------------------------------------------------------------ rendering

    def _window(self, ln: Lane) -> tuple[list[Piece], list[Piece] | None, int]:
        """(pieces shown before the open utterance, previous block for the dimmed line, max_lines)."""
        style = self.cfg.overlay.lane(ln)
        scope = self.scope[ln]
        end = self._end(ln)
        vs = self.view_start[ln]
        if scope == "all":
            return self._slice(ln, max(vs, end - 60)), None, style.turn_max_lines
        if scope == "turn":
            ts = max(vs, self.turn_start[ln])
            prev = self._slice(ln, max(vs, self.prev_turn_start[ln]), ts) if style.show_previous else None
            return self._slice(ln, ts), prev or None, style.turn_max_lines
        if scope == "line":
            return self._slice(ln, max(vs, end - 3)), None, 1
        # utterance / sentence: the open utterance, or the last finished one while silent
        last = self._slice(ln, max(vs, end - 1))
        shown = [] if self.cur[ln] is not None else last
        before = self._slice(ln, max(vs, end - (1 if self.cur[ln] is not None else 2)), end - len(shown))
        prev = before if style.show_previous and scope == "utterance" else None
        return shown, prev or None, style.max_lines

    def _sub(self, ln: Lane) -> Message | None:
        cur = self.cur[ln]
        pieces, prev, max_lines = self._window(ln)
        if cur is None and not pieces:
            return None
        parts: list[tuple[str, str]] = []  # (text, kind)
        qparts: dict[int, list[tuple[int, int]]] = {}  # part index → question ranges inside it
        who: dict[int, int] = {}  # part index → speaker
        sp = self.cfg.speakers
        show_speakers = sp.enabled and getattr(sp, ln)
        last_speaker: int | None = None

        def add(t: str, kind: str, speaker: int | None, asks: list[tuple[int, int]] | None = None,
                turns: list[tuple[float, int]] | None = None) -> None:
            if show_speakers and turns:
                from callsubs.speakers import split_by_turns

                for o, chunk, spk in split_by_turns(t, turns, speaker):
                    sub = [(max(a, o) - o, min(b, o + len(chunk)) - o) for a, b in asks or [] if a < o + len(chunk)
                           and b > o]
                    add(chunk, kind, spk, sub)
                return
            put(t, kind, speaker, asks)

        def put(t: str, kind: str, speaker: int | None, asks: list[tuple[int, int]] | None) -> None:
            nonlocal last_speaker
            if show_speakers and speaker is not None:
                if sp.style == "tag" and speaker != last_speaker:
                    who[len(parts)] = speaker
                    name = self.speaker_names[ln].get(speaker) if sp.show_names else None
                    parts.append((f"● {name}:" if name else "●", "tag"))
                if sp.style == "text":
                    who[len(parts)] = speaker
                last_speaker = speaker
            if asks:
                qparts[len(parts)] = asks
            parts.append((t, kind))

        for p in pieces:
            t = p.shown
            if t:
                add(t, "refined" if p.refined else "fast", p.speaker, p.questions, p.turns)
        cur_text = cur.dst if cur is not None else ""
        if cur_text and cur is not None:
            add(cur_text, "cur", cur.speaker, None, cur.turns)
        text, unstable = "", None
        refined: list[list[int]] = []
        questions: list[list[int]] = []
        spans: list[list[Any]] = []  # [start, end, colour]: speakers (DL-69)
        for idx, (t, kind) in enumerate(parts):
            if text:
                text += " "
            a = len(text)
            text += t
            questions += [[a + qa, a + qb] for qa, qb in qparts.get(idx, [])]
            if idx in who:
                spans.append([a, len(text), self._speaker_colour(who[idx])])
            if kind == "refined":
                if refined and refined[-1][1] == a - 1:
                    refined[-1][1] = len(text)  # contiguous with the previous range
                else:
                    refined.append([a, len(text)])
            elif kind == "cur" and cur is not None and cur.unstable_from is not None:
                unstable = a + cur.unstable_from
        srcs = [p.src for p in pieces if p.src] + ([cur.src] if cur is not None and cur.src else [])
        src = " ".join(srcs)
        scope = self.scope[ln]
        if scope == "sentence":
            text, start = last_sentence(text)
            refined = [[max(0, a - start), b - start] for a, b in refined if b > start]
            questions = [[max(0, a - start), b - start] for a, b in questions if b > start]
            spans = [[max(0, a - start), b - start, c] for a, b, c in spans if b > start]
            if unstable is not None:
                unstable = max(0, unstable - start)
        src = self._source_window(ln, srcs, src, cur)
        if src == text:
            src = ""  # no translation (translator "none" or same language): don't repeat the line
        untranslated = bool(cur.untranslated) if cur is not None else bool(pieces and pieces[-1].untranslated)
        if len(pieces) + (cur is not None) > 1:
            untranslated = False  # several pieces: untranslated ones simply show their source text
        prev_text = " ".join(p.shown for p in prev if p.shown) if prev else None
        last_id = cur.id if cur is not None else pieces[-1].id
        return {
            "t": "sub", "lane": ln, "id": last_id, "rev": cur.rev if cur is not None else 0, "text": text,
            "src": src, "final": cur is None, "unstable_from": unstable, "untranslated": untranslated,
            "prev": prev_text or None, "label": self.labels[ln], "max_lines": max_lines,
            "refined": refined, "scope": scope, "questions": questions, "spans": spans,
            "first": pieces[0].id if pieces else (cur.id if cur is not None else None),
        }

    def _source_window(self, ln: Lane, srcs: list[str], joined: str, cur: Shown | None) -> str:
        """How much of the original is shown, independent of the translation (DL-61)."""
        how = self.cfg.overlay.lane(ln).source_scope
        if how == "same" or not srcs:
            return joined
        latest = cur.src if cur is not None and cur.src else srcs[-1]
        return latest if how == "utterance" else last_sentence(latest)[0]

    def _emit(self, ln: Lane) -> None:
        if self.on_change is not None:
            self.on_change(ln)
        sub = self._sub(ln)
        if sub is not None:
            self.send(sub)
        elif self.cur[ln] is None:
            self.send({"t": "clear", "lane": ln})

    # ------------------------------------------------------------------ live settings

    def restyle(self) -> None:
        """The overlay settings changed (control panel): resend styles, placement and subtitles."""
        self.broadcast_lost = False
        for ln in LANES:
            st = self.cfg.overlay.lane(ln)
            self.scope[ln] = st.scope
            self.labels[ln] = self._label(ln)
            if not self.share_active:
                self.views[ln] = LaneView.of(st, st.visible and self.cfg.lane_enabled(ln))
        for m in self.snapshot():
            if m["t"] != "status":
                self.send(m)
        for ln in LANES:
            if self._sub(ln) is None:
                self.send({"t": "clear", "lane": ln})

    def preview(self, lane: str = "incoming") -> None:
        """Sample subtitles to judge the look (control panel "Show example")."""
        ln: Lane = "outgoing" if lane == "outgoing" else "incoming"
        t = Tr(ui_lang(self.cfg.ui.language, self.cfg.session.mine))
        done = t("This is how refined text looks.")
        fast = t("And this is fast text, it may still change")
        text = f"{done} {fast}"
        self.preview_until = self.clock() + 6.0
        self.send({"t": "visibility", "lane": ln, "visible": not self.hidden_all})
        self.send({"t": "sub", "lane": ln, "id": 0, "rev": 0, "text": text, "src": t("Original speech is shown here"),
                   "final": False, "unstable_from": text.rindex(" ") + 1, "untranslated": False,
                   "prev": t("The previous sentence"), "label": self.labels[ln],
                   "max_lines": self.cfg.overlay.lane(ln).turn_max_lines, "refined": [[0, len(done)]]})

    # ------------------------------------------------------------------ history for the control panel

    def history(self, ln: Lane, since: int = 0) -> dict[str, Any]:
        """Pieces changed after version ``since`` (absolute numbers ``n``) and the open utterance."""
        off = self.dropped[ln]
        items = [{"n": off + k, "id": p.id, "src": p.src, "fast": p.dst, "refined": p.refined,
                  "done": p.refine_done, "untranslated": p.untranslated, "questions": p.questions,
                  "rise": None if p.rise is None else round(p.rise, 1), "speaker": p.speaker,
                  "turns": [[round(f, 3), s] for f, s in p.turns], "at": round(p.at, 3)}
                 for k, p in enumerate(self.hist[ln]) if p.ver > since]
        cur = self.cur[ln]
        return {"ver": self.ver, "items": items, "names": {str(k): v for k, v in self.speaker_names[ln].items()},
                "open": {"id": cur.id, "src": cur.src, "text": cur.dst} if cur is not None else None}

    # ------------------------------------------------------------------ visibility / placement

    def _placement(self, ln: Lane) -> Message:
        return {"t": "placement", "lane": ln, **self.views[ln].placement()}

    def _assist_placement(self) -> Message:
        return {"t": "placement", "lane": "assist", **LaneView.of(self.cfg.overlay.assist, True).placement()}

    def broadcast_config(self) -> dict[str, Any]:
        b = self.cfg.broadcast
        cfg = b.model_dump(exclude={"incoming", "outgoing"})
        cfg["lanes"] = {ln: style_dict(b.lane(ln)) for ln in LANES if self.cfg.lane_enabled(ln)}
        return cfg

    def set_broadcast(self, state: str = "toggle") -> bool:
        b = self.cfg.broadcast
        b.enabled = (not b.enabled) if state == "toggle" else state == "on"
        self.broadcast_lost = False
        self.send({"t": "broadcast", "config": self.broadcast_config()})
        return b.enabled

    def set_move_mode(self, state: str = "toggle") -> bool:
        self.move_mode = (not self.move_mode) if state == "toggle" else state == "on"
        self.send({"t": "move_mode", "on": self.move_mode})
        return self.move_mode

    def moved(self, lane: str, monitor: str, x_pct: float, y_pct: float) -> bool:
        """A lane window was dragged: remember the free position (the app persists it)."""
        if lane == "assist":
            st = self.cfg.overlay.assist
        elif lane in LANES:
            st = self.cfg.overlay.lane(lane)
        else:
            return False
        st.position, st.x_pct, st.y_pct = "free", x_pct, y_pct
        if monitor:
            st.monitor = monitor
        if lane in LANES:
            v = self.views[lane]
            v.position, v.x_pct, v.y_pct, v.monitor = "free", x_pct, y_pct, st.monitor
            self.send(self._placement(lane))
            if lane == "incoming" and self.notice_text:
                self.send(self._notice_msgs()[0])
        else:
            self.send(self._assist_placement())
        self.placement_ver += 1
        return True

    def _effective(self, ln: Lane) -> bool:
        return self.views[ln].visible and not self.hidden_all and (not self.chat_mode or ln in self.chat_keep)

    def _assist_visible(self) -> bool:
        hide_in_share = self.share_active and self.cfg.share_mode.assist == "hide"
        return self.assist_on and self.cfg.overlay.assist.visible and not self.hidden_all and not hide_in_share \
            and (not self.chat_mode or "assist" in self.chat_keep)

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
        if self.notice_text:
            self.send({"t": "visibility", "lane": "notice", "visible": self._notice_visible()})
        return self.hidden_all

    def set_chat_mode(self, on: bool, keep: set[str] | None = None) -> None:
        """Conversation panel on/off: hide or restore the bottom subtitles, the suggestions and the
        start-up line; the pipeline is not touched."""
        self.chat_mode = on
        self.chat_keep = set(keep or ()) if on else set()
        for ln in LANES:
            self.send({"t": "visibility", "lane": ln, "visible": self._effective(ln)})
        self.send({"t": "visibility", "lane": "assist", "visible": self._assist_visible()})
        if self.notice_text:
            self.send({"t": "visibility", "lane": "notice", "visible": self._notice_visible()})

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
                "label": Tr(ui_lang(self.cfg.ui.language, self.cfg.session.mine))("suggestion"),
                "max_lines": self.cfg.overlay.assist.max_lines}

    def show_assist(self, text: str) -> None:
        if self.paused:
            return  # switched off: a suggestion that was still being generated is dropped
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
            "move_mode": self.move_mode,
            "broadcast": self.cfg.broadcast.enabled,
            "broadcast_lost": self.broadcast_lost,
            "placement_ver": self.placement_ver,
            "paused": self.paused,
            "chat": self.chat_mode,
            "status": {"state": self.status[0], "msg": self.status[1]},
            "monitors": [m.get("name") for m in self.monitors],
        }
