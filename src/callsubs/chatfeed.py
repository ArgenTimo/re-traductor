"""Conversation panel feed (DL-98): the subtitle store as messages for the chat window.

The chat window (``callsubs.chat``) is a separate process on its own socket (``chat.sock``, the same
JSON Lines framing as the overlay). It draws; this module only projects what the core already has:

- every utterance of the other side (``incoming``) — its translation into my language, the original,
  the voice (number, name, colour; DL-69/73), questions (DL-68) and whether the careful pass has
  rewritten it (DL-42);
- every utterance of mine (``outgoing``) — translated back into the language I read best (the
  self-check), plus what the other side gets (``sent``).

Messages carry a stable id (lane + utterance) and are re-sent whole whenever anything about them
changes, so the window updates them in place. ``order`` is fixed when an utterance is first seen: the
window never moves a message once placed. Only utterances after the panel was switched on are sent; the
text lives in the window's memory (nothing here is written to disk).

The other side's copy (role ``their``, DL-99) is a second feed on ``chat-their.sock`` for a second
window in their language: their own speech (``incoming``, translated into their language by a check of
its own) on the right as "Me", mine (the ``outgoing`` lane's translation) on the left. Its ``lane`` in
the messages is from the window's point of view (``outgoing`` = the viewer).

core → chat::

    {"t":"chat_hello","v":1,"role":"me|their","lang":"ru","style":{…},"outgoing":true,
     "selfcheck":["auto","ru"],"capture":"excluded|heuristic","share":"off","shares":["off",…],
     "langs":{"mine":"ru","their":"es-ar","dialogue":"en","native":false}}
    {"t":"msg","id":"in:42","lane":"incoming","order":17,"at":1760870000.1,"end":1760870003.4|null,
     "state":"typing|final|refined","text":"…","src":"…","sent":null,"untranslated":false,
     "parts":[[0,2,"Anna","#06D6A0"],[31,1,null,"#FFD166"]],"questions":[[a,b]]}
    {"t":"msg_remove","id":"out:7"}
    {"t":"notice","text":"…"|null}       start-up progress (the bottom line is hidden in this mode)
    {"t":"chat_style","style":{…}}      {"t":"visibility","visible":false}   {"t":"quit"}
    {"t":"share","mode":"off|subtitles|mirror|theirs"}    what the other side is shown (session only)
    {"t":"follow","x":…,"y":…,"width":…,"height":…}      their copy: lie exactly under my window
    {"t":"raise"}                                         my window: above their copy again

chat → core::

    {"t":"chat_ready"}   {"t":"chat_closed"}   {"t":"chat_share","mode":"theirs"}
    {"t":"chat_moved","monitor":"eDP-1","x":…,"y":…,"width":…,"height":…}   saved
    {"t":"chat_geom","x":…,"y":…,"width":…,"height":…}                     live, for their copy
    {"t":"chat_setting","key":"font_px","value":18}     (also my_lang, their_lang, dialogue_lang, native)
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from callsubs.bus import AsrFinal, AsrPartial, MtResult
from callsubs.config import LANES, Config, Lane
from callsubs.mt import languages
from callsubs.overlay.protocol import Message
from callsubs.subtitles import Piece, RefineJob, Shown, SubtitleStore

Send = Callable[[Message], None]

SETTING_KEYS = ("font_px", "theme", "opacity", "density", "show_originals")
LANG_KEYS = ("my_lang", "their_lang", "dialogue_lang", "native")
# what the other side is shown (DL-99): nothing; my speech translated, as subtitles (DL-98); this window
# itself; a copy of it in their language
SHARES = ("off", "subtitles", "mirror", "theirs")
_PREFIX: dict[Lane, str] = {"incoming": "in", "outgoing": "out"}
_OTHER: dict[Lane, Lane] = {"incoming": "outgoing", "outgoing": "incoming"}


def msg_id(lane: Lane, utt: int) -> str:
    return f"{_PREFIX[lane]}:{utt}"


def same_language(text: str, src: str, dst: str) -> bool:
    """Nothing to translate for the self-check: I spoke the language I read. ``auto`` lanes: only the
    script can tell, and only Cyrillic vs. Latin is reliable enough (``questions.script_lang``)."""
    if src != "auto":
        return languages.same(src, dst)
    if dst.split("-")[0] not in ("ru", "en"):
        return False
    from callsubs.questions import script_lang

    return script_lang(text) == dst.split("-")[0]


@dataclass(slots=True)
class SelfText:
    """My utterance in my own language (the self-check)."""

    text: str = ""
    final: bool = False
    refined: str | None = None
    done: bool = False  # the careful pass has handled it
    same: bool = False  # spoken in the language I read: the recognised text is shown as is
    src: str = ""


class SelfCheck:
    """One lane's speech → the language of a reader, fast and then careful: my speech (``outgoing``)
    into my language (the self-check), or theirs (``incoming``) into theirs (their copy, DL-99).

    The fast translation runs on its own ``LaneTranslator`` (``translator``, set by the app; None =
    no translator: the recognised text is shown); the careful one is a job source of the refiner
    (``job``/``apply``), below both lanes in priority."""

    def __init__(self, src: str, dst: str, on_change: Callable[[int], None], lane: Lane = "outgoing") -> None:
        self.lane = lane
        self.src, self.dst = src, dst
        self.on_change = on_change
        self.translator: Any = None  # LaneTranslator publishing to ``on_mt``
        self.texts: dict[int, SelfText] = {}
        self.careful = False  # a careful engine is attached (the refiner asks for jobs)

    def _get(self, utt: int) -> SelfText:
        st = self.texts.get(utt)
        if st is None:
            st = self.texts[utt] = SelfText()
            if len(self.texts) > 400:
                for k in sorted(self.texts)[:100]:
                    del self.texts[k]
        return st

    def heard(self, ev: AsrPartial | AsrFinal) -> None:
        st = self._get(ev.utt_id)
        st.src = ev.text or st.src
        if self.translator is None or same_language(st.src, self.src, self.dst):
            st.same = True
            st.text = st.src
            if isinstance(ev, AsrFinal):
                st.final = True
                st.done = True
            self.on_change(ev.utt_id)
            return
        st.same = False
        if isinstance(ev, AsrPartial):
            self.translator.on_partial(ev)
        else:
            self.translator.on_final(ev)

    def on_mt(self, r: MtResult) -> None:
        st = self._get(r.utt_id)
        if st.same or (st.final and not r.final) or st.refined is not None:
            return
        st.text = r.text or r.src_text or st.text
        if r.final:
            st.final = True
            st.done = not self.careful or r.untranslated or not st.text
            if r.src_text:
                st.src = r.src_text
        self.on_change(r.utt_id)

    def forget(self, utt: int) -> None:
        self.texts.pop(utt, None)

    def set_langs(self, src: str, dst: str) -> None:
        """The call's languages changed: from the next utterance on."""
        self.src, self.dst = src, dst
        if self.translator is not None:
            self.translator.set_langs(src, dst)

    # ------------------------------------------------------------------ careful pass (refiner job source)

    def job(self) -> RefineJob | None:
        """The oldest finished, not yet refined utterance, with the previous refined ones as context."""
        ready = [(u, st) for u, st in sorted(self.texts.items()) if st.final and not st.done and st.src]
        if not ready:
            return None
        utt, st = ready[0]
        ctx = [(s.src, s.refined) for u, s in sorted(self.texts.items()) if u < utt and s.refined][-4:]
        return RefineJob(self.lane, [utt], st.src, st.text, ctx)

    def apply(self, ids: list[int], text: str | None) -> None:
        for utt in ids:
            st = self.texts.get(utt)
            if st is None:
                continue
            st.done = True
            if text and text.strip():
                st.refined = text.strip()
            self.on_change(utt)


class ChatFeed:
    """``role`` me: the conversation as I read it; their: as the other side reads it (DL-99)."""

    def __init__(self, store: SubtitleStore, cfg: Config, send: Send,
                 wall: Callable[[], float] = time.time, role: str = "me") -> None:
        self.store = store
        self.cfg = cfg
        self.send = send
        self.wall = wall
        self.role = role
        self.own: Lane = "outgoing" if role == "me" else "incoming"  # the reader's own speech
        self.on = False
        self.first: dict[Lane, int] = {ln: 0 for ln in LANES}  # first utterance shown, per lane
        self.seen_ver: dict[Lane, int] = {ln: 0 for ln in LANES}
        self.orders: dict[str, int] = {}
        self.started: dict[str, float] = {}
        self.ended: dict[str, float] = {}
        self.last: dict[str, Message] = {}
        self._next = 0
        self.notice_text: str | None = None
        self.selfcheck: SelfCheck | None = None  # the reader's own speech in the reader's language
        self.outgoing_me = cfg.lane_enabled("outgoing") and not cfg.mirrored("outgoing")
        self.capture = "heuristic"  # "excluded" on Windows / macOS (set by the app)
        self.share = "off"
        self.shares: list[str] = list(SHARES)
        self.visible = True
        self.lang = "en"
        self.geometry: dict[str, int] = {}  # their copy: where my window is

    @property
    def share_out(self) -> bool:
        return self.share == "subtitles"

    # ------------------------------------------------------------------ on / off

    def start(self) -> None:
        """Switched on: from now on (the utterance being spoken included)."""
        self.on = True
        self.visible = True
        for ln in LANES:
            cur = self.store.cur[ln]
            h = self.store.hist[ln]
            self.first[ln] = cur.id if cur is not None else (h[-1].id + 1 if h else 0)
            self.seen_ver[ln] = self.store.ver
        self.orders.clear()
        self.started.clear()
        self.ended.clear()
        self.last.clear()
        self._next = 0

    def stop(self) -> None:
        self.on = False
        self.last.clear()

    # ------------------------------------------------------------------ snapshot for (re)connect

    def style(self) -> dict[str, Any]:
        c = self.cfg.chat
        st = {k: getattr(c, k) for k in (*SETTING_KEYS, "turn_gap_sec")} | {
            "refined_color": self.cfg.overlay.incoming.refined_color,
            "question_color": self.cfg.overlay.incoming.question_color,
            "fast_color": self.cfg.overlay.incoming.color,
            "font_family": self.cfg.overlay.font_family,
            "geometry": {"monitor": c.monitor, "x": c.x, "y": c.y, "width": c.width, "height": c.height},
        }
        if self.role != "me":
            st |= {"show_originals": False, "geometry": dict(self.geometry)}
        return st

    def langs(self) -> dict[str, Any]:
        c = self.cfg.chat
        return {"mine": c.my_lang or self.cfg.session.mine, "my_lang": c.my_lang, "their": c.their_lang,
                "dialogue": c.dialogue_lang, "native": c.native}

    def hello(self) -> Message:
        return {"t": "chat_hello", "v": 1, "role": self.role, "lang": self.lang, "style": self.style(),
                "outgoing": self.outgoing_me,
                "selfcheck": list(self.cfg.selfcheck_langs()) if self.outgoing_me and self.role == "me" else None,
                "capture": self.capture, "share": self.share, "shares": self.shares, "langs": self.langs(),
                "monitor": self.store.views["incoming"].monitor}

    def snapshot(self) -> list[Message]:
        if not self.on:
            return [{"t": "quit"}]
        msgs: list[Message] = [self.hello(), {"t": "notice", "text": self.notice_text if self.role == "me" else None},
                               {"t": "visibility", "visible": self.visible}]
        for ln in self._lanes():
            for key, m in self._lane_msgs(ln):
                self.last[key] = m
                msgs.append(m)
        return msgs

    # ------------------------------------------------------------------ store changes

    def _lanes(self) -> tuple[Lane, ...]:
        return ("incoming", "outgoing") if self.outgoing_me else ("incoming",)

    def _out(self, ln: Lane) -> Lane:
        """The lane as the window sees it: ``outgoing`` = the reader's own speech."""
        return ln if self.role == "me" else _OTHER[ln]

    def changed(self, ln: Lane) -> None:
        if not self.on or ln not in self._lanes():
            return
        ver = self.store.ver
        since = self.seen_ver[ln]
        self.seen_ver[ln] = ver
        for p in self.store.hist[ln]:
            if p.ver > since and p.id >= self.first[ln]:
                self._put(self._piece(ln, p))
        cur = self.store.cur[ln]
        if cur is not None and cur.id >= self.first[ln]:
            self._put(self._open(ln, cur))

    def self_changed(self, utt: int) -> None:
        """The reader's-language text of an utterance of the reader's own lane changed."""
        ln = self.own
        if not self.on or ln not in self._lanes() or utt < self.first[ln]:
            return
        cur = self.store.cur[ln]
        if cur is not None and cur.id == utt:
            self._put(self._open(ln, cur))
            return
        p = self.store._find(ln, utt)
        if p is not None:
            self._put(self._piece(ln, p))

    def removed(self, ln: Lane, utt: int) -> None:
        if self.selfcheck is not None and ln == self.own:
            self.selfcheck.forget(utt)
        key = msg_id(self._out(ln), utt)
        if self.on and self.last.pop(key, None) is not None:
            self.send({"t": "msg_remove", "id": key})

    def notice(self, text: str | None) -> None:
        self.notice_text = text
        if self.on and self.role == "me":
            self.send({"t": "notice", "text": text})

    def _put(self, m: Message) -> None:
        key = str(m["id"])
        if self.last.get(key) == m:
            return
        self.last[key] = m
        if len(self.last) > 4000:
            for k in list(self.last)[:1000]:
                del self.last[k]
        self.send(m)

    def _lane_msgs(self, ln: Lane) -> list[tuple[str, Message]]:
        out: list[tuple[str, Message]] = []
        for p in self.store.hist[ln]:
            if p.id >= self.first[ln]:
                m = self._piece(ln, p)
                out.append((str(m["id"]), m))
        cur = self.store.cur[ln]
        if cur is not None and cur.id >= self.first[ln]:
            m = self._open(ln, cur)
            out.append((str(m["id"]), m))
        return out

    # ------------------------------------------------------------------ messages

    def _meta(self, ln: Lane, utt: int, finished: bool) -> dict[str, Any]:
        out = self._out(ln)
        key = msg_id(out, utt)
        if key not in self.orders:
            self._next += 1
            self.orders[key] = self._next
            self.started[key] = self.wall()
        if finished and key not in self.ended:
            self.ended[key] = self.wall()
        return {"t": "msg", "id": key, "lane": out, "utt": utt, "order": self.orders[key],
                "at": round(self.started[key], 3), "end": round(self.ended[key], 3) if key in self.ended else None}

    def _parts(self, ln: Lane, text: str, speaker: int | None,
               turns: list[tuple[float, int]]) -> list[list[Any]]:
        """Who said which part of the text: [offset, voice, name, colour] (DL-69/74)."""
        if ln == "outgoing" or not self.cfg.speakers.enabled:
            return [[0, None, None, None]]
        from callsubs.speakers import split_by_turns

        names = self.store.speaker_names[ln]
        parts = []
        for off, _chunk, spk in split_by_turns(text, turns, speaker) if turns else [(0, text, speaker)]:
            parts.append([off, spk, names.get(spk) if spk is not None else None,
                          self.store._speaker_colour(spk) if spk is not None else None])
        return parts or [[0, None, None, None]]

    def _piece(self, ln: Lane, p: Piece) -> Message:
        m = self._meta(ln, p.id, True)
        if ln == self.own:
            sent = p.shown if self.role == "me" else ""
            return m | self._mine(p.id, p.src, sent, typing=False, untranslated=p.untranslated)
        if p.refined == "":
            state, text = "merged", ""  # its text is in the previous message's careful block
        else:
            text = p.shown
            state = "refined" if p.refined else "final"
        if self.role != "me":  # my speech in their language: no voices, no questions of mine
            return m | {"state": state, "text": text, "src": p.src, "sent": None, "untranslated": p.untranslated,
                        "parts": [[0, None, None, None]], "questions": []}
        return m | {"state": state, "text": text, "src": p.src, "sent": None, "untranslated": p.untranslated,
                    "parts": self._parts(ln, text, p.speaker, p.turns),
                    "questions": [list(q) for q in p.questions]}

    def _open(self, ln: Lane, cur: Shown) -> Message:
        m = self._meta(ln, cur.id, False)
        if ln == self.own:
            sent = cur.dst if self.role == "me" else ""
            return m | self._mine(cur.id, cur.src, sent, typing=True, untranslated=cur.untranslated)
        text = cur.dst or cur.src
        parts = self._parts(ln, text, cur.speaker, cur.turns) if self.role == "me" else [[0, None, None, None]]
        return m | {"state": "typing", "text": text, "src": cur.src, "sent": None,
                    "untranslated": cur.untranslated or not cur.dst, "parts": parts, "questions": []}

    def _mine(self, utt: int, src: str, sent: str, typing: bool, untranslated: bool) -> dict[str, Any]:
        sc = self.selfcheck.texts.get(utt) if self.selfcheck is not None else None
        if sc is not None and sc.src:
            src = sc.src  # the careful pass of the lane may have merged the store's pieces (DL-42)
        if sc is None or sc.same or not sc.text:
            text = src
            state = "typing" if typing or (sc is not None and not sc.final) else "final"
        else:
            text = sc.refined or sc.text
            state = "refined" if sc.refined else "typing" if typing or not sc.final else "final"
        shown_sent = sent if sent and sent != src and not untranslated else None
        return {"state": state, "text": text, "src": src, "sent": shown_sent, "untranslated": False,
                "parts": [[0, None, None, None]], "questions": []}
