"""What the conversation panel shows (DL-98), without Qt: messages from the core → turns.

The core sends one message per utterance (stable id, re-sent whole on every change). The window shows
**turns**, not utterances: everything one person says until someone else speaks — or until a long
silence (``turn_gap_sec``) — is one block, the way a person reads a conversation. A speaker change
found inside an utterance (DL-74) splits it between two turns.

Rules:
- an utterance keeps the place it got when first seen (``order``): nothing jumps when a late
  translation, a careful rewrite or a speaker name arrives;
- an utterance whose text the careful pass merged into the previous one (``merged``) is not shown;
- a voice not measured yet continues the current turn of that lane;
- each turn is "typing" while any of its utterances is still being spoken or translated, "refined"
  when the careful pass has rewritten all of it, otherwise "final".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MAX_MESSAGES = 2000


@dataclass(slots=True)
class Segment:
    """One speaker's part of one utterance."""

    key: str
    msg: str
    lane: str
    order: int
    at: float
    end: float | None
    speaker: int | None
    name: str | None
    colour: str | None
    state: str
    text: str
    src: str
    sent: str | None
    questions: list[tuple[int, int]]
    untranslated: bool


@dataclass(slots=True)
class Turn:
    key: str  # the key of its first segment: stays while later segments come and go
    lane: str
    speaker: int | None
    name: str | None
    colour: str | None
    at: float
    segments: list[Segment] = field(default_factory=list)
    show_original: bool = False

    @property
    def mine(self) -> bool:
        return self.lane == "outgoing"

    @property
    def state(self) -> str:
        states = {s.state for s in self.segments}
        if "typing" in states:
            return "typing"
        return "refined" if states == {"refined"} else "final"

    @property
    def question(self) -> bool:
        return any(s.questions for s in self.segments)

    @property
    def src(self) -> str:
        seen: list[str] = []
        for s in self.segments:
            if s.src and s.src not in seen:
                seen.append(s.src)
        return " ".join(seen)

    @property
    def sent(self) -> str:
        return " ".join(s.sent for s in self.segments if s.sent)


def _segments(m: dict[str, Any]) -> list[Segment]:
    text = str(m.get("text") or "")
    if m.get("state") == "merged" or not text.strip():
        return []
    parts = m.get("parts") or [[0, None, None, None]]
    qs = [(int(a), int(b)) for a, b in (m.get("questions") or [])]
    out: list[Segment] = []
    bounds = [int(p[0]) for p in parts] + [len(text)]
    for k, p in enumerate(parts):
        a, b = bounds[k], bounds[k + 1]
        chunk = text[a:b]
        if not chunk.strip():
            continue
        out.append(Segment(
            key=f"{m['id']}#{k}", msg=str(m["id"]), lane=str(m.get("lane") or "incoming"),
            order=int(m.get("order") or 0), at=float(m.get("at") or 0.0),
            end=None if m.get("end") is None else float(m["end"]),
            speaker=None if p[1] is None else int(p[1]), name=p[2], colour=p[3],
            state=str(m.get("state") or "final"), text=chunk,
            src=str(m.get("src") or "") if k == 0 else "", sent=m.get("sent") if k == 0 else None,
            questions=[(max(qa, a) - a, min(qb, b) - a) for qa, qb in qs if qb > a and qa < b],
            untranslated=bool(m.get("untranslated"))))
    return out


class ChatModel:
    def __init__(self, turn_gap_sec: float = 25.0) -> None:
        self.turn_gap_sec = turn_gap_sec
        self.msgs: dict[str, dict[str, Any]] = {}
        self.show_originals = False
        self.original_override: dict[str, bool] = {}  # turn key → shown, against the global switch
        self.ver = 0

    # ------------------------------------------------------------------ input from the core

    def apply(self, m: dict[str, Any]) -> bool:
        """A protocol message; True if what is shown changed."""
        t = m.get("t")
        if t == "msg" and isinstance(m.get("id"), str):
            old = self.msgs.get(m["id"])
            if old is not None:
                m = {**m, "order": old.get("order"), "at": old.get("at")}  # the place is fixed once
            if old == m:
                return False
            self.msgs[m["id"]] = m
            if len(self.msgs) > MAX_MESSAGES:
                for key in sorted(self.msgs, key=lambda k: int(self.msgs[k].get("order") or 0))[:200]:
                    del self.msgs[key]
            self.ver += 1
            return True
        if t == "msg_remove" and self.msgs.pop(str(m.get("id")), None) is not None:
            self.ver += 1
            return True
        return False

    def clear(self) -> None:
        self.msgs.clear()
        self.original_override.clear()
        self.ver += 1

    # ------------------------------------------------------------------ originals

    def set_show_originals(self, on: bool) -> None:
        self.show_originals = on
        self.original_override.clear()
        self.ver += 1

    def toggle_original(self, turn_key: str) -> bool:
        shown = not self.original_override.get(turn_key, self.show_originals)
        if shown == self.show_originals:
            self.original_override.pop(turn_key, None)
        else:
            self.original_override[turn_key] = shown
        self.ver += 1
        return shown

    # ------------------------------------------------------------------ turns

    def turns(self) -> list[Turn]:
        ordered = sorted(self.msgs.values(), key=lambda m: (int(m.get("order") or 0), str(m["id"])))
        out: list[Turn] = []
        last_end: dict[str, float | None] = {}
        for m in ordered:
            for seg in _segments(m):
                cur = out[-1] if out else None
                if cur is None or not self._continues(cur, seg, last_end.get(seg.lane)):
                    cur = Turn(seg.key, seg.lane, seg.speaker, seg.name, seg.colour, seg.at)
                    out.append(cur)
                elif cur.speaker is None and seg.speaker is not None:
                    cur.speaker, cur.name, cur.colour = seg.speaker, seg.name, seg.colour
                elif seg.speaker == cur.speaker and seg.name:
                    cur.name = seg.name
                cur.segments.append(seg)
                last_end[seg.lane] = seg.end
        for t in out:
            t.show_original = self.original_override.get(t.key, self.show_originals)
        return out

    def _continues(self, turn: Turn, seg: Segment, prev_end: float | None) -> bool:
        if seg.lane != turn.lane:
            return False
        if turn.lane == "incoming" and None not in (turn.speaker, seg.speaker) and turn.speaker != seg.speaker:
            return False
        if prev_end is None:
            return True  # the previous utterance is still going on
        return seg.at - prev_end <= self.turn_gap_sec
