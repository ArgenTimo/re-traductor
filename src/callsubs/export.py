"""Export a saved session (``session.save_transcript``) as subtitles or a readable text (DL-87).

Formats: ``srt`` / ``vtt`` (subtitles to put next to the recording or the video), ``txt`` and ``md``
(a transcript with times, speakers and the original under each phrase). The careful translation replaces
the fast one where it exists; a careful block that covered several phrases becomes one cue. Times are the
phrase's position in the session's sound (``audio_t0``/``audio_t1``); without them they are estimated
from when each phrase was finished.

The export is written only where the user asks (stdout or a file they chose); nothing leaves the machine.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

Which = Literal["translation", "original", "both"]
FORMATS = ("srt", "vtt", "txt", "md")
CHARS_PER_SEC = 14.0  # speech rate used when a phrase has no timing of its own


@dataclass
class Entry:
    lane: str
    utts: list[int]
    start: float
    end: float
    src: str
    text: str
    speaker: int | None = None
    refined: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def question(self) -> bool:
        return self.text.rstrip("»\"')").endswith("?")


def _ts(t: str) -> float:
    return datetime.fromisoformat(t).timestamp()


def load(session: Path, lanes: tuple[str, ...] = ("incoming",)) -> tuple[dict[str, Any], list[Entry]]:
    """(the session's start record, its phrases in time order)."""
    recs: list[dict[str, Any]] = []
    for line in (session / "transcript.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue  # a line cut by a crash
        if isinstance(rec, dict):
            recs.append(rec)
    start = next((r for r in recs if r.get("type") == "start"), {})
    t_start = _ts(start["t"]) if start.get("t") else None
    speakers = {(r["lane"], r["utt"]): r.get("speaker") for r in recs if r.get("type") == "speaker"}
    entries: dict[tuple[str, int], Entry] = {}
    prev_end: dict[str, float] = {}
    for r in recs:
        if r.get("type") != "utt" or r.get("lane") not in lanes:
            continue
        ln, utt = r["lane"], int(r["utt"])
        src, fast = str(r.get("src") or ""), str(r.get("fast") or r.get("src") or "")
        if "audio_t0" in r and "audio_t1" in r:
            a, b = float(r["audio_t0"]), float(r["audio_t1"])
        else:  # no timing in the sound: estimate from when the phrase was finished
            b = (_ts(r["t"]) - t_start if t_start is not None and r.get("t") else prev_end.get(ln, 0.0) + 2.0)
            b -= float(r.get("final_after_end_ms") or 0) / 1000
            a = float(r["audio_t0"]) if "audio_t0" in r else b - max(1.0, len(src) / CHARS_PER_SEC)
        a = max(a, prev_end.get(ln, 0.0))
        b = max(b, a + 0.5)
        prev_end[ln] = b
        entries[(ln, utt)] = Entry(ln, [utt], a, b, src, fast, speakers.get((ln, utt)))
    # careful blocks: their text replaces the fast one; several phrases become one entry
    for r in recs:
        if r.get("type") != "refine" or r.get("lane") not in lanes or not r.get("refined"):
            continue
        ln = r["lane"]
        block = [entries[(ln, u)] for u in r.get("utts") or [] if (ln, u) in entries]
        if not block:
            continue
        first = block[0]
        first.text, first.refined = str(r["refined"]), True
        if len(block) > 1:
            first.utts = [u for e in block for u in e.utts]
            first.end = max(e.end for e in block)
            first.src = " ".join(e.src for e in block if e.src)
            for e in block[1:]:
                entries.pop((ln, e.utts[0]), None)
    return start, sorted(entries.values(), key=lambda e: (e.start, e.lane))


def _clock(sec: float, sep: str) -> str:
    ms = round(sec * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _cue_text(e: Entry, which: Which, speakers: bool) -> str:
    who = f"[Voice {e.speaker}] " if speakers and e.speaker is not None else ""
    if which == "original":
        return who + e.src
    if which == "both" and e.src and e.src != e.text:
        return f"{who}{e.text}\n{e.src}"
    return who + e.text


def to_srt(entries: list[Entry], which: Which = "translation", speakers: bool = True) -> str:
    out = []
    for i, e in enumerate(entries, 1):
        out.append(f"{i}\n{_clock(e.start, ',')} --> {_clock(e.end, ',')}\n{_cue_text(e, which, speakers)}\n")
    return "\n".join(out)


def to_vtt(entries: list[Entry], which: Which = "translation", speakers: bool = True) -> str:
    out = ["WEBVTT", ""]
    for e in entries:
        out.append(f"{_clock(e.start, '.')} --> {_clock(e.end, '.')}\n{_cue_text(e, which, speakers)}\n")
    return "\n".join(out)


def to_txt(entries: list[Entry], start: dict[str, Any], which: Which = "both") -> str:
    head = [f"CallSubs session {start.get('t', '')[:19].replace('T', ' ')}",
            f"Languages: {start.get('their', '?')} -> {start.get('mine', '?')}", ""]
    out = head
    last_speaker: int | None = None
    for e in entries:
        if e.speaker is not None and e.speaker != last_speaker:
            out.append(f"Voice {e.speaker}:")
            last_speaker = e.speaker
        mark = " (?)" if e.question else ""
        main = e.src if which == "original" else e.text
        out.append(f"[{_clock(e.start, '.')[:8]}] {main}{mark}")
        if which == "both" and e.src and e.src != e.text:
            out.append(f"           {e.src}")
    return "\n".join(out) + "\n"


def to_md(entries: list[Entry], start: dict[str, Any], which: Which = "both") -> str:
    out = [f"# CallSubs session {start.get('t', '')[:19].replace('T', ' ')}", "",
           f"Languages: {start.get('their', '?')} → {start.get('mine', '?')}", ""]
    questions = [e for e in entries if e.question]
    if questions:
        out += ["## Questions", ""] + [f"- `{_clock(e.start, '.')[:8]}` {e.text}" for e in questions] + [""]
    out += ["## Transcript", ""]
    last_speaker: int | None = None
    for e in entries:
        if e.speaker is not None and e.speaker != last_speaker:
            out += [f"**Voice {e.speaker}**", ""]
            last_speaker = e.speaker
        main = e.src if which == "original" else e.text
        line = f"`{_clock(e.start, '.')[:8]}` {main}"
        if which == "both" and e.src and e.src != e.text:
            line += f"  \n<small>{e.src}</small>"
        out += [line, ""]
    return "\n".join(out)


def export(session: Path, fmt: str = "srt", lanes: tuple[str, ...] = ("incoming",),
           which: Which | None = None, speakers: bool = True) -> str:
    start, entries = load(session, lanes)
    if fmt == "srt":
        return to_srt(entries, which or "translation", speakers)
    if fmt == "vtt":
        return to_vtt(entries, which or "translation", speakers)
    if fmt == "txt":
        return to_txt(entries, start, which or "both")
    if fmt == "md":
        return to_md(entries, start, which or "both")
    raise ValueError(f"unknown format {fmt!r}: {', '.join(FORMATS)}")


def sessions() -> list[Path]:
    """Saved sessions, newest first."""
    from callsubs.sessionlog import sessions_dir

    d = sessions_dir()
    if not d.is_dir():
        return []
    return sorted((p for p in d.iterdir() if (p / "transcript.jsonl").is_file()), key=lambda p: p.name, reverse=True)
