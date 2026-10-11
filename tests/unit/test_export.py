"""Session export (DL-87): subtitles and transcripts from a saved session."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from callsubs import export as ex


def _session(tmp: Path, recs: list[dict]) -> Path:  # type: ignore[type-arg]
    d = tmp / "20261010-120000"
    d.mkdir()
    (d / "transcript.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    return d


START = {"t": "2026-10-10T12:00:00.000", "type": "start", "their": "en", "mine": "de"}


def test_timed_phrases_refined_block_speakers_and_questions(tmp_path: Path) -> None:
    s = _session(tmp_path, [
        START,
        {"t": "2026-10-10T12:00:05.000", "type": "utt", "lane": "incoming", "utt": 1, "src": "Hello there.",
         "fast": "Hi there.", "audio_t0": 1.0, "audio_t1": 2.5},
        {"t": "2026-10-10T12:00:08.000", "type": "utt", "lane": "incoming", "utt": 2, "src": "Are you",
         "fast": "Are you", "audio_t0": 3.0, "audio_t1": 4.0},
        {"t": "2026-10-10T12:00:09.000", "type": "utt", "lane": "incoming", "utt": 3, "src": "coming",
         "fast": "coming", "audio_t0": 4.2, "audio_t1": 5.0},
        {"type": "speaker", "lane": "incoming", "utt": 1, "speaker": 1},
        {"type": "speaker", "lane": "incoming", "utt": 2, "speaker": 2},
        {"type": "refine", "lane": "incoming", "utts": [2, 3], "refined": "Are you coming?"},
        {"t": "2026-10-10T12:00:10.000", "type": "utt", "lane": "outgoing", "utt": 1, "src": "Yes", "fast": "Ja"},
        "just a string",  # type: ignore[list-item]  # not a record: skipped
    ])
    with (s / "transcript.jsonl").open("a") as f:
        f.write('{"type": "utt", "lane": "incom')  # a line cut by a crash: skipped
    start, entries = ex.load(s)
    assert start["mine"] == "de" and len(entries) == 2  # utts 2+3 are one careful block; outgoing left out
    a, b = entries
    assert (a.start, a.end, a.text, a.speaker) == (1.0, 2.5, "Hi there.", 1)
    assert (b.start, b.end, b.text, b.src, b.speaker, b.refined) == (3.0, 5.0, "Are you coming?", "Are you coming", 2,
                                                                     True)
    assert b.question and not a.question
    srt = ex.export(s, "srt")
    assert srt.startswith("1\n00:00:01,000 --> 00:00:02,500\n[Voice 1] Hi there.\n")
    assert "2\n00:00:03,000 --> 00:00:05,000\n[Voice 2] Are you coming?\n" in srt
    assert ex.export(s, "srt", speakers=False).count("[Voice") == 0
    vtt = ex.export(s, "vtt", which="both")
    assert vtt.startswith("WEBVTT\n") and "00:00:01.000 --> 00:00:02.500\n[Voice 1] Hi there.\nHello there." in vtt
    txt = ex.export(s, "txt")
    assert "Voice 2:\n[00:00:03] Are you coming? (?)\n           Are you coming" in txt
    md = ex.export(s, "md")
    assert "## Questions\n\n- `00:00:03` Are you coming?" in md and "**Voice 1**" in md
    assert len(ex.load(s, ("incoming", "outgoing"))[1]) == 3
    with pytest.raises(ValueError):
        ex.export(s, "docx")


def test_times_are_estimated_without_audio_marks(tmp_path: Path) -> None:
    s = _session(tmp_path, [
        START,
        {"t": "2026-10-10T12:00:10.000", "type": "utt", "lane": "incoming", "utt": 1, "src": "x" * 28, "fast": "a",
         "final_after_end_ms": 500},
        {"t": "2026-10-10T12:00:11.000", "type": "utt", "lane": "incoming", "utt": 2, "src": "y" * 70, "fast": "b"},
    ])
    _, (a, b) = ex.load(s)
    assert (a.start, a.end) == (7.5, 9.5)  # ended at 9.5 s; 28 characters ≈ 2 s of speech
    assert b.start == 9.5 and b.end == 11.0  # never before the previous phrase ended


def test_cli_export_latest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from callsubs import sessionlog
    from callsubs.cli import app

    _session(tmp_path, [START, {"t": "2026-10-10T12:00:05.000", "type": "utt", "lane": "incoming", "utt": 1,
                                "src": "Hello.", "fast": "Hallo.", "audio_t0": 0.5, "audio_t1": 1.5}])
    monkeypatch.setattr(sessionlog, "sessions_dir", lambda: tmp_path)
    r = CliRunner().invoke(app, ["sessions", "export", "latest", "-f", "srt"])
    assert r.exit_code == 0 and "00:00:00,500 --> 00:00:01,500\nHallo." in r.output
    out = tmp_path / "x.md"
    r = CliRunner().invoke(app, ["sessions", "export", "-f", "md", "-o", str(out)])
    assert r.exit_code == 0 and out.read_text().startswith("# CallSubs session 2026-10-10 12:00:00")
    assert "20261010-120000" in CliRunner().invoke(app, ["sessions", "list"]).output
    assert CliRunner().invoke(app, ["sessions", "export", "../etc", "-f", "srt"]).exit_code != 0
