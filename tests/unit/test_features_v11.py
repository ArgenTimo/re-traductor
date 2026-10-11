"""Hide-all, transcript-only display, display scope and reply suggestions."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from callsubs.assist import Assistant, build_messages, clean
from callsubs.bus import AsrFinal, AsrPartial, MtResult
from callsubs.config import Config
from callsubs.subtitles import SubtitleStore, last_sentence


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def make(**cfg: Any) -> tuple[SubtitleStore, list[dict[str, Any]], Clock]:
    out: list[dict[str, Any]] = []
    clock = Clock()
    return SubtitleStore(Config(**cfg), out.append, clock), out, clock


def subs(out: list[dict[str, Any]], lane: str = "incoming") -> list[dict[str, Any]]:
    return [m for m in out if m["t"] == "sub" and m["lane"] == lane]


def final(st: SubtitleStore, lane: str, utt: int, src: str, dst: str, rev: int) -> None:
    st.on_asr(AsrPartial(lane, utt, src, 0, 0.0))  # type: ignore[arg-type]
    st.on_asr(AsrFinal(lane, utt, src, 1.0))  # type: ignore[arg-type]
    st.on_mt(MtResult(lane, utt, rev, dst, True, "local"))  # type: ignore[arg-type]


# ------------------------------------------------------------------ scope


def test_last_sentence() -> None:
    assert last_sentence("One. Two three") == ("Two three", 5)
    assert last_sentence("One. Two three.") == ("Two three.", 5)
    assert last_sentence("Only one") == ("Only one", 0)
    assert last_sentence("Hi! How are you? Fine")[0] == "Fine"


def test_scope_sentence_shows_last_sentence_and_shifts_unstable() -> None:
    st, out, _ = make(overlay={"incoming": {"scope": "sentence"}})
    st.on_asr(AsrPartial("incoming", 1, "Hi there. How are", 4, 0.0))
    st.on_mt(MtResult("incoming", 1, 1, "Well met. Howdy", False, "local", unstable_from=14))
    m = subs(out)[-1]
    assert m["text"] == "Howdy" and m["src"] == "How are" and m["unstable_from"] == 4


def test_scope_turn_accumulates_until_other_side_speaks() -> None:
    st, out, clock = make(overlay={"incoming": {"scope": "turn", "turn_max_lines": 6}})
    final(st, "incoming", 1, "Hello.", "Hi.", 1)
    clock.t += 1
    final(st, "incoming", 2, "How are you?", "How is it going?", 2)
    m = subs(out)[-1]
    assert m["text"] == "Hi. How is it going?" and m["prev"] is None and m["max_lines"] == 6
    assert m["src"] == "How are you?"  # the original: just the last sentence by default (DL-61)
    st.cfg.overlay.incoming.source_scope = "same"
    st.set_scope(["incoming"], "turn")
    assert subs(out)[-1]["src"] == "Hello. How are you?"
    st.cfg.overlay.incoming.source_scope = "sentence"
    # I answer → their next utterance starts a new turn
    final(st, "outgoing", 1, "Okay", "Fine", 3)
    clock.t += 1
    final(st, "incoming", 3, "Good.", "Great.", 4)
    assert subs(out)[-1]["text"] == "Great."


def test_scope_turn_ends_after_long_silence() -> None:
    st, out, clock = make(overlay={"incoming": {"scope": "turn", "turn_gap_sec": 5}})
    final(st, "incoming", 1, "One.", "One.", 1)
    clock.t += 9
    final(st, "incoming", 2, "Two.", "Two.", 2)
    assert subs(out)[-1]["text"] == "Two."


def test_refine_job_takes_settled_sentences_in_order() -> None:
    st, out, clock = make(overlay={"incoming": {"scope": "turn"}})
    st.refine_enabled = True
    final(st, "incoming", 1, "I think", "I guess", 1)
    assert st.refine_job("incoming") is None  # fresh and mid-sentence
    clock.t += 0.5
    final(st, "incoming", 2, "we should go.", "we ought to go.", 2)
    assert st.refine_job("incoming") is None  # the newest piece has not settled yet
    clock.t += 2
    job = st.refine_job("incoming")
    assert job is not None and job.ids == [1, 2] and job.src == "I think we should go."
    assert job.fast == "I guess we ought to go." and job.context == []
    assert st.apply_refined("incoming", job.ids, "I guess we must leave.")
    m = subs(out)[-1]
    assert m["text"] == "I guess we must leave." and m["refined"] == [[0, len("I guess we must leave.")]]
    assert st.refine_job("incoming") is None
    # the next utterance appears after the refined text, in the fast colour, with its unstable tail
    st.on_asr(AsrPartial("incoming", 3, "Now", 0, 0.0))  # type: ignore[arg-type]
    st.on_mt(MtResult("incoming", 3, 3, "Now", False, "local", unstable_from=0))
    m = subs(out)[-1]
    assert m["text"] == "I guess we must leave. Now" and m["unstable_from"] == len("I guess we must leave. ")
    assert m["refined"] == [[0, len("I guess we must leave.")]]
    st.on_asr(AsrFinal("incoming", 3, "Now we go.", 1.0))  # type: ignore[arg-type]
    st.on_mt(MtResult("incoming", 3, 4, "Let's go now.", True, "local"))
    clock.t += 2
    job = st.refine_job("incoming")
    assert job is not None and job.ids == [3] and job.context == [("I think we should go.", "I guess we must leave.")]


def test_failed_refinement_keeps_fast_text_and_moves_on() -> None:
    st, out, clock = make(overlay={"incoming": {"scope": "all"}})
    st.refine_enabled = True
    final(st, "incoming", 1, "One.", "One.", 1)
    final(st, "incoming", 2, "Two.", "Two.", 2)
    clock.t += 2
    job = st.refine_job("incoming")
    assert job is not None and job.ids == [1]
    st.apply_refined("incoming", job.ids, None)
    job = st.refine_job("incoming")
    assert job is not None and job.ids == [2]
    st.apply_refined("incoming", job.ids, "Two!")
    m = subs(out)[-1]
    assert m["text"] == "One. Two!" and m["refined"] == [[5, 9]]


def test_no_refinement_in_line_and_sentence_scopes() -> None:
    st, _out, clock = make(overlay={"incoming": {"scope": "line"}})
    st.refine_enabled = True
    final(st, "incoming", 1, "One.", "One.", 1)
    clock.t += 5
    assert st.refine_job("incoming") is None


def test_scope_all_accumulates_across_turns_and_line_keeps_one_line() -> None:
    st, out, clock = make(overlay={"incoming": {"scope": "all", "turn_max_lines": 9}})
    final(st, "incoming", 1, "One.", "One.", 1)
    final(st, "outgoing", 1, "Sure", "Yes", 2)
    clock.t += 30
    final(st, "incoming", 2, "Two.", "Two.", 3)
    m = subs(out)[-1]
    assert m["text"] == "One. Two." and m["max_lines"] == 9 and m["prev"] is None
    st.set_scope(["incoming"], "line")
    m = subs(out)[-1]
    assert m["max_lines"] == 1 and m["text"].endswith("Two.")


def test_history_reports_changes_since_a_version() -> None:
    st, _out, clock = make(overlay={"incoming": {"scope": "all"}})
    st.refine_enabled = True
    final(st, "incoming", 1, "One.", "One.", 1)
    final(st, "incoming", 2, "Two.", "Two.", 2)
    h = st.history("incoming")
    assert [i["fast"] for i in h["items"]] == ["One.", "Two."] and h["open"] is None
    clock.t += 2
    job = st.refine_job("incoming")
    assert job is not None
    st.apply_refined("incoming", job.ids, "First.")
    h2 = st.history("incoming", h["ver"])
    assert [(i["n"], i["refined"]) for i in h2["items"]] == [(0, "First.")]


def test_defaults_never_fade_and_keep_previous_turn() -> None:
    st, out, clock = make()
    final(st, "incoming", 1, "One.", "One.", 1)
    clock.t += 1
    final(st, "incoming", 2, "Two.", "Two.", 2)
    clock.t += 600
    st.tick()
    assert subs(out)[-1]["text"] == "One. Two."  # still on screen after 10 minutes
    final(st, "outgoing", 1, "Sure", "Yes", 3)
    final(st, "incoming", 3, "Three.", "Three.", 4)
    m = subs(out)[-1]
    assert m["text"] == "Three." and m["prev"] == "One. Two."  # the finished turn stays as context


def test_fade_is_configurable() -> None:
    st, out, clock = make(segment={"fade_after_sec": 3})
    final(st, "incoming", 1, "One.", "One.", 1)
    clock.t += 3.1
    st.tick()
    assert out[-1] == {"t": "clear", "lane": "incoming"}


def test_set_scope_cycles_and_validates() -> None:
    st, _out, _ = make()
    assert st.scope["incoming"] == "turn"  # default: the whole turn accumulates (DL-39)
    assert st.set_scope(["incoming"], "next") == {"incoming": "all"}
    assert st.set_scope(["incoming"], "next") == {"incoming": "line"}
    assert st.set_scope(["incoming", "outgoing"], "sentence") == {"incoming": "sentence", "outgoing": "sentence"}
    with pytest.raises(ValueError):
        st.set_scope(["incoming"], "everything")


# ------------------------------------------------------------------ hide-all / transcript-only


def test_hide_all_hides_lanes_and_assist_and_restores() -> None:
    st, out, _ = make()
    st.toggle("outgoing")  # outgoing hidden by the user
    out.clear()
    assert st.hide_all("on")
    vis = {m["lane"]: m["visible"] for m in out if m["t"] == "visibility"}
    assert vis == {"incoming": False, "outgoing": False, "assist": False}
    st.set_visible("incoming", True)  # changes made while hidden stay hidden
    assert out[-1]["visible"] is False
    out.clear()
    assert not st.hide_all("toggle")
    vis = {m["lane"]: m["visible"] for m in out if m["t"] == "visibility"}
    assert vis == {"incoming": True, "outgoing": False, "assist": True}  # user's own choice is kept


def test_transcript_only_does_not_repeat_source() -> None:
    st, out, _ = make(mt={"backend": "none"})
    st.on_asr(AsrPartial("incoming", 1, "same text", 4, 0.0))
    st.on_mt(MtResult("incoming", 1, 1, "same text", False, "none"))
    m = subs(out)[-1]
    assert m["text"] == "same text" and m["src"] == ""


def test_assist_hidden_in_share_mode_and_cleared() -> None:
    st, out, clock = make()
    st.monitors = [{"name": "X", "primary": True}]
    st.show_assist("• Yes, of course")
    assert subs(out, "assist")[-1]["text"] == "• Yes, of course"
    st.share_mode("on")
    assert {"t": "visibility", "lane": "assist", "visible": False} in out
    st.share_mode("off")
    assert out[-1] == {"t": "visibility", "lane": "assist", "visible": True}
    clock.t += st.cfg.assist.show_sec + 1
    st.tick()
    assert {"t": "clear", "lane": "assist"} in out
    snap = st.snapshot()
    assert "assist" in snap[0]["lanes"]


# ------------------------------------------------------------------ assist


def test_prompt_and_cleaning() -> None:
    msgs = build_messages([("THEM", "Can you send the report today?")], "ru")
    assert "Russian" in msgs[0]["content"] and "THEM: Can you send the report today?" in msgs[1]["content"]
    assert clean("- Yes, will send\n* Tonight\n• third") == "• Yes, will send\n• Tonight"


async def test_assistant_suggests_and_cancels() -> None:
    shown: list[str] = []
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        chunks = ["• Yes, ", "of course\n• Tonight"]
        body = "".join(f'data: {json.dumps({"choices": [{"delta": {"content": c}}]})}\n\n' for c in chunks)
        return httpx.Response(200, text=body + "data: [DONE]\n\n")

    a = Assistant(Config(), shown.append, lambda c, ok, m: None)
    a._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    a.server.ready.set()
    a.heard("ok")  # too short: no suggestion
    a.said("Hello")
    a.heard("Can you send me the report today?")
    await asyncio.sleep(0.1)
    assert shown == ["• Yes, of course\n• Tonight"]
    assert "ME: Hello" in calls[-1]["messages"][1]["content"]
    a.heard("And also the slides for tomorrow?")
    a.them_speaking()  # they keep talking: the pending draft is dropped
    await asyncio.sleep(0.1)
    assert len(shown) == 1
    await a._client.aclose()


# ------------------------------------------------------------------ their = auto


def test_auto_language_for_the_other_side(monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs import asr as asr_mod
    from callsubs import models
    from callsubs.asr import nemo_gpu, sherpa_nemotron
    from callsubs.mt import languages
    from callsubs.mt.base import MTRequest
    from callsubs.mt.llamacpp import build_prompt

    cfg = Config(session={"their": "auto", "mine": "ru", "their_default": "de"})  # type: ignore[arg-type]
    assert cfg.lane_langs("incoming") == ("auto", "ru")
    assert cfg.lane_langs("outgoing") == ("ru", "de")
    with pytest.raises(ValueError):
        Config(session={"mine": "auto"})  # type: ignore[arg-type]
    assert sherpa_nemotron.language_key("auto") == "auto"
    assert languages.hymt2_supports("auto")
    monkeypatch.setattr(nemo_gpu, "nemo_installed", lambda: False)
    monkeypatch.setattr(sherpa_nemotron, "cuda_build", lambda: False)
    monkeypatch.setattr(models, "is_installed", lambda name, root=None: name.startswith("nemotron"))
    assert asr_mod.select(cfg, "incoming").backend == "sherpa-nemotron"
    p = build_prompt(MTRequest("incoming", 1, 0, "auto", "ru", "Hola", False), False)
    assert p.startswith("Translate the following text into Russian.")


def test_no_suggestion_while_switched_off() -> None:
    st, out, _ = make()
    st.paused = True
    st.show_assist("• Hello")
    assert st.assist_text is None and not [m for m in out if m.get("lane") == "assist" and m["t"] == "sub"]


def test_move_mode_and_dragged_position() -> None:
    st, out, _ = make()
    assert st.set_move_mode("on") and out[-1] == {"t": "move_mode", "on": True}
    assert any(m == {"t": "move_mode", "on": True} for m in st.snapshot())
    assert st.moved("outgoing", "HDMI-1", 30.0, 40.0)
    pl = out[-1]
    assert pl["t"] == "placement" and pl["lane"] == "outgoing" and pl["position"] == "free"
    assert (pl["x_pct"], pl["y_pct"], pl["monitor"]) == (30.0, 40.0, "HDMI-1")
    assert st.cfg.overlay.outgoing.position == "free" and st.placement_ver == 1
    assert st.moved("assist", "", 80.0, 10.0) and out[-1]["lane"] == "assist"
    assert not st.moved("notice", "", 1, 1)


def test_share_mode_hides_suggestions_and_notice_only_if_asked() -> None:
    st, _out, _ = make(share_mode={"assist": "keep", "notice": "hide"})
    st.monitors = [{"name": "eDP-1", "primary": True}]
    st.set_notice("Loading…")
    st.share_mode("on")
    assert st._assist_visible()  # kept on request
    assert not st._notice_visible()
    st.cfg.overlay.assist.visible = False
    assert not st._assist_visible()  # hidden for myself as well


def test_broadcast_config_and_toggle() -> None:
    st, out, _ = make(lanes={"outgoing": {"source": "incoming", "dst": "es"}},
                      broadcast={"window_class": "mpv", "outgoing": {"font_px": 44}})
    hello = st.snapshot()[0]
    b = hello["broadcast"]
    assert b["window_class"] == "mpv" and not b["enabled"]
    assert b["lanes"]["outgoing"]["font_px"] == 44 and b["lanes"]["outgoing"]["visible"]
    assert not b["lanes"]["incoming"]["visible"]  # by default the viewers see only the second lane
    assert st.set_broadcast("on") and out[-1]["t"] == "broadcast" and out[-1]["config"]["enabled"]
    assert st.state()["broadcast"]


def test_mirrored_lanes_do_not_end_each_others_turns() -> None:
    st, out, clock = make(overlay={"incoming": {"scope": "turn"}})
    st.mirror_lanes.add("outgoing")
    final(st, "incoming", 1, "One.", "One.", 1)
    final(st, "outgoing", 1, "One.", "Uno.", 2)
    clock.t += 1
    final(st, "incoming", 2, "Two.", "Two.", 3)
    assert subs(out)[-1]["text"] == "One. Two."
