"""Conversation panel (DL-98): the window's model of turns, the core's feed, the hidden overlay, settings."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from callsubs.bus import AsrFinal, AsrPartial, MtResult
from callsubs.chat.model import ChatModel
from callsubs.chat.render import Palette, readable, turn_html
from callsubs.chatfeed import ChatFeed, SelfCheck, msg_id, same_language
from callsubs.config import Config
from callsubs.subtitles import SubtitleStore
from tests.textdata import texts


class Clock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def msg(i: int, order: int, state: str, text: str, *, lane: str = "incoming", at: float | None = None,
        end: float | None = 0.0, spk: int | None = None, name: str | None = None, src: str = "",
        parts: list[list[Any]] | None = None, questions: list[list[int]] | None = None) -> dict[str, Any]:
    start = float(order * 2) if at is None else at
    return {"t": "msg", "id": f"{'in' if lane == 'incoming' else 'out'}:{i}", "lane": lane, "utt": i,
            "order": order, "at": start, "end": None if end is None else start + 1.5 + end, "state": state,
            "text": text, "src": src or text.upper(), "sent": None, "untranslated": False,
            "parts": parts or [[0, spk, name, "#06D6A0" if spk else None]], "questions": questions or []}


# ---------------------------------------------------------------- the window's model


def test_typing_then_final_then_refined_updates_in_place() -> None:
    m = ChatModel()
    assert m.apply(msg(1, 1, "typing", "Hello, how", end=None))
    first = m.turns()
    assert len(first) == 1 and first[0].state == "typing"
    assert m.apply(msg(1, 1, "final", "Hello, how are you?"))
    assert not m.apply(msg(1, 1, "final", "Hello, how are you?"))  # the same message again: nothing to redraw
    assert m.apply(msg(1, 1, "refined", "Hi, how are you doing?"))
    turns = m.turns()
    assert len(turns) == 1 and turns[0].key == first[0].key  # the same block, rewritten in place
    assert turns[0].state == "refined" and turns[0].segments[0].text == "Hi, how are you doing?"


def test_a_message_keeps_its_place_when_updated_late() -> None:
    m = ChatModel()
    m.apply(msg(1, 1, "final", "first", spk=1))
    m.apply(msg(1, 2, "final", "mine", lane="outgoing"))
    m.apply(msg(2, 3, "final", "third", spk=1))
    late = msg(1, 1, "refined", "first, refined", spk=1)
    late["order"], late["at"] = 99, 999.0  # a re-sent message cannot move
    m.apply(late)
    assert [t.segments[0].text for t in m.turns()] == ["first, refined", "mine", "third"]


def test_one_block_per_turn_split_by_speaker_lane_and_long_silence() -> None:
    m = ChatModel(turn_gap_sec=10)
    m.apply(msg(1, 1, "final", "One.", spk=1, at=0))
    m.apply(msg(2, 2, "final", "Two.", spk=1, at=3))  # same voice, short pause: same block
    m.apply(msg(3, 3, "final", "Unknown yet.", spk=None, at=6))  # voice not measured: continues
    m.apply(msg(4, 4, "final", "Other voice.", spk=2, at=9))
    m.apply(msg(1, 5, "final", "Me.", lane="outgoing", at=12))
    m.apply(msg(5, 6, "final", "Back to two.", spk=2, at=14))
    m.apply(msg(6, 7, "final", "After a long silence.", spk=2, at=40))
    turns = m.turns()
    assert [[s.text for s in t.segments] for t in turns] == [
        ["One.", "Two.", "Unknown yet."], ["Other voice."], ["Me."], ["Back to two."], ["After a long silence."]]
    assert [t.mine for t in turns] == [False, False, True, False, False]


def test_parallel_lanes_keep_the_order_of_first_sight() -> None:
    m = ChatModel()
    m.apply(msg(7, 1, "typing", "they start", spk=1, end=None))
    m.apply(msg(3, 2, "typing", "I interrupt", lane="outgoing", end=None))
    m.apply(msg(7, 1, "final", "they start and go on", spk=1))  # their phrase ends after mine began
    m.apply(msg(3, 2, "final", "I interrupt", lane="outgoing"))
    assert [(t.lane, t.segments[0].text) for t in m.turns()] == [
        ("incoming", "they start and go on"), ("outgoing", "I interrupt")]


def test_speaker_change_inside_an_utterance_and_merged_pieces() -> None:
    m = ChatModel()
    text = "I think so. Me too."
    m.apply(msg(1, 1, "final", text, parts=[[0, 1, "Anna", "#06D6A0"], [12, 2, None, "#FFD166"]]))
    m.apply(msg(2, 2, "merged", ""))  # its text is in the previous careful block
    turns = m.turns()
    assert [(t.speaker, t.name, t.segments[0].text.strip()) for t in turns] == [
        (1, "Anna", "I think so."), (2, None, "Me too.")]
    assert turns[0].src and not turns[1].src  # the original is shown once, with the first part


def test_originals_per_message_and_global_and_removal() -> None:
    m = ChatModel()
    m.apply(msg(1, 1, "final", "a", spk=1))
    m.apply(msg(2, 2, "final", "b", spk=2))
    k1, k2 = (t.key for t in m.turns())
    assert m.toggle_original(k1) is True
    assert [t.show_original for t in m.turns()] == [True, False]
    m.set_show_originals(True)
    assert [t.show_original for t in m.turns()] == [True, True]
    assert m.toggle_original(k2) is False
    assert [t.show_original for t in m.turns()] == [True, False]
    assert m.apply({"t": "msg_remove", "id": "in:2"})
    assert len(m.turns()) == 1


def test_questions_are_highlighted_and_colours_stay_readable() -> None:
    m = ChatModel()
    m.apply(msg(1, 1, "final", "Fine. Where do you work?", questions=[[6, 24]]))
    turn = m.turns()[0]
    assert turn.question
    html = turn_html(turn, Palette.of(dark=True))
    assert "Where do you work?</span>" in html and "#8FD3FF" in html and "#FFE45C" in html
    assert readable("#FFE45C", dark=False) != "#FFE45C"  # yellow on white is darkened


def test_html_is_escaped() -> None:
    m = ChatModel()
    m.apply(msg(1, 1, "final", "<b>bold</b> & co"))
    assert "&lt;b&gt;bold&lt;/b&gt; &amp; co" in turn_html(m.turns()[0], Palette.of(dark=False))


# ---------------------------------------------------------------- the core's feed


def make_feed(**cfg: Any) -> tuple[SubtitleStore, ChatFeed, list[dict[str, Any]], list[dict[str, Any]]]:
    overlay: list[dict[str, Any]] = []
    chat: list[dict[str, Any]] = []
    cfg.setdefault("overlay", {"incoming": {"scope": "utterance"}})
    store = SubtitleStore(Config(**cfg), overlay.append, Clock())
    feed = ChatFeed(store, store.cfg, chat.append, wall=Clock(1_760_000_000.0))
    store.on_change = feed.changed
    store.on_removed = feed.removed
    return store, feed, overlay, chat


def mt(lane: str, utt: int, rev: int, text: str, final: bool = False, **kw: Any) -> MtResult:
    return MtResult(lane, utt, rev, text, final, "local", **kw)  # type: ignore[arg-type]


def msgs(chat: list[dict[str, Any]], mid: str) -> list[dict[str, Any]]:
    return [m for m in chat if m.get("t") == "msg" and m["id"] == mid]


def test_feed_sends_nothing_before_it_is_switched_on_and_only_new_speech_after() -> None:
    store, feed, _ov, chat = make_feed()
    store.on_asr(AsrPartial("incoming", 1, "Old phrase", 3, 0.0))
    store.on_mt(mt("incoming", 1, 1, "Old translation", final=True))
    assert chat == []
    feed.start()
    store.on_asr(AsrPartial("incoming", 2, "New", 3, 1.0))
    assert {m["id"] for m in chat} == {"in:2"}
    assert feed.snapshot()[0]["t"] == "chat_hello"
    assert [m["id"] for m in feed.snapshot() if m["t"] == "msg"] == ["in:2"]


def test_feed_partial_final_refined_with_a_stable_id_and_order() -> None:
    store, feed, _ov, chat = make_feed()
    store.refine_enabled = True
    feed.start()
    store.on_asr(AsrPartial("incoming", 5, "How was", 3, 0.0))
    store.on_mt(mt("incoming", 5, 1, "T: how was"))
    store.on_asr(AsrFinal("incoming", 5, "How was your weekend?", 1.0))
    store.on_mt(mt("incoming", 5, 2, "T: how was the weekend?", final=True))
    store.apply_refined("incoming", [5], "T: how was your weekend?")
    seq = msgs(chat, "in:5")
    assert seq[0]["state"] == "typing" and seq[-1]["state"] == "refined"
    assert seq[-1]["text"] == "T: how was your weekend?" and seq[-1]["src"] == "How was your weekend?"
    assert {m["order"] for m in seq} == {1} and len({m["at"] for m in seq}) == 1
    assert seq[-1]["end"] is not None and seq[0]["end"] is None
    assert seq[-1]["questions"]  # a question: marked by the careful pass (DL-68)
    assert len(seq) == len({repr(m) for m in seq})  # never the same message twice in a row


def test_feed_speaker_names_and_removal_of_echo() -> None:
    store, feed, _ov, chat = make_feed()
    feed.start()
    store.on_asr(AsrFinal("incoming", 1, "Hello there", 0.0))
    store.on_mt(mt("incoming", 1, 1, "T: hello", final=True))
    store.set_speaker("incoming", 1, 2)
    store.name_speaker("incoming", 2, "Anna")
    last = msgs(chat, "in:1")[-1]
    assert last["parts"][0][1:3] == [2, "Anna"] and last["parts"][0][3].startswith("#")
    store.on_asr(AsrFinal("outgoing", 4, "Hello there", 0.5))
    store.discard("outgoing", 4)
    assert {"t": "msg_remove", "id": "out:4"} in chat


def test_selfcheck_translates_my_speech_and_refines_it() -> None:
    store, feed, _ov, chat = make_feed(session={"their": "en", "mine": "ru"}, lanes={"outgoing": {"src": "en"}})
    sc = SelfCheck(*store.cfg.selfcheck_langs(), on_change=feed.self_changed)
    assert (sc.src, sc.dst) == ("en", "ru")

    class Tr:
        def __init__(self) -> None:
            self.seen: list[Any] = []

        def on_partial(self, ev: AsrPartial) -> None:
            self.seen.append(ev)

        def on_final(self, ev: AsrFinal) -> None:
            self.seen.append(ev)

    sc.translator = Tr()
    sc.careful = True
    feed.selfcheck = sc
    feed.start()
    ev = AsrPartial("outgoing", 3, "I worked as a", 5, 0.0)
    store.on_asr(ev)
    sc.heard(ev)
    sc.on_mt(mt("outgoing", 3, 1, "T: I worked"))
    assert msgs(chat, "out:3")[-1]["text"] == "T: I worked" and msgs(chat, "out:3")[-1]["state"] == "typing"
    fin = AsrFinal("outgoing", 3, "I worked as a developer.", 1.0)
    store.on_asr(fin)
    sc.heard(fin)
    store.on_mt(mt("outgoing", 3, 2, "I worked as a developer.", final=True))  # en → en for the other side
    assert msgs(chat, "out:3")[-1]["state"] == "typing"  # my own language not there yet
    sc.on_mt(mt("outgoing", 3, 2, "T: I worked as a developer.", final=True, src_text="I worked as a developer."))
    last = msgs(chat, "out:3")[-1]
    assert (last["state"], last["text"], last["src"]) == ("final", "T: I worked as a developer.",
                                                          "I worked as a developer.")
    job = sc.job()
    assert job is not None and job.ids == [3] and job.src == "I worked as a developer."
    sc.apply(job.ids, "T: I was a programmer.")
    assert msgs(chat, "out:3")[-1]["state"] == "refined" and sc.job() is None


def test_selfcheck_shows_my_words_as_is_when_i_speak_the_language_i_read() -> None:
    ru = texts("test_chat")
    assert same_language(ru["ru_worked"], "auto", "ru")
    assert not same_language("I worked as a developer", "auto", "ru")
    assert same_language("anything", "ru-RU", "ru") and not same_language("x", "auto", "de")
    store, feed, _ov, chat = make_feed(lanes={"outgoing": {"src": "auto"}})
    sc = SelfCheck("auto", "ru", feed.self_changed)
    sc.translator = object()  # never called for Russian speech
    feed.selfcheck = sc
    feed.start()
    fin = AsrFinal("outgoing", 1, ru["ru_speech"], 0.0)
    store.on_asr(fin)
    sc.heard(fin)
    store.on_mt(mt("outgoing", 1, 1, "I'll explain in Russian now", final=True))
    last = msgs(chat, msg_id("outgoing", 1))[-1]
    assert (last["state"], last["text"]) == ("final", ru["ru_speech"])
    assert last["sent"] == "I'll explain in Russian now"  # what the other side would get


def test_without_my_lane_the_feed_shows_only_the_other_side() -> None:
    store, feed, _ov, chat = make_feed(session={"outgoing_enabled": False})
    feed.start()
    assert feed.hello()["outgoing"] is False and feed.hello()["selfcheck"] is None
    store.on_asr(AsrFinal("outgoing", 1, "ignored", 0.0))
    assert chat == []


# ---------------------------------------------------------------- the overlay hides and comes back


def visibility(out: list[dict[str, Any]]) -> dict[str, bool]:
    return {m["lane"]: m["visible"] for m in out if m["t"] == "visibility"}


def test_chat_mode_hides_the_overlay_and_restores_it_exactly() -> None:
    store, _feed, out, _chat = make_feed(overlay={"outgoing": {"visible": False}})
    store.share_mode("on")  # a preset that was already on stays as it was
    before = {ln: store._effective(ln) for ln in ("incoming", "outgoing")}
    out.clear()
    store.set_chat_mode(True)
    assert visibility(out) == {"incoming": False, "outgoing": False, "assist": False}
    assert all(m["t"] != "sub" or m["lane"] == "notice" for m in out)
    assert store.state()["chat"] is True
    snap = {m["lane"]: m["visible"] for m in store.snapshot() if m["t"] == "visibility"}
    assert snap["incoming"] is False and snap["outgoing"] is False  # a reconnecting overlay stays hidden
    out.clear()
    store.set_chat_mode(False)
    assert {ln: visibility(out)[ln] for ln in before} == before
    assert store.share_active


def test_chat_mode_can_keep_a_lane_for_the_shared_screen() -> None:
    store, _feed, out, _chat = make_feed()
    store.set_chat_mode(True, {"outgoing"})
    assert visibility(out)["outgoing"] is True and visibility(out)["incoming"] is False


# ---------------------------------------------------------------- settings


def test_chat_settings_and_selfcheck_language() -> None:
    cfg = Config()
    assert cfg.chat.enabled is False and cfg.chat.assist is False and cfg.hotkeys.chat == "<Ctrl><Alt>c"
    assert Config(session={"mine": "uk"}).selfcheck_langs()[1] == "uk"
    assert Config(ui={"language": "de"}, session={"mine": "uk"}).selfcheck_langs()[1] == "de"
    assert Config(chat={"selfcheck_lang": "pl"}).selfcheck_langs()[1] == "pl"
    for bad in ({"selfcheck_lang": "!!"}, {"opacity": 0.1}, {"theme": "neon"}, {"font_px": 3}):
        with pytest.raises(ValueError):
            Config(chat=bad)
    hotkeys = set(Config().hotkeys.model_dump().values())
    assert len(hotkeys) == len(Config().hotkeys.model_dump())  # no two actions on one key


def test_interview_scenario_is_the_conversation_panel_without_suggestions(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("PySide6")
    from callsubs import hardware
    from callsubs.gui.home_cards import SCENARIOS

    monkeypatch.setattr(hardware, "detect", lambda: hardware.Hardware(16, 32.0, "NVIDIA RTX", 8192))
    sc = next(s for s in SCENARIOS if s.id == "interview")
    base = Config(assist={"enabled": True}, lanes={"outgoing": {"dst": "uk"}})
    n = sc.apply(base, "")
    assert n.chat.enabled and not n.chat.assist and not n.assist.enabled
    assert n.session.outgoing_enabled and n.lanes.outgoing.src == "auto" and n.lanes.outgoing.dst == ""
    assert n.mt.refine.enabled and n.speakers.enabled and not n.broadcast.enabled
    assert base.chat.enabled is False  # my settings are not changed in place


# ---------------------------------------------------------------- careful pass: the self-check job source


async def test_refiner_takes_selfcheck_jobs_after_both_lanes() -> None:
    from callsubs.mt.refine import ExtraSource, Refiner

    store, feed, _ov, _chat = make_feed()
    sc = SelfCheck("en", "ru", feed.self_changed)
    sc.careful = True
    st = sc._get(1)
    st.src, st.text, st.final = "I agree.", "T: agree.", True

    class Careful:
        async def translate(self, req: Any) -> Any:
            assert (req.src_lang, req.dst_lang, req.text) == ("en", "ru", "I agree.")
            yield "T: I agree."

    async def idle() -> None:
        return None

    ref = Refiner(store, {}, {}, {}, idle, lambda: False, interval=0.01)
    ref.extra.append(ExtraSource("selfcheck", Careful(), ("en", "ru"), sc.job, sc.apply))  # type: ignore[arg-type]
    task = asyncio.create_task(ref.run())
    for _ in range(50):
        await asyncio.sleep(0.01)
        if st.done:
            break
    task.cancel()
    assert st.refined == "T: I agree." and st.done


# ---------------------------------------------------------------- DL-99: the call's languages, their copy


def test_call_languages_drive_the_lanes_while_the_panel_is_on() -> None:
    base = {"session": {"mine": "ru", "their": "auto", "their_default": "en"}}
    off = Config(**base)  # type: ignore[arg-type]
    assert off.chat_langs() is None and off.lane_langs("outgoing") == ("ru", "en")  # the panel off: as before
    on = Config(**base, chat={"enabled": True})  # type: ignore[arg-type]
    assert (on.chat.their_lang, on.chat.dialogue_lang, on.chat.my_lang) == ("es-ar", "en", "")
    assert on.lane_langs("incoming") == ("en", "ru") and on.lane_langs("outgoing") == ("en", "es-ar")
    assert on.selfcheck_langs() == ("en", "ru") and on.theirs_langs() == ("en", "es-ar")
    native = Config(**base, chat={"enabled": True, "native": True, "my_lang": "uk"})  # type: ignore[arg-type]
    assert native.lane_langs("incoming") == ("es-ar", "uk") and native.lane_langs("outgoing") == ("uk", "es-ar")
    assert native.selfcheck_langs() == ("uk", "uk") and native.theirs_langs() == ("es-ar", "es-ar")
    auto = Config(**base, chat={"enabled": True, "dialogue_lang": "auto"})  # type: ignore[arg-type]
    assert auto.lane_langs("incoming")[0] == "auto"
    for bad in ({"their_lang": "auto"}, {"their_lang": ""}, {"my_lang": "auto"}, {"dialogue_lang": "x y"}):
        with pytest.raises(ValueError):
            Config(chat=bad)


def test_language_helpers_for_regional_variants() -> None:
    from callsubs.mt import languages

    assert languages.same("es-ar", "es") and languages.same("ru", "ru-RU") and not languages.same("auto", "en")
    assert "Argentina" in languages.name("es-ar") and languages.name("es") == "Spanish"
    assert languages.hymt2_name("es-ar") == "Spanish" and languages.hymt2_name("zh-hant") == "Traditional Chinese"


def make_their_feed() -> tuple[SubtitleStore, ChatFeed, list[dict[str, Any]]]:
    out: list[dict[str, Any]] = []
    cfg = Config(overlay={"incoming": {"scope": "utterance"}}, chat={"enabled": True})  # type: ignore[arg-type]
    store = SubtitleStore(cfg, lambda m: None, Clock())
    feed = ChatFeed(store, cfg, out.append, wall=Clock(1_760_000_000.0), role="their")
    store.on_change = feed.changed
    store.on_removed = feed.removed
    return store, feed, out


def test_their_feed_shows_their_speech_as_theirs_and_mine_in_their_language() -> None:
    store, feed, out = make_their_feed()
    sc = SelfCheck("en", "es-ar", feed.self_changed, lane="incoming")

    class Tr:
        def on_partial(self, ev: AsrPartial) -> None: ...
        def on_final(self, ev: AsrFinal) -> None: ...

    sc.translator = Tr()
    feed.selfcheck = sc
    feed.geometry = {"x": 1, "y": 2, "width": 300, "height": 500}
    feed.start()
    hello = feed.hello()
    assert hello["role"] == "their" and hello["selfcheck"] is None
    assert hello["style"]["show_originals"] is False and hello["style"]["geometry"]["width"] == 300
    fin = AsrFinal("incoming", 7, "Where did you work?", 0.0)
    store.on_asr(fin)
    sc.heard(fin)
    store.on_mt(mt("incoming", 7, 1, "T: my-language text", final=True))  # what I read: not for them
    sc.on_mt(mt("incoming", 7, 1, "S: their-language text", final=True, src_text="Where did you work?"))
    own = [m for m in out if m.get("id") == "out:7"]
    assert own and own[-1]["lane"] == "outgoing" and own[-1]["text"] == "S: their-language text"
    assert own[-1]["sent"] is None  # what I read is never shown to them
    store.on_asr(AsrFinal("outgoing", 3, "At a bank.", 1.0))
    store.on_mt(mt("outgoing", 3, 1, "T: at a bank, in their language", final=True))
    mine = [m for m in out if m.get("id") == "in:3"]
    assert mine[-1]["lane"] == "incoming" and mine[-1]["text"] == "T: at a bank, in their language"
    assert mine[-1]["parts"] == [[0, None, None, None]] and mine[-1]["questions"] == []
    feed.notice("CallSubs · ready")
    assert not any(m.get("t") == "notice" for m in out)  # my status lines are not theirs
    store.discard("outgoing", 3)
    assert {"t": "msg_remove", "id": "in:3"} in out


def test_language_hint_changes_in_the_next_pause() -> None:
    import numpy as np

    from callsubs.audio.vad import EnergyVad
    from callsubs.segment import PipelineParams, SpeechPipeline
    from tests.fakes import FakeASR, tone_bursts

    class LangASR(FakeASR):
        def set_language(self, language: str) -> bool:
            self.language = language
            return True

    asr = LangASR(lag_sec=0.1)
    pipe = SpeechPipeline("incoming", asr, EnergyVad(-40), PipelineParams(pause_ms=400))
    pcm = tone_bursts([(0.3, 1.5), (3.0, 4.0)], total=5.0)
    finals: list[AsrFinal] = []
    for i in range(0, pcm.size, 320):
        blk = pcm[i:i + 320].astype(np.float32)
        t = (i + blk.size) / 16000
        if abs(t - 1.0) < 0.01:
            pipe.set_language("es-ar")  # mid-phrase: the phrase keeps its language
            resets = asr.reset_count
        finals += [e for e in pipe.process(blk, t) if isinstance(e, AsrFinal) and e.revision == 0]
        if abs(t - 1.2) < 0.01:
            assert asr.language == "en" and asr.reset_count == resets
    assert asr.language == "es-ar" and asr.reset_count == resets + 1
    assert len(finals) == 2 and finals[1].text


async def test_translator_switched_into_the_readers_language_shows_the_speech_as_is() -> None:
    from callsubs.mt.scheduler import LaneTranslator, SchedParams, TranslatorSet

    class Never:
        name = "local"

        async def translate(self, req: Any) -> Any:
            raise AssertionError("no translation into the same language")
            yield ""

    out: list[MtResult] = []
    lt = LaneTranslator("incoming", "en", "ru", TranslatorSet(Never(), Never()), out.append,  # type: ignore[arg-type]
                        SchedParams(final_timeout_sec=0.5))
    lt.set_langs("ru", "ru-RU")
    assert lt.passthrough
    task = asyncio.create_task(lt.run())
    lt.on_partial(AsrPartial("incoming", 1, "Hello", 5, 0.0))
    lt.on_final(AsrFinal("incoming", 1, "Hello there.", 0.5))
    await asyncio.sleep(0.05)
    task.cancel()
    assert out[-1].final and out[-1].text == "Hello there."
    lt.set_langs("es-ar", "ru")
    assert not lt.passthrough and (lt.src, lt.dst) == ("es-ar", "ru")


async def test_refiner_skips_pieces_already_in_the_readers_language() -> None:
    from callsubs.mt.refine import Refiner

    store, _feed, _ov, _chat = make_feed()
    store.refine_enabled = True
    store.refine_lanes = {"incoming"}
    store.on_asr(AsrFinal("incoming", 1, "Done.", 0.0))
    store.on_mt(mt("incoming", 1, 1, "Done.", final=True))

    class Never:
        async def translate(self, req: Any) -> Any:
            raise AssertionError("not called")
            yield ""

    async def idle() -> None:
        return None

    ref = Refiner(store, {"incoming": Never()}, {"incoming": "local"}, {"incoming": ("ru", "ru")},  # type: ignore[dict-item]
                  idle, lambda: False)
    store.clock.t += 30  # type: ignore[attr-defined]  # settled
    job = store.refine_job("incoming")
    assert job is not None
    await ref._do(job)
    assert store.hist["incoming"][-1].refine_done
