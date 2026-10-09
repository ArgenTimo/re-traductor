from __future__ import annotations

from callsubs.bus import AsrFinal, AsrPartial
from callsubs.segment import Segmenter, SegmentParams, normalize_text


def partials(evs: list[AsrPartial | AsrFinal]) -> list[str]:
    return [e.text for e in evs if isinstance(e, AsrPartial)]


def finals(evs: list[AsrPartial | AsrFinal]) -> list[AsrFinal]:
    return [e for e in evs if isinstance(e, AsrFinal)]


def test_utterance_is_text_since_last_pause_without_asr_reset() -> None:
    s = Segmenter("incoming")
    assert s.speech_start(0.5) == []
    ev = s.text("Hi", 0, 0.9)
    assert partials(ev) == ["Hi"]
    ev = s.text("Hi, how was your", 11, 1.4)
    assert partials(ev) == ["Hi, how was your"]
    assert ev[0].stable_len == len("Hi, how was")
    assert s.text("Hi, how was your", 11, 1.6) == []  # no change → no event
    f = finals(s.speech_end(2.0))
    assert [(x.utt_id, x.text) for x in f] == [(1, "Hi, how was your")]

    # the ASR stream keeps growing; next utterance starts after the offset
    s.speech_start(3.0)
    ev = s.text("Hi, how was your weekend? Great", 30, 3.6)
    assert partials(ev) == ["weekend? Great"]
    f = finals(s.speech_end(4.0))
    assert f[0].utt_id == 2 and f[0].text == "weekend? Great"


def test_late_tail_is_appended_to_closed_final() -> None:
    s = Segmenter("incoming", SegmentParams(late_tail_ms=1000))
    s.speech_start(0.0)
    s.text("We went hiking in the", 15, 1.0)
    assert finals(s.speech_end(1.6))[0].text == "We went hiking in the"
    ev = s.text("We went hiking in the mountains.", 25, 2.2)  # 0.6 s after the final
    f = finals(ev)
    assert len(f) == 1 and f[0].utt_id == 1 and f[0].revision == 1
    assert f[0].text == "We went hiking in the mountains."
    # outside the window: ignored, and not leaked into the next utterance
    assert s.text("We went hiking in the mountains. Um", 30, 4.0) == []
    s.speech_start(4.5)
    ev = s.text("We went hiking in the mountains. Um It was great", 40, 5.0)
    assert partials(ev) == ["It was great"]


def test_forced_cut_at_sentence_boundary_inside_stable_prefix() -> None:
    s = Segmenter("incoming", SegmentParams(max_utt_sec=12, max_words=40))
    s.speech_start(0.0)
    text = "First sentence is here. Second one goes on and on"
    ev = s.text(text, len(text) - 6, 13.0)  # duration exceeded
    f = finals(ev)
    assert [x.text for x in f] == ["First sentence is here."]
    assert partials(ev) == ["Second one goes on and on"]
    assert ev[-1].utt_id == 2
    f = finals(s.speech_end(14.0))
    assert f[0].utt_id == 2 and f[0].text == "Second one goes on and on"


def test_forced_cut_needs_boundary_in_stable_part_then_comma_then_word() -> None:
    s = Segmenter("incoming", SegmentParams(max_utt_sec=12, max_words=5))
    s.speech_start(0.0)
    # sentence end exists only in the unstable tail → no sentence cut; comma in stable part → cut there
    text = "one two, three four five six. seven"
    ev = s.text(text, len("one two, three"), 3.0)
    assert [x.text for x in finals(ev)] == ["one two,"]
    # beyond 2x limits with no punctuation: cut at a stable word boundary
    s2 = Segmenter("incoming", SegmentParams(max_utt_sec=12, max_words=3))
    s2.speech_start(0.0)
    words = "a b c d e f g h"
    ev = s2.text(words, len("a b c d e f"), 2.0)
    assert [x.text for x in finals(ev)] == ["a b c d e"]
    assert partials(ev) == ["f g h"]


def test_no_cut_without_any_boundary_below_double_limit() -> None:
    s = Segmenter("incoming", SegmentParams(max_utt_sec=12, max_words=40))
    s.speech_start(0.0)
    ev = s.text("no punctuation here at all", 10, 13.0)
    assert finals(ev) == []


def test_asr_reset_restarts_offsets() -> None:
    s = Segmenter("outgoing")
    s.speech_start(0)
    s.text("hello there", 5, 1)
    s.speech_end(2)
    s.asr_reset()
    s.speech_start(10)
    assert partials(s.text("new stream", 3, 11)) == ["new stream"]


def test_force_end_closes_and_disables_late_tail() -> None:
    s = Segmenter("incoming")
    s.speech_start(0)
    s.text("abc def", 3, 1)
    assert finals(s.force_end(1.2))[0].text == "abc def"
    assert s.text("abc def ghi", 7, 1.3) == []
    assert not s.in_speech


def test_empty_utterance_gives_empty_final() -> None:
    s = Segmenter("incoming")
    s.speech_start(0)
    f = finals(s.speech_end(1))
    assert f[0].text == ""


def test_normalize_text() -> None:
    assert normalize_text("  hello ,  world ..  ") == "hello, world."
    assert normalize_text(", and then") == "and then"
    assert normalize_text("wait...") == "wait..."
    assert normalize_text("what?? no!!") == "what? no!"
    assert normalize_text("a ,, b") == "a, b"
