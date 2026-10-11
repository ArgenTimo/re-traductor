from __future__ import annotations

from callsubs.audio.bleed import BleedFilter, tokens
from tests.textdata import texts

T = texts("test_bleed")


def test_echo_within_window_is_suppressed() -> None:
    b = BleedFilter()
    b.heard(1, "We should probably talk to Anna about the budget", start=10.0, end=13.0)
    assert b.is_bleed("we should probably talk to anna about", 11.0, 13.5)
    assert b.suppressed == 1


def test_own_speech_and_old_or_short_matches_pass() -> None:
    b = BleedFilter()
    b.heard(1, "We should probably talk to Anna about the budget", start=10.0, end=13.0)
    assert not b.is_bleed("I think this is a good idea", 11.0, 12.0)  # different words
    assert not b.is_bleed("we should probably talk to anna", 20.0, 22.0)  # outside ±3 s
    assert not b.is_bleed("budget", 11.0, 12.0)  # too short to judge
    assert b.overlap("talk about budget tomorrow maybe", 11, 12) < 0.7


def test_heard_updates_same_utterance() -> None:
    b = BleedFilter()
    b.heard(1, "hello", 0.0, 1.0)
    b.heard(1, "hello there my friend", 0.0, 2.0)
    assert b.is_bleed("hello there friend", 1.0, 2.0)
    assert tokens(T["yolka_input"]) == [T["yolka_folded"]]
