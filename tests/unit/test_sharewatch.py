from __future__ import annotations

import pytest

from callsubs import sharewatch
from callsubs.sharewatch import ShareWatcher, compile_patterns, detect
from tests.textdata import texts

T = texts("test_sharewatch")

PATS = compile_patterns()


@pytest.mark.parametrize("title", [
    "meet.google.com is sharing your screen.",
    "zoom.us is sharing a window.",
    "Firefox — Sharing Indicator",
    "zoom_share_statusbar_window",
    "You are screen sharing",
])
def test_indicator_titles_match(title: str) -> None:
    assert detect(PATS, [title])


@pytest.mark.parametrize("title", [
    "Screen sharing tips - YouTube", "Zoom", "Spotify",
])
def test_ordinary_windows_do_not_match(title: str) -> None:
    assert not detect(PATS, [title])


def test_localised_indicator_title_matches() -> None:
    assert detect(PATS, [T["russian_browser_indicator"]])


def test_localised_ordinary_window_does_not_match() -> None:
    assert not detect(PATS, [T["russian_ordinary_window"]])


def test_extra_patterns_and_wayland_cast() -> None:
    assert detect(compile_patterns([r"^my call app — presenting"]), ["My call app — presenting"])
    assert detect(PATS, [], wayland_cast=True)


class _Done(BaseException):
    pass


async def test_watcher_switches_on_and_off_with_debounce(monkeypatch: pytest.MonkeyPatch) -> None:
    seq = iter([False, True, True, False, True, False, False, False])
    events: list[bool] = []
    w = ShareWatcher(events.append, interval=0)

    def poll() -> bool:
        try:
            return next(seq)
        except StopIteration:
            raise _Done from None

    monkeypatch.setattr(w, "_poll", poll)
    with pytest.raises(_Done):
        await w.run()
    # the single False between Trues is ignored (blinking indicator); two in a row end sharing
    assert events == [True, False]
    _ = sharewatch


async def test_failed_polls_never_end_a_detected_share(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = iter(["on", "err", "err", "err"])
    events: list[bool] = []
    w = ShareWatcher(events.append, interval=0)

    def poll() -> bool:
        try:
            c = next(calls)
        except StopIteration:
            raise _Done from None
        if c == "err":
            raise OSError("X connection lost")
        return True

    monkeypatch.setattr(w, "_poll", poll)
    with pytest.raises(_Done):
        await w.run()
    assert events == [True] and w.sharing
