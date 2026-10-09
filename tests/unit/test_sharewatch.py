from __future__ import annotations

import pytest

from callsubs import sharewatch
from callsubs.sharewatch import ShareWatcher, compile_patterns, detect

PATS = compile_patterns()


@pytest.mark.parametrize("title", [
    "meet.google.com is sharing your screen.",
    "zoom.us is sharing a window.",
    "Сайт meet.google.com показывает ваш экран",
    "Firefox — Sharing Indicator",
    "zoom_share_statusbar_window",
    "You are screen sharing",
])
def test_indicator_titles_match(title: str) -> None:
    assert detect(PATS, [title])


@pytest.mark.parametrize("title", [
    "Screen sharing tips - YouTube", "Как показать экран другу — Google Search", "Zoom", "Spotify",
])
def test_ordinary_windows_do_not_match(title: str) -> None:
    assert not detect(PATS, [title])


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
