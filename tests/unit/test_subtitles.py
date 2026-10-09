from __future__ import annotations

from typing import Any

from callsubs.bus import AsrFinal, AsrPartial, MtResult
from callsubs.config import Config
from callsubs.subtitles import SubtitleStore


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def make(**cfg: Any) -> tuple[SubtitleStore, list[dict[str, Any]], Clock]:
    out: list[dict[str, Any]] = []
    clock = Clock()
    # v1 behaviour: one utterance at a time, fading after 6 s of silence
    cfg.setdefault("overlay", {"incoming": {"scope": "utterance"}})
    cfg.setdefault("segment", {"fade_after_sec": 6.0})
    return SubtitleStore(Config(**cfg), out.append, clock), out, clock


def subs(out: list[dict[str, Any]], lane: str = "incoming") -> list[dict[str, Any]]:
    return [m for m in out if m["t"] == "sub" and m["lane"] == lane]


def mt(utt: int, rev: int, text: str, final: bool = False, **kw: Any) -> MtResult:
    return MtResult("incoming", utt, rev, text, final, "local", **kw)


def test_current_then_previous_dimmed_then_fade() -> None:
    st, out, clock = make()
    st.on_asr(AsrPartial("incoming", 1, "Hi, how", 4, 0.0))
    st.on_mt(mt(1, 1, "Привет, как", unstable_from=7))
    st.on_asr(AsrFinal("incoming", 1, "Hi, how are you?", 1.0))
    st.on_mt(mt(1, 3, "Привет, как дела?", final=True))
    last = subs(out)[-1]
    assert last["text"] == "Привет, как дела?" and last["final"] and last["prev"] is None
    assert last["unstable_from"] is None and last["src"] == "Hi, how are you?"
    # next utterance: the finished one moves to "previous"
    st.on_asr(AsrPartial("incoming", 2, "Fine", 0, 2.0))
    last = subs(out)[-1]
    assert last["id"] == 2 and last["prev"] == "Привет, как дела?" and last["text"] == ""
    st.on_asr(AsrFinal("incoming", 2, "Fine", 2.5))
    st.on_mt(mt(2, 4, "Хорошо", final=True))
    clock.t += 5.9
    st.tick()
    assert out[-1]["t"] == "sub"
    clock.t += 0.2
    st.tick()
    assert out[-1] == {"t": "clear", "lane": "incoming"}
    st.on_asr(AsrPartial("incoming", 3, "New", 0, 9.0))
    assert subs(out)[-1]["prev"] is None  # after a clear nothing is "previous"


def test_stale_revisions_and_partials_after_final_are_dropped() -> None:
    st, out, _ = make()
    st.on_mt(mt(1, 5, "B", final=True))
    st.on_mt(mt(1, 4, "A-older"))
    st.on_mt(mt(1, 6, "C-partial-after-final"))
    assert [m["text"] for m in subs(out)] == ["B"]
    st.on_mt(mt(1, 7, "B refined", final=True))  # a newer final (Claude) wins
    assert subs(out)[-1]["text"] == "B refined"


def test_late_refinement_updates_previous_line() -> None:
    st, out, _ = make()
    st.on_mt(mt(1, 1, "local final", final=True))
    st.on_asr(AsrPartial("incoming", 2, "next", 0, 1.0))
    st.on_mt(mt(1, 3, "claude final", final=True))
    assert subs(out)[-1]["prev"] == "claude final" and subs(out)[-1]["id"] == 2


def test_outgoing_has_no_previous_line_and_label() -> None:
    st, out, _ = make()
    st.on_mt(MtResult("outgoing", 1, 1, "Hello", True, "local"))
    st.on_mt(MtResult("outgoing", 2, 2, "Bye", False, "local"))
    last = subs(out, "outgoing")[-1]
    assert last["prev"] is None and last["label"] == "EN ⟵ RU"
    assert subs(out)[:1] == []


def test_noise_utterance_does_not_replace_previous() -> None:
    st, out, _ = make()
    st.on_mt(mt(1, 1, "said something", final=True))
    n = len(out)
    st.on_asr(AsrFinal("incoming", 2, "", 1.0))
    st.on_mt(mt(2, 2, "", final=True))
    assert len(out) == n and st.cur["incoming"] is not None and st.cur["incoming"].id == 1
    st.cur["incoming"].asr_final = True
    st.clock.t += 10  # type: ignore[attr-defined]
    st.tick()
    assert out[-1] == {"t": "clear", "lane": "incoming"}  # the real utterance still fades


def test_untranslated_flag_passes_through() -> None:
    st, out, _ = make()
    st.on_mt(mt(1, 1, "original text", final=True, untranslated=True))
    assert subs(out)[-1]["untranslated"]


def test_toggle_and_disabled_lane() -> None:
    st, out, _ = make(session={"outgoing_enabled": False})
    assert st.toggle("incoming") is False
    assert out[-1] == {"t": "visibility", "lane": "incoming", "visible": False}
    st.set_visible("outgoing", True)
    assert out[-1]["visible"] is False  # disabled lane can't be shown


def test_share_mode_one_monitor_hides_incoming_and_restores() -> None:
    st, out, _ = make()
    st.monitors = [{"name": "eDP-1", "primary": True}]
    assert st.share_mode("on")
    assert {"t": "visibility", "lane": "incoming", "visible": False} in out
    assert st.views["outgoing"].visible
    out.clear()
    assert not st.share_mode("toggle")
    assert {"t": "visibility", "lane": "incoming", "visible": True} in out


def test_share_mode_two_monitors_moves_incoming() -> None:
    st, out, _ = make()
    st.monitors = [{"name": "DP-1", "primary": True}, {"name": "HDMI-A-1", "primary": False}]
    st.share_mode("on")
    pl = [m for m in out if m["t"] == "placement" and m["lane"] == "incoming"]
    assert pl[-1]["monitor"] == "HDMI-A-1" and st.views["incoming"].visible
    st.share_mode("off")
    assert st.views["incoming"].monitor == "focused"


def test_share_mode_explicit_move_to_missing_monitor_hides() -> None:
    st, _out, _ = make(share_mode={"incoming": "move:DP-9"})
    st.monitors = [{"name": "DP-1", "primary": True}]
    st.share_mode("on")
    assert not st.views["incoming"].visible


def test_snapshot_and_discard() -> None:
    st, out, _ = make()
    st.on_mt(mt(1, 1, "first", final=True))
    st.on_mt(mt(2, 2, "echo of the other side"))
    st.discard("incoming", 2)
    assert subs(out)[-1]["text"] == "first"
    snap = st.snapshot()
    assert snap[0]["t"] == "hello" and snap[0]["lanes"]["incoming"]["color"] == "#FFE45C"
    assert any(m["t"] == "sub" for m in snap) and snap[-1]["t"] == "status"
