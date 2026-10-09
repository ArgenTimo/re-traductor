from __future__ import annotations

from callsubs.health import Health


def test_slow_translation_turns_outgoing_partials_off_and_back() -> None:
    calls: list[tuple[str, bool]] = []
    states: list[tuple[str, str]] = []
    h = Health(lambda s, m: states.append((s, m)), lambda ln, on: calls.append((ln, on)))
    h.mt_times("incoming", [], [200, 250, 230])
    assert calls == [] and not h.mt_slow
    h.mt_times("incoming", [], [2600, 2400, 3000, 2900, 2500])
    assert h.mt_slow and calls == [("outgoing", False)]
    assert states[-1][0] == "degraded"
    h.mt_times("incoming", [], [300] * 8)
    assert not h.mt_slow and calls[-1] == ("outgoing", True)
    assert states[-1] == ("ok", "")


def test_asr_degradation_and_slow_mt_do_not_undo_each_other() -> None:
    calls: list[tuple[str, bool]] = []
    t = [0.0]
    h = Health(lambda s, m: None, lambda ln, on: calls.append((ln, on)), clock=lambda: t[0])
    h.mt_times("incoming", [], [3000] * 5)  # MT slow → off
    h.update_load("outgoing", 2000, 0.9, 0)  # ASR behind → (already) off
    for i in range(3):  # ASR recovers for > 10 s …
        t[0] = 20.0 * (i + 1)
        h.update_load("outgoing", 100, 0.2, 0)
    assert calls[-1] == ("outgoing", False)  # … but MT is still slow: partials stay off
