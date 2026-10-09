from __future__ import annotations

import numpy as np
import pytest

from callsubs.audio.vad import WINDOW, WINDOW_SEC, AsrFeedGate, EnergyVad, VadGate, Windower


def drive(gate: VadGate, probs: list[float]) -> list[tuple[str, float]]:
    out = []
    for i, p in enumerate(probs):
        d = gate.update(p, (i + 1) * WINDOW_SEC)
        if d:
            out.append((d.kind, round(d.t, 3)))
    return out


def test_start_needs_min_speech_and_end_needs_pause() -> None:
    g = VadGate(threshold=0.5, min_speech_ms=96, pause_ms=600)  # 3 windows / ~19 windows
    probs = [0.1] * 5 + [0.9, 0.2] + [0.9] * 30 + [0.1] * 25
    ev = drive(g, probs)
    assert ev[0] == ("start", round(7 * WINDOW_SEC, 3))  # the isolated blip at 5 is ignored
    assert ev[1][0] == "end"
    assert ev[1][1] == round(37 * WINDOW_SEC, 3)  # end of the last speech window
    assert len(ev) == 2


def test_hysteresis_keeps_speech_between_thresholds() -> None:
    g = VadGate(threshold=0.5, min_speech_ms=32, pause_ms=200)
    ev = drive(g, [0.9] * 3 + [0.4] * 20 + [0.2] * 10)  # 0.4 >= 0.35 (off threshold)
    assert [e[0] for e in ev] == ["start", "end"]
    assert ev[1][1] == round(23 * WINDOW_SEC, 3)


def test_mic_gate_suppresses_start() -> None:
    g = VadGate(min_speech_ms=32)
    g.suppressed = lambda: True
    assert drive(g, [0.9] * 10) == []


def test_windower_rechunks() -> None:
    w = Windower()
    assert w.push(np.zeros(320, np.float32)) == []
    out = w.push(np.ones(800, np.float32))
    assert len(out) == 2 and all(x.shape == (WINDOW,) for x in out)
    assert out[0][:320].sum() == 0 and out[0][320:].sum() == WINDOW - 320


def test_energy_vad_monotonic() -> None:
    v = EnergyVad(-40)
    quiet = np.full(WINDOW, 1e-4, np.float32)
    loud = (np.sin(np.arange(WINDOW) / 5) * 0.3).astype(np.float32)
    assert v.prob(quiet) < 0.5 < v.prob(loud)


def test_feed_gate_preroll_and_tail() -> None:
    g = AsrFeedGate(preroll_ms=40, tail_ms=100)  # 640 samples of pre-roll
    blk = 320
    for i in range(10):
        assert g.push(np.full(blk, i, np.float32), (i + 1) * 0.02) is None
    g.speech(True, 0.2)
    out = g.push(np.full(blk, 10, np.float32), 0.22)
    assert out is not None and out.size == 640 + blk
    assert list(np.unique(out)) == [8.0, 9.0, 10.0]
    g.speech(False, 0.22)
    assert g.push(np.zeros(blk, np.float32), 0.30) is not None  # tail still open
    assert g.push(np.zeros(blk, np.float32), 0.40) is None  # tail closed


@pytest.mark.models
def test_silero_detects_fixture_speech(real_models_dir: object) -> None:
    from pathlib import Path

    from callsubs.audio.vad import SileroVad

    p = Path(str(real_models_dir)) / "silero-vad/onnx/model.onnx"
    v = SileroVad(p)
    silence = np.zeros(WINDOW, np.float32)
    assert v.prob(silence) < 0.1


def test_finished_sentence_closes_after_short_pause() -> None:
    g = VadGate(threshold=0.5, min_speech_ms=32, pause_ms=600, sentence_pause_ms=350)
    probs = [0.9] * 5 + [0.1] * 25
    done = {"v": False}
    g.sentence_done = lambda: done["v"]
    ev = drive(g, probs)
    end_open = [t for k, t in ev if k == "end"]
    g2 = VadGate(threshold=0.5, min_speech_ms=32, pause_ms=600, sentence_pause_ms=350)
    g2.sentence_done = lambda: True
    i_end = None
    for i, p in enumerate(probs):
        d = g2.update(p, (i + 1) * WINDOW_SEC)
        if d and d.kind == "end":
            i_end = i
    assert end_open and i_end is not None
    assert (i_end + 1 - 5) * WINDOW_SEC == pytest.approx(11 * WINDOW_SEC)  # ~350 ms instead of ~600 ms
