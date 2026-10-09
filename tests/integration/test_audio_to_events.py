"""WAV → (emulated capture) → VAD → ASR → Segmenter events (TESTING §1, integration)."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from callsubs.audio.vad import EnergyVad
from callsubs.bus import AsrFinal, AsrPartial, SpeechEnd, SpeechStart
from callsubs.segment import PipelineParams, SpeechPipeline
from tests.fakes import FakeASR, tone_bursts

FIX = Path(__file__).parent.parent / "fixtures"


def run(pipe: SpeechPipeline, pcm: np.ndarray) -> list[object]:
    events: list[object] = []
    for i in range(0, pcm.size, 320):
        blk = pcm[i:i + 320].astype(np.float32)
        events += pipe.process(blk, (i + blk.size) / 16000)
    return events


def test_bursts_produce_ordered_partials_and_finals() -> None:
    bursts = [(0.5, 2.5), (3.6, 5.0), (6.0, 9.5)]
    pcm = tone_bursts(bursts, total=11.5)
    asr = FakeASR("Hello there. How are you? Fine thanks, and you my friend? " * 4, lag_sec=0.3)
    pipe = SpeechPipeline("incoming", asr, EnergyVad(-40), PipelineParams(pause_ms=600))
    ev = run(pipe, pcm)
    kinds = [type(e).__name__ for e in ev]
    starts = [e.t for e in ev if isinstance(e, SpeechStart)]
    ends = [e.t for e in ev if isinstance(e, SpeechEnd)]
    assert len(starts) == 3 and len(ends) == 3
    for (s, e), st, en in zip(bursts, starts, ends, strict=True):
        assert abs(st - s) < 0.1 and abs(en - e) < 0.1
    finals = [e for e in ev if isinstance(e, AsrFinal) and e.revision == 0]
    assert [f.utt_id for f in finals] == [1, 2, 3]
    assert all(f.text for f in finals)
    # every partial belongs to the currently open utterance and precedes its final
    for f in finals:
        idx_final = ev.index(f)
        ps = [i for i, e in enumerate(ev) if isinstance(e, AsrPartial) and e.utt_id == f.utt_id]
        assert ps and max(ps) < idx_final
    # the full script is covered exactly once across finals (+ late-tail revisions)
    last_text = {}
    for e in ev:
        if isinstance(e, AsrFinal):
            last_text[e.utt_id] = e.text
    joined = " ".join(last_text[k] for k in sorted(last_text)).split()
    assert joined == asr.words[: len(joined)]
    assert kinds.index("SpeechStart") < kinds.index("AsrPartial")


def test_long_silence_resets_continuous_stream() -> None:
    pcm = tone_bursts([(0.5, 2.0), (8.0, 9.0)], total=10)
    asr = FakeASR(lag_sec=0.2)
    p = PipelineParams(reset_after_silence_sec=3.0, reset_min_stream_sec=1.0)
    pipe = SpeechPipeline("outgoing", asr, EnergyVad(-40), p)
    ev = run(pipe, pcm)
    assert asr.reset_count == 1
    finals = [e for e in ev if isinstance(e, AsrFinal) and e.revision == 0]
    assert len(finals) == 2 and finals[1].text  # second utterance recognised after reset
    # silence is not fed to ASR: only bursts + pre-roll + tail
    assert asr.fed_sec < 1.5 + 1.0 + 2 * (0.2 + 1.5) + 0.2


def test_non_continuous_backend_finalizes_and_resets_per_utterance() -> None:
    pcm = tone_bursts([(0.5, 2.0), (3.0, 4.0)], total=5.5)
    asr = FakeASR(continuous=False, lag_sec=0.0)
    pipe = SpeechPipeline("incoming", asr, EnergyVad(-40))
    ev = run(pipe, pcm)
    assert asr.reset_count == 2
    assert [e.utt_id for e in ev if isinstance(e, AsrFinal)] == [1, 2]


def test_partials_can_be_disabled_for_degraded_outgoing() -> None:
    pipe = SpeechPipeline("outgoing", FakeASR(), EnergyVad(-40))
    pipe.partials_enabled = False
    ev = run(pipe, tone_bursts([(0.5, 2.5)], total=4))
    assert not any(isinstance(e, AsrPartial) for e in ev)
    assert any(isinstance(e, AsrFinal) for e in ev)


def _load(p: Path) -> np.ndarray:
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


@pytest.mark.models
@pytest.mark.parametrize("lang", ["en", "ru"])
def test_silero_segments_match_fixture_marks(lang: str, real_models_dir: Path) -> None:
    from callsubs.audio.vad import SileroVad

    wavs = sorted((FIX / lang).glob("*.wav"))
    if not wavs:
        pytest.skip("fixtures not generated: scripts/make_fixtures.py")
    for wav in wavs:
        marks = json.loads(wav.with_suffix(".json").read_text())
        pipe = SpeechPipeline("incoming", FakeASR(), SileroVad(real_models_dir / "silero-vad/onnx/model.onnx"))
        ev = run(pipe, _load(wav))
        starts = [e.t for e in ev if isinstance(e, SpeechStart)]
        ends = [e.t for e in ev if isinstance(e, SpeechEnd)]
        checked, hits = 0, 0
        for i, m in enumerate(marks):
            gap_before = m["start"] - marks[i - 1]["end"] if i else 9.0
            gap_after = marks[i + 1]["start"] - m["end"] if i + 1 < len(marks) else 9.0
            # pauses shorter than pause_ms + Silero decay (~0.3 s) legitimately merge utterances
            if gap_before >= 1.0:
                checked += 1
                hits += any(abs(s - m["start"]) < 0.35 for s in starts)
            if gap_after >= 1.0:
                checked += 1
                hits += any(abs(e - m["end"]) < 0.6 for e in ends)
        # marks come from an energy threshold: a loud non-speech lead-in (e.g. en/dialog_02, 0.5–1.4 s)
        # is marked as speech while Silero correctly ignores it — allow the odd outlier
        assert checked >= 3 and hits / checked >= 0.9, (wav.name, hits, checked, starts, ends)


def test_stream_is_bounded_without_long_pauses() -> None:
    """Speech with only 1.2 s pauses for 40 s: the stream must still be reset (DL-27)."""
    bursts = [(0.5 + i * 3.2, 2.5 + i * 3.2) for i in range(12)]
    pcm = tone_bursts(bursts, total=40)
    asr = FakeASR(lag_sec=0.2)
    p = PipelineParams(reset_after_silence_sec=3.0, reset_min_stream_sec=5.0, reset_force_stream_sec=10.0)
    pipe = SpeechPipeline("incoming", asr, EnergyVad(-40), p)
    ev = run(pipe, pcm)
    assert asr.reset_count >= 2
    finals = [e for e in ev if isinstance(e, AsrFinal) and e.revision == 0]
    assert len(finals) == 12 and all(f.text for f in finals)


def test_sentence_end_finalises_earlier_than_open_phrase() -> None:
    """Same audio, same pause: a recognised '.' at the end closes the utterance ~0.25 s earlier."""
    pcm = tone_bursts([(0.5, 2.0)], total=3.5)

    def end_time(script: str) -> float:
        pipe = SpeechPipeline("incoming", FakeASR(script, lag_sec=0.0, word_sec=0.25), EnergyVad(-40),
                              PipelineParams(pause_ms=600, sentence_pause_ms=350))
        for i in range(0, pcm.size, 320):
            for e in pipe.process(pcm[i:i + 320].astype(np.float32), (i + 320) / 16000):
                if isinstance(e, AsrFinal):
                    return (i + 320) / 16000
        raise AssertionError("no final")

    sentence = end_time("one two three four five six.")
    open_phrase = end_time("one two three four five six and")
    assert open_phrase - sentence == pytest.approx(0.25, abs=0.07)
