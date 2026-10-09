"""Contract tests every StreamingASR must pass (TESTING §1). Real backends are @models."""

from __future__ import annotations

import json
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from callsubs import asr as asr_mod
from callsubs.asr.base import ASRUpdate, StreamingASR, stable_prefix_rnnt
from callsubs.config import Config
from tests.fakes import FakeASR, tone_bursts

FIX = Path(__file__).parent.parent / "fixtures"
MODELS = Path.home() / ".local/share/callsubs/models"


def _sherpa(lang: str) -> StreamingASR:
    from callsubs.asr.sherpa_nemotron import SherpaNemotronASR

    d = MODELS / "nemotron-3.5-320ms-int8"
    if not (d / "encoder.int8.onnx").exists():
        pytest.skip("nemotron model not downloaded")
    return SherpaNemotronASR(d, lang, 4)


def _whisper(lang: str) -> StreamingASR:
    pytest.importorskip("faster_whisper")
    from callsubs.asr.whisper_chunked import WhisperChunkedASR

    d = MODELS / "whisper-large-v3-turbo"
    if not (d / "model.bin").exists():
        pytest.skip("whisper model not downloaded")
    return WhisperChunkedASR(d, lang, 8)


def _fake(lang: str) -> StreamingASR:
    return FakeASR("the quick brown fox jumps over the lazy dog " * 20, language=lang)


BACKENDS: list[object] = [
    pytest.param(_fake, id="fake"),
    pytest.param(_sherpa, id="sherpa-nemotron", marks=pytest.mark.models),
    pytest.param(_whisper, id="whisper-chunked", marks=pytest.mark.models),
]


def feed(a: StreamingASR, pcm: np.ndarray, step: int = 5120) -> list[ASRUpdate]:
    ups = []
    for i in range(0, pcm.size, step):
        a.accept(pcm[i:i + step].astype(np.float32))
        u = a.poll()
        if u is not None:
            ups.append(u)
    return ups


@pytest.mark.parametrize("factory", BACKENDS)
def test_protocol_shape(factory: Callable[[str], StreamingASR]) -> None:
    a = factory("en")
    assert isinstance(a, StreamingASR)
    assert a.sample_rate == 16000 and a.language == "en" and isinstance(a.continuous, bool)
    ups = feed(a, tone_bursts([(0.2, 2.0)], total=2.5))
    for u in ups:
        assert 0 <= u.stable_len <= len(u.text)
    assert isinstance(a.finalize(), str)
    assert a.realtime_factor() >= 0
    a.reset()
    assert a.finalize() == ""
    u = a.poll()
    assert u is None or u.text == ""


def _fixture_clip(lang: str) -> tuple[np.ndarray, str]:
    wavs = sorted((FIX / lang).glob("*.wav"))
    if not wavs:
        pytest.skip("fixtures not generated")
    marks = json.loads(wavs[0].with_suffix(".json").read_text())
    with wave.open(str(wavs[0])) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    m = marks[0]
    clip = pcm[int(m["start"] * 16000): int((m["end"] + 0.8) * 16000)]
    return clip, m["text"]


@pytest.mark.models
@pytest.mark.parametrize("factory", BACKENDS[1:])
@pytest.mark.parametrize("lang", ["en", "ru"])
def test_recognises_fixture_sentence(factory: Callable[[str], StreamingASR], lang: str) -> None:
    from callsubs.bench import wer

    a = factory(lang)
    clip, ref = _fixture_clip(lang)
    ups = feed(a, np.concatenate([clip, np.zeros(16000, np.float32)]))
    text = a.finalize()
    assert ups, "no partial results"
    assert wer(ref, text) < 0.35, (ref, text)
    # partial stable prefixes never shrink below what was declared stable before (RNNT) —
    # for whisper the local agreement may move, so only check RNNT
    if a.continuous:
        prev = ""
        for u in ups:
            assert u.text.startswith(prev[: ups[0].stable_len])
            prev = u.text


@pytest.mark.models
def test_sherpa_reset_starts_clean_stream() -> None:
    a = _sherpa("en")
    clip, _ = _fixture_clip("en")
    feed(a, clip)
    assert a.finalize()
    a.reset()
    assert a.finalize() == ""


def test_stable_prefix_rnnt() -> None:
    assert stable_prefix_rnnt("hello wor") == len("hello ")
    assert stable_prefix_rnnt("hello") == 0
    assert stable_prefix_rnnt("") == 0


def test_whisper_local_agreement() -> None:
    from callsubs.asr.whisper_chunked import agreement

    assert agreement("the cat sat", "the cat sits down") == len("the cat")
    assert agreement("", "x") == 0


def test_whisper_chunked_with_fake_model() -> None:
    from callsubs.asr.whisper_chunked import WhisperChunkedASR

    class Seg:
        def __init__(self, t: str) -> None:
            self.text = t

    class Model:
        calls = 0

        def transcribe(self, audio: np.ndarray, **kw: object) -> tuple[list[Seg], None]:
            Model.calls += 1
            n = int(audio.size / 16000 / 0.5)
            return [Seg(" ".join(f"w{i}" for i in range(n)))], None

    a = WhisperChunkedASR(Path("."), "en", model=Model(), step_sec=0.5, max_buffer_sec=4.0)
    assert not a.continuous
    ups = feed(a, np.ones(16000 * 3, np.float32) * 0.1, step=8000)
    assert ups and ups[-1].text.startswith("w0 w1")
    assert ups[-1].stable_len > 0
    feed(a, np.ones(16000 * 3, np.float32) * 0.1, step=8000)  # exceeds max buffer → trimmed
    assert a.finalize().startswith("w0")
    a.reset()
    assert a.finalize() == ""


def test_auto_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs import models
    from callsubs.asr import nemo_gpu, sherpa_nemotron

    monkeypatch.setattr(sherpa_nemotron, "cuda_build", lambda: False)

    monkeypatch.setattr(nemo_gpu, "nemo_installed", lambda: False)
    monkeypatch.setattr(models, "is_installed", lambda name, root=None: name.startswith("nemotron"))
    monkeypatch.setattr(asr_mod, "whisper_available", lambda: True)
    cfg = Config(session={"their": "en", "mine": "ru"})  # type: ignore[arg-type]
    c = asr_mod.select(cfg, "incoming")
    assert (c.backend, c.model) == ("sherpa-nemotron", "nemotron-3.5-320ms-int8")
    # language outside Nemotron → whisper
    cfg = Config(session={"their": "is", "mine": "ru"})  # type: ignore[arg-type]
    assert asr_mod.select(cfg, "incoming").backend == "whisper-chunked"
    # GPU available → nemo-gpu
    monkeypatch.setattr(nemo_gpu, "nemo_installed", lambda: True)
    monkeypatch.setattr(nemo_gpu, "cuda_available", lambda min_free_gb=3.0: True)
    assert asr_mod.select(Config(), "incoming").backend == "nemo-gpu"


def test_auto_selection_missing_models(monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs import models
    from callsubs.asr import nemo_gpu

    monkeypatch.setattr(nemo_gpu, "nemo_installed", lambda: False)
    monkeypatch.setattr(models, "is_installed", lambda name, root=None: False)
    monkeypatch.setattr(asr_mod, "whisper_available", lambda: False)
    with pytest.raises(RuntimeError, match="models download"):
        asr_mod.select(Config(), "incoming")


def test_shared_threads_for_shared_model() -> None:
    cfg = Config()
    ch = asr_mod.AsrChoice("sherpa-nemotron", "nemotron-3.5-320ms-int8", "")
    choices = {ln: ch for ln in ("incoming", "outgoing")}
    assert asr_mod.threads_for(cfg, "outgoing", choices) == 4  # type: ignore[arg-type]
    cfg.session.outgoing_enabled = False
    assert asr_mod.threads_for(cfg, "incoming", choices) == 4  # type: ignore[arg-type]


def test_auto_selects_cuda_when_build_gpu_and_fp32_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs import models
    from callsubs.asr import nemo_gpu, sherpa_nemotron

    monkeypatch.setattr(nemo_gpu, "nemo_installed", lambda: False)
    monkeypatch.setattr(sherpa_nemotron, "cuda_build", lambda: True)
    monkeypatch.setattr(models, "nvidia_ok", lambda: True)
    monkeypatch.setattr(models, "is_installed", lambda name, root=None: name.startswith("nemotron"))
    c = asr_mod.select(Config(), "incoming")
    assert (c.model, c.device) == ("nemotron-3.5-160ms-fp32", "cuda")  # gpu_chunk_ms = 160 when installed
    c = asr_mod.select(Config(asr={"gpu_chunk_ms": 0}), "incoming")  # type: ignore[arg-type]
    assert (c.model, c.device) == ("nemotron-3.5-320ms-fp32", "cuda")
    monkeypatch.setattr(models, "nvidia_ok", lambda: False)  # driver broken → CPU int8
    c = asr_mod.select(Config(), "incoming")
    assert (c.model, c.device) == ("nemotron-3.5-320ms-int8", "cpu")
    cfg = Config(asr={"device": "cpu"})  # type: ignore[arg-type]
    monkeypatch.setattr(models, "nvidia_ok", lambda: True)
    assert asr_mod.select(cfg, "incoming").device == "cpu"
    monkeypatch.setattr(sherpa_nemotron, "cuda_build", lambda: False)
    with pytest.raises(RuntimeError, match="enable-cuda-asr"):
        asr_mod.select(Config(asr={"device": "cuda"}), "incoming")  # type: ignore[arg-type]
