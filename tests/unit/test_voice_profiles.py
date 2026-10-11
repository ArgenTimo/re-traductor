"""Voice calibration profiles (voice_profiles.py) and the clone engine's request shape."""

from __future__ import annotations

import os

import numpy as np
import pytest

from callsubs import voice_profiles as vp
from callsubs.config import Config
from tests.textdata import texts

T = texts("test_voice_profiles")


def _speech(seconds: float, rate: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_save_list_and_delete_a_voice() -> None:
    pcm = np.concatenate([np.zeros(16000, np.float32), _speech(6.0), np.zeros(16000, np.float32)])
    p = vp.save_profile(T["voice_name"], pcm, 16000, "  Hello, it is me.  ", "ru", "mic")
    assert p.text == "Hello, it is me." and p.lang == "ru" and 5.9 <= p.seconds <= 6.5  # silence trimmed
    pcm2, rate = vp.read_wav(p.wav)
    assert rate == vp.RATE and abs(float(np.sqrt(np.mean(pcm2 ** 2))) - 0.1) < 0.02  # normalised
    assert oct(os.stat(p.dir).st_mode & 0o777) == "0o700" and oct(os.stat(p.wav).st_mode & 0o777) == "0o600"
    assert [x.name for x in vp.list_profiles()] == [T["voice_name"]]
    vp.delete_profile(T["voice_name"])
    assert vp.list_profiles() == []


def test_bad_name_and_too_short_sample() -> None:
    with pytest.raises(ValueError):
        vp.save_profile("../escape", _speech(6), 16000, "x", "ru", "mic")
    with pytest.raises(ValueError, match="shorter"):
        vp.save_profile("short", _speech(1.5), 16000, "x", "ru", "mic")


def test_best_collected_clip_joins_recent_samples() -> None:
    from callsubs.voice_samples import VoiceCollector

    vc = VoiceCollector("ru")
    for i in range(4):
        vc.feed(np.zeros(1600, np.float32))
        vc.start(i, 0.0)
        vc.feed(_speech(4.0))
        assert vc.finish(i, f"phrase {i}", 0.0) is not None
    clip = vp.best_collected_clip("ru", target_sec=8.0)
    assert clip is not None
    pcm, rate, text = clip
    assert 8.0 <= len(pcm) / rate <= 10.5 and text == "phrase 2 phrase 3"
    assert vp.best_collected_clip("de") is None


def test_clone_engine_choice() -> None:
    from callsubs.tts.clone import CloneEngine
    from callsubs.tts.engines import create

    cfg = Config(dub={"outgoing": {"enabled": True, "engine": f"clone:{T['voice_name']}"}})  # type: ignore[arg-type]
    eng = create(cfg, "outgoing", "en")
    assert isinstance(eng, CloneEngine) and eng.voice == T["voice_name"] and eng.lang == "en"


def test_clone_worker_requires_the_token_and_refuses_browsers_and_foreign_hosts() -> None:
    import threading

    import httpx

    from callsubs.tts.clone_worker import make_server

    class FakeCloner:
        load_sec = 1.0

        def speak(self, voice: str, text: str, lang: str, speed: float) -> tuple[np.ndarray, int]:
            return np.zeros(240, np.float32), 24000

    srv = make_server(FakeCloner(), "s3cret")
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/v1/audio/speech"
    body = {"input": "hi", "voice": "me"}
    try:
        assert httpx.post(url, json=body).status_code == 401
        assert httpx.post(url, json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401
        good = {"Authorization": "Bearer s3cret"}
        assert httpx.post(url, json=body, headers={**good, "Origin": "https://evil.example"}).status_code == 403
        assert httpx.post(url, json=body, headers={**good, "Host": "evil.example"}).status_code == 403
        r = httpx.post(url, json=body, headers=good)
        assert r.status_code == 200 and r.content[:4] == b"RIFF"
    finally:
        srv.shutdown()
