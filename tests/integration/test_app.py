"""Whole app with fake ASR/MT and synthetic audio (no models, no PipeWire)."""

from __future__ import annotations

import asyncio
import sys
import time
from typing import Any

import numpy as np
import pytest

from callsubs import app as app_mod
from callsubs.audio.capture import FRAME_SAMPLES, Frame
from callsubs.audio.vad import EnergyVad
from callsubs.config import Config
from callsubs.ipc import control_request
from callsubs.mt import hybrid
from callsubs.mt.scheduler import TranslatorSet
from callsubs.overlay.protocol import OverlayClient
from tests.fakes import FakeASR, tone_bursts
from tests.unit.test_scheduler import FakeTr


@pytest.fixture
def fake_app(monkeypatch: pytest.MonkeyPatch) -> app_mod.App:
    monkeypatch.setattr(app_mod, "select_asr", lambda cfg, ln: type("C", (), {"backend": "fake", "model": None,
                                                                               "reason": "test"})())
    scripts = {"incoming": "hello there friend. how are you doing today? " * 10,
               "outgoing": "привет как дела у тебя сегодня " * 10}
    monkeypatch.setattr(app_mod, "create_asr", lambda cfg, ln, ch, th: FakeASR(scripts[ln], lag_sec=0.2))
    monkeypatch.setattr(app_mod, "threads_for", lambda cfg, ln, ch: 1)
    monkeypatch.setattr(app_mod, "make_vad", lambda: EnergyVad(-40))

    async def plan(cfg: Config, lane: str = "incoming") -> hybrid.MtPlan:
        return hybrid.MtPlan("local", "test")

    monkeypatch.setattr(hybrid, "resolve_mode", plan)
    tr = FakeTr(delay=0.005)
    monkeypatch.setattr(hybrid.TranslatorFactory, "lane_set", lambda self, p, ln: TranslatorSet(tr, tr, debounce_ms=0))
    cfg = Config(segment={"fade_after_sec": 1.5}, overlay={"incoming": {"scope": "utterance"}})  # type: ignore[arg-type]
    return app_mod.App(cfg, tray=False, overlay=False, hotkeys=False)


async def feed(app: app_mod.App, lane: str, pcm: np.ndarray, speed: float = 4.0) -> None:
    cap = app.lanes[lane].capture  # type: ignore[index]
    for i in range(0, pcm.size - FRAME_SAMPLES, FRAME_SAMPLES):
        cap.samples += FRAME_SAMPLES
        await cap.queue.put(Frame(pcm[i:i + FRAME_SAMPLES], cap.samples / 16000))
        if i % (FRAME_SAMPLES * 8) == 0:
            await asyncio.sleep(0.02 * 8 / speed)


async def test_end_to_end_subtitles_control_and_shutdown(fake_app: app_mod.App) -> None:
    app = fake_app
    got: list[dict[str, Any]] = []
    await app.setup()
    await app.start()
    for lane in app.lanes.values():
        await lane.capture.stop()  # synthetic feed instead of parec
    client = OverlayClient(app.overlay_server.path, got.append, lambda: {"t": "ready", "monitors": [{"name": "X"}]})
    client.start()
    try:
        await asyncio.sleep(0.3)
        assert got and got[0]["t"] == "hello"
        assert app.store.monitors == [{"name": "X"}]
        pcm = tone_bursts([(0.3, 2.0), (3.0, 4.5)], total=6.0)
        await asyncio.gather(feed(app, "incoming", pcm), feed(app, "outgoing", pcm * 0.8))
        await asyncio.sleep(1.0)
        subs = [m for m in got if m["t"] == "sub" and m["lane"] == "incoming"]
        finals = [m for m in subs if m["final"]]
        assert {m["id"] for m in finals} == {1, 2}
        assert any(m["prev"] for m in subs if m["id"] == 2)  # first utterance became "previous"
        assert all(m["text"].startswith("T:") for m in finals)
        assert any(m["t"] == "sub" and m["lane"] == "outgoing" for m in got)
        # silence → fade (fade_after_sec 1.5)
        await asyncio.sleep(1.8)
        assert {"t": "clear", "lane": "incoming"} in got

        loop = asyncio.get_running_loop()
        t0 = time.monotonic()
        r = await loop.run_in_executor(None, control_request, {"cmd": "toggle", "lane": "incoming"})
        assert r == {"ok": True, "lane": "incoming", "visible": False}
        assert time.monotonic() - t0 < 0.1  # acceptance 6: toggle ≤ 100 ms
        await asyncio.sleep(0.05)
        assert {"t": "visibility", "lane": "incoming", "visible": False} in got
        st = await loop.run_in_executor(None, control_request, {"cmd": "status"})
        assert st["translator"] == "local" and not st["lanes"]["incoming"]["visible"]
        stats = await loop.run_in_executor(None, control_request, {"cmd": "stats"})
        assert stats["lanes"]["incoming"]["first_text"]["n"] >= 1
        assert (await loop.run_in_executor(None, control_request, {"cmd": "pause"}))["paused"]
        n = len(got)
        await feed(app, "incoming", pcm)
        await asyncio.sleep(0.5)
        assert not [m for m in got[n:] if m["t"] == "sub"]  # paused: nothing shown
        await loop.run_in_executor(None, control_request, {"cmd": "resume"})
        assert (await loop.run_in_executor(None, control_request, {"cmd": "nope"}))["ok"] is False
        await loop.run_in_executor(None, control_request, {"cmd": "quit"})
        assert app.stop_event.is_set()
    finally:
        client.stop()
        await app.shutdown()
    assert not app.overlay_server.path.exists() and not app.control.path.exists()


async def test_child_is_restarted_after_crash(fake_app: app_mod.App) -> None:
    app = fake_app
    app._spawn_child("flaky", [sys.executable, "-c", "import sys; sys.exit(3)"])
    await asyncio.sleep(1.2)
    assert "flaky" in app.health.errors  # crash reported → subtitles show the status
    first = app.children["flaky"].pid
    for _ in range(50):
        await asyncio.sleep(0.1)
        if app.children["flaky"].pid != first:
            break
    assert app.children["flaky"].pid != first  # restarted with backoff (1 s, 2 s, … ≤ 5 s)
    app.stop_event.set()
    for t in app._tasks:
        t.cancel()


async def test_second_instance_refused(fake_app: app_mod.App) -> None:
    await fake_app.setup()
    other = app_mod.App(fake_app.cfg, tray=False, overlay=False, hotkeys=False)
    from callsubs.ipc import ControlError

    with pytest.raises(ControlError):
        await other.setup()
    await fake_app.shutdown()


async def test_session_log_is_private_and_only_when_enabled(fake_app: app_mod.App) -> None:
    import json
    import os

    from callsubs.sessionlog import sessions_dir

    await fake_app.setup()
    assert fake_app.slog is None and not sessions_dir().exists()
    await fake_app.shutdown()
    fake_app.cfg.session.save_transcript = True
    fake_app.cfg.session.save_audio = True
    fake_app.cfg.session.outgoing_enabled = False
    app = app_mod.App(fake_app.cfg, tray=False, overlay=False, hotkeys=False)
    await app.setup()
    await app.start()
    for lane in app.lanes.values():
        await lane.capture.stop()
    try:
        await feed(app, "incoming", tone_bursts([(0.3, 2.0), (3.0, 4.5)], total=6.0))
        await asyncio.sleep(1.0)
    finally:
        await app.shutdown()
    (d,) = list(sessions_dir().iterdir())
    assert oct(os.stat(d).st_mode & 0o777) == "0o700"
    names = sorted(p.name for p in d.iterdir())
    assert names[0].startswith("incoming.") and names[1] == "transcript.jsonl"
    for p in d.iterdir():
        assert oct(os.stat(p).st_mode & 0o777) == "0o600"
    recs = [json.loads(x) for x in (d / "transcript.jsonl").read_text().splitlines()]
    assert recs[0]["type"] == "start" and recs[-1]["type"] == "end"
    utts = [r for r in recs if r["type"] == "utt"]
    assert len(utts) == 2 and all(r["fast"].startswith("T:") and r["src"] for r in utts)
    assert 0 <= utts[0]["audio_t0"] < utts[0]["audio_t1"] <= utts[1]["audio_t0"] < utts[1]["audio_t1"] <= 6.1
    assert "first_text_ms" in utts[0]


async def test_careful_pass_refines_finished_sentences(fake_app: app_mod.App) -> None:
    from tests.unit.test_scheduler import FakeTr as Tr

    careful = Tr(prefix="R:", delay=0.002)
    app = fake_app
    app.cfg.overlay.incoming.scope = "all"
    app.cfg.mt.refine.settle_sec = 0.1
    app.cfg.session.outgoing_enabled = False
    app.store.scope["incoming"] = "all"
    app.factory._local = careful  # type: ignore[assignment]
    got: list[dict[str, Any]] = []
    app.store.send = got.append
    await app.setup()
    await app.start()
    for lane in app.lanes.values():
        await lane.capture.stop()
    try:
        assert app.refiner is not None and app.refiner.engines == {"incoming": "local"}
        await feed(app, "incoming", tone_bursts([(0.3, 2.0), (3.0, 4.5)], total=6.0))
        await asyncio.sleep(1.5)
        last = [m for m in got if m["t"] == "sub" and m["lane"] == "incoming"][-1]
        assert last["refined"] and last["text"].startswith("R:")
        assert all(r.final for r in careful.reqs)
        st = await app._on_control({"cmd": "status"})
        assert st["refine"]["done"] >= 1 and st["startup"]["phase"] == "ready"
        h = await app._on_control({"cmd": "history"})
        assert h["items"] and all(i["refined"] is not None for i in h["items"])
    finally:
        await app.shutdown()


async def test_bleed_of_incoming_into_mic_is_hidden(fake_app: app_mod.App, monkeypatch: pytest.MonkeyPatch) -> None:
    same = "hello there friend. how are you doing today? " * 10
    monkeypatch.setattr(app_mod, "create_asr", lambda cfg, ln, ch, th: FakeASR(same, lag_sec=0.2))
    app = fake_app
    got: list[dict[str, Any]] = []
    app.overlay_server.broadcast = got.append  # type: ignore[method-assign]
    app.store.send = got.append
    await app.setup()
    await app.start()
    for lane in app.lanes.values():
        await lane.capture.stop()
    try:
        pcm = tone_bursts([(0.3, 2.0)], total=3.5)
        await feed(app, "incoming", pcm)
        await asyncio.sleep(0.2)
        await feed(app, "outgoing", pcm * 0.5)  # the mic hears the same words from the speakers
        await asyncio.sleep(1.0)
        assert any(m.get("lane") == "incoming" and m["t"] == "sub" for m in got)
        assert not any(m.get("lane") == "outgoing" and m["t"] == "sub" and m.get("final") for m in got)
        assert app.bleed.suppressed >= 1
    finally:
        await app.shutdown()


async def test_ctl_hide_all_scope_and_assist(fake_app: app_mod.App) -> None:
    app = fake_app
    await app.setup()
    try:
        r = await app._on_control({"cmd": "hide_all", "arg": "on"})
        assert r == {"ok": True, "hidden_all": True}
        assert (await app._on_control({"cmd": "hide_all", "arg": "bogus"}))["ok"] is False
        r = await app._on_control({"cmd": "scope", "arg": "turn"})
        assert r["scope"] == {"incoming": "turn", "outgoing": "turn"}
        r = await app._on_control({"cmd": "scope", "arg": "sentence", "lane": "outgoing"})
        assert r["scope"] == {"outgoing": "sentence"}
        r = await app._on_control({"cmd": "assist", "arg": "on"})  # model not installed in the test env
        assert r["ok"] is False and "models download" in r["error"]
        st = await app._on_control({"cmd": "status"})
        assert st["hidden_all"] and st["scope"]["incoming"] == "turn"
    finally:
        await app.shutdown()


async def test_auto_share_detection_restores_only_its_own_change(fake_app: app_mod.App) -> None:
    app = fake_app
    await app.setup()
    try:
        app._on_share_detected(True)
        assert app.store.share_active
        app._on_share_detected(False)
        assert not app.store.share_active  # restored
        await app._on_control({"cmd": "share_mode", "arg": "on"})  # user turned it on by hand
        app._on_share_detected(True)
        app._on_share_detected(False)
        assert app.store.share_active  # the detector does not undo a manual choice
        app.cfg.share_mode.auto_action = "hide_all"
        await app._on_control({"cmd": "share_mode", "arg": "off"})
        app._on_share_detected(True)
        assert app.store.hidden_all
        app._on_share_detected(False)
        assert not app.store.hidden_all
    finally:
        await app.shutdown()


async def test_dragged_position_is_saved_to_config(fake_app: app_mod.App) -> None:
    from callsubs import paths
    from callsubs.config import load_config

    paths.config_file().parent.mkdir(parents=True, exist_ok=True)
    paths.config_file().write_text('[session]\nmine = "ru"\n[overlay.incoming]\nfont_px = 40\n')
    app = fake_app
    await app.setup()
    try:
        assert (await app._on_control({"cmd": "move_mode", "arg": "on"}))["move_mode"]
        app._on_overlay({"t": "moved", "lane": "incoming", "monitor": "DP-1", "x_pct": 33.3, "y_pct": "bogus"})
        app._on_overlay({"t": "moved", "lane": "incoming", "monitor": "DP-1", "x_pct": 33.3, "y_pct": 120})
        cfg = load_config()
        inc = cfg.overlay.incoming
        assert (inc.position, inc.x_pct, inc.y_pct, inc.monitor, inc.font_px) == ("free", 33.3, 100.0, "DP-1", 40)
        st = await app._on_control({"cmd": "status"})
        assert st["move_mode"] and st["placement_ver"] == 1
    finally:
        await app.shutdown()


async def test_second_language_for_the_same_sound(fake_app: app_mod.App) -> None:
    cfg = Config(session={"their": "en", "mine": "ru"},  # type: ignore[arg-type]
                 lanes={"outgoing": {"source": "incoming", "dst": "es"}},  # type: ignore[arg-type]
                 overlay={"incoming": {"scope": "utterance"}, "outgoing": {"scope": "utterance"}})  # type: ignore[arg-type]
    app = app_mod.App(cfg, tray=False, overlay=False, hotkeys=False)
    got: list[dict[str, Any]] = []
    app.store.send = got.append
    await app.setup()
    await app.start()
    try:
        assert list(app.lanes) == ["incoming"] and list(app.mirrors) == ["outgoing"]  # no microphone capture
        assert app.mirrors["outgoing"].src == "en" and app.mirrors["outgoing"].dst == "es"
        await app.lanes["incoming"].capture.stop()
        await feed(app, "incoming", tone_bursts([(0.3, 2.0), (3.0, 4.5)], total=6.0))
        await asyncio.sleep(1.0)
        finals = {ln: [m for m in got if m["t"] == "sub" and m.get("lane") == ln and m["final"]]
                  for ln in ("incoming", "outgoing")}
        assert finals["incoming"] and finals["outgoing"]
        assert finals["incoming"][-1]["text"] == finals["outgoing"][-1]["text"]  # FakeTr: same words, other lane
        st = await app._on_control({"cmd": "status"})
        assert st["langs"] == {"incoming": ["en", "ru"], "outgoing": ["en", "es"]}
    finally:
        await app.shutdown()


async def test_speaker_name_over_control(fake_app: app_mod.App) -> None:
    app = fake_app
    await app.setup()
    try:
        r = await app._on_control({"cmd": "speaker_name", "lane": "incoming", "speaker": 2, "name": "Анна"})
        assert r == {"ok": True, "lane": "incoming", "speaker": 2, "name": "Анна"}
        assert (await app._on_control({"cmd": "speaker_name", "speaker": "x"}))["ok"] is False
        h = await app._on_control({"cmd": "history"})
        assert h["names"] == {"2": "Анна"}
    finally:
        await app.shutdown()
