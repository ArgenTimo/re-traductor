"""Dubbing (DL-55): audio routing with a fake pactl, the dubbing queue, synthesis engines,
voice samples."""

from __future__ import annotations

import io
import json
import os
import sys
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from callsubs.audio import routing
from callsubs.config import Config, DubLane, ProviderConfig
from callsubs.dub import PLAY_RATE, Dubber
from callsubs.tts.base import Speech, TTSError, resample
from callsubs.tts.engines import CommandEngine, OpenAITTSEngine, create, decode_wav, load_plugin, piper_voices


class FakePulse:
    """Enough of pactl for the router: sinks, sink-inputs, modules, default sink."""

    def __init__(self) -> None:
        self.default_sink = "bluez_headset"
        self.sinks = {"1": "bluez_headset"}
        self.api = {"bluez_headset": "bluez5"}
        self.inputs: dict[int, dict[str, Any]] = {
            10: {"sink": "1", "app": "Google Chrome", "module": None},
            11: {"sink": "1", "app": "callsubs-dub-incoming", "module": None},
        }
        self.modules: dict[int, list[str]] = {}
        self.calls: list[tuple[str, ...]] = []
        self.volumes: dict[int, str] = {}
        self._next = 500

    def _sink_index(self, name: str) -> str:
        return next(i for i, n in self.sinks.items() if n == name)

    async def __call__(self, *args: str) -> str:
        self.calls.append(args)
        cmd = args[0]
        if cmd == "get-default-sink":
            return self.default_sink + "\n"
        if cmd == "get-default-source":
            return "alsa_mic\n"
        if cmd == "set-default-sink":
            if args[1] not in self.sinks.values():
                raise RuntimeError("no such sink")
            self.default_sink = args[1]
            return ""
        if args[:2] == ("list", "sinks"):
            return "\n".join(f"Sink #{i}\n\tState: RUNNING\n\tName: {n}\n\tProperties:\n"
                             + (f'\t\tdevice.api = "{self.api[n]}"\n' if n in self.api else "")
                             for i, n in self.sinks.items())
        if args[:3] == ("list", "short", "sinks"):
            return "".join(f"{i}\t{n}\tmodule\tfloat32le 2ch 48000Hz\tRUNNING\n" for i, n in self.sinks.items())
        if args[:2] == ("list", "sink-inputs"):
            return "\n".join(
                f'Sink Input #{i}\n\tDriver: PipeWire\n\tOwner Module: {v["module"] if v["module"] else "n/a"}\n'
                f'\tSink: {v["sink"]}\n\tProperties:\n\t\tapplication.name = "{v["app"]}"\n'
                for i, v in self.inputs.items())
        if cmd == "load-module":
            mid = self._next
            self._next += 1
            self.modules[mid] = list(args[1:])
            if args[1] == "module-null-sink":
                name = args[2].split("=", 1)[1]
                self.sinks[str(len(self.sinks) + 1)] = name
            if args[1] == "module-loopback":
                sink = next(a.split("=", 1)[1] for a in args if a.startswith("sink="))
                self.inputs[900 + mid] = {"sink": self._sink_index(sink), "app": "loopback", "module": mid}
            return f"{mid}\n"
        if cmd == "unload-module":
            mid = int(args[1])
            spec = self.modules.pop(mid)
            if spec[0] == "module-null-sink":
                name = spec[1].split("=", 1)[1]
                idx = self._sink_index(name)
                del self.sinks[idx]
                for v in self.inputs.values():
                    if v["sink"] == idx:
                        v["sink"] = "1"
            self.inputs = {i: v for i, v in self.inputs.items() if v["module"] != mid}
            return ""
        if cmd == "move-sink-input":
            self.inputs[int(args[1])]["sink"] = self._sink_index(args[2])
            return ""
        if cmd == "set-sink-input-volume":
            self.volumes[int(args[1])] = args[2]
            return ""
        raise AssertionError(args)


async def test_intercept_and_restore_incoming(tmp_path: Path) -> None:
    pulse = FakePulse()
    r = routing.AudioRouter(pulse, tmp_path / "routing.json")
    real = await r.intercept_incoming(original_volume=20)
    assert real == "bluez_headset" and pulse.default_sink == routing.IN_SINK
    chrome = pulse.inputs[10]
    assert pulse.sinks[chrome["sink"]] == routing.IN_SINK  # the film no longer goes to my headphones directly
    assert pulse.sinks[pulse.inputs[11]["sink"]] == "bluez_headset"  # our own dubbed voice is not intercepted
    loop_id = next(i for i, v in pulse.inputs.items() if v["app"] == "loopback")
    assert pulse.volumes[loop_id] == "-14.0dB"  # the original at 20 % of its amplitude
    assert routing.volume_arg(0) == "0%" and routing.volume_arg(100) == "0.0dB"
    state = json.loads((tmp_path / "routing.json").read_text())
    assert state["real_sink"] == "bluez_headset" and len(state["modules"]) == 2
    assert oct(os.stat(tmp_path / "routing.json").st_mode & 0o777) == "0o600"
    pulse.inputs[12] = {"sink": "1", "app": "Firefox", "module": None}  # pinned to the headphones
    assert await r.follow_new_streams() == 1
    await r.restore()
    assert pulse.default_sink == "bluez_headset" and not pulse.modules
    assert all(pulse.sinks[v["sink"]] == "bluez_headset" for v in pulse.inputs.values())
    assert not (tmp_path / "routing.json").exists()


async def test_virtual_microphone(tmp_path: Path) -> None:
    pulse = FakePulse()
    r = routing.AudioRouter(pulse, tmp_path / "routing.json")
    sink = await r.virtual_mic(original_volume=0)
    assert sink == routing.OUT_SINK and pulse.default_sink == "bluez_headset"  # my default output untouched
    kinds = [m[0] for m in pulse.modules.values()]
    assert kinds == ["module-null-sink", "module-remap-source"]  # no loopback of my real voice at 0 %
    await r.restore()
    assert not pulse.modules


async def test_virtual_microphone_can_carry_the_computer_sound(tmp_path: Path) -> None:
    pulse = FakePulse()
    r = routing.AudioRouter(pulse, tmp_path / "routing.json")
    await r.intercept_incoming(original_volume=15)
    await r.virtual_mic(original_volume=20, original_source=f"{routing.IN_SINK}.monitor")
    loops = [m for m in pulse.modules.values() if m[0] == "module-loopback"]
    assert any(f"source={routing.IN_SINK}.monitor" in m and f"sink={routing.OUT_SINK}" in m for m in loops)
    await r.restore()
    assert not pulse.modules


async def test_stale_routing_of_a_crashed_session_is_restored(tmp_path: Path) -> None:
    pulse = FakePulse()
    path = tmp_path / "routing.json"
    r = routing.AudioRouter(pulse, path)
    await r.intercept_incoming(original_volume=15)
    # the core dies here without restore(); the guard (or the next start) uses the state file
    assert await routing.restore_stale(path, pulse)
    assert pulse.default_sink == "bluez_headset" and not pulse.modules and not path.exists()
    assert not await routing.restore_stale(path, pulse)


def test_guard_restores_when_the_core_is_gone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs.audio import guard

    path = tmp_path / "routing.json"
    path.write_text(json.dumps({"real_sink": "x", "modules": [], "moved": {}, "default_sink_changed": False}))
    done: list[Path] = []

    async def fake_restore(p: Path) -> bool:
        done.append(p)
        os.unlink(p)
        return True

    monkeypatch.setattr(routing, "restore_stale", fake_restore)
    assert guard.main(["--pid", "999999", "--state", str(path), "--interval", "0.01"]) == 0
    assert done == [path]


class FakeEngine:
    name = "fake"

    def __init__(self, fail_on: str = "") -> None:
        self.speeds: list[float] = []
        self.fail_on = fail_on

    async def start(self) -> None: ...

    async def synthesize(self, text: str, speed: float = 1.0) -> Speech:
        if text == self.fail_on:
            raise TTSError("boom")
        self.speeds.append(speed)
        return Speech(np.full(int(22050 * 0.5 * len(text.split())), 0.5, np.float32), 22050)  # 0.5 s a word

    async def close(self) -> None: ...


class FakePlayer:
    def __init__(self) -> None:
        self.written: list[np.ndarray] = []

    async def write(self, pcm: np.ndarray) -> None:
        self.written.append(pcm)

    async def close(self) -> None: ...


class Clock:
    t = 100.0

    def __call__(self) -> float:
        return self.t


async def test_dubber_speeds_up_and_skips_when_far_behind() -> None:
    import asyncio

    from callsubs.dub import Phrase

    eng, player, clock = FakeEngine(fail_on="bad"), FakePlayer(), Clock()
    d = Dubber("incoming", eng, player, DubLane(enabled=True, volume=50, speed=1.0), max_lag_sec=2.4, clock=clock)
    await d.start()
    task = asyncio.create_task(d.run())
    d.say(1, "one two")  # 1 s of speech
    await asyncio.sleep(0.05)
    assert d.spoken == 1 and eng.speeds == [1.0] and abs(d.lag_sec - 1.0) < 0.01
    assert np.allclose(player.written[0][1000:1010], 0.25) and len(player.written[0]) == PLAY_RATE  # volume, 24 kHz
    for i in range(10, 16):  # phrases said 4 s ago are still waiting …
        d.queue.append(Phrase(i, "x y", clock.t - 4))
    d.say(2, "bad")
    d.say(3, "three four")  # … followed by fresh ones
    await asyncio.sleep(0.3)
    assert d.spoken == 1  # nothing more is piled into the player while 1 s is still playing
    clock.t += 1.0  # the first phrase finished playing
    d._wake.set()
    await asyncio.sleep(0.4)
    assert d.skipped >= 6 and d.failed <= 1  # stale ones were dropped before costing a synthesis
    assert eng.speeds[-1] > 1.0  # and the one spoken is faster
    task.cancel()


def _wav(seconds: float = 0.2, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.sin(np.arange(int(rate * seconds)) / 5) * 8000).astype(np.int16).tobytes())
    return buf.getvalue()


async def test_openai_compatible_speech_engine() -> None:
    seen: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"], seen["body"] = str(req.url), json.loads(req.content)
        return httpx.Response(200, content=_wav())

    prov = ProviderConfig(kind="openai-tts", base_url="http://127.0.0.1:8880/v1", model="kokoro")
    e = OpenAITTSEngine("k", prov, "af_heart", transport=httpx.MockTransport(handler))
    await e.start()
    sp = await e.synthesize("Hello", speed=1.2)
    await e.close()
    assert seen["url"] == "http://127.0.0.1:8880/v1/audio/speech"
    assert seen["body"] == {"model": "kokoro", "voice": "af_heart", "input": "Hello", "response_format": "wav",
                            "speed": 1.2}
    assert sp.sample_rate == 16000 and abs(sp.seconds - 0.2) < 0.01


async def test_command_engine_reads_wav_from_stdout(tmp_path: Path) -> None:
    script = tmp_path / "say.py"
    script.write_text("import sys, wave, io\ntext = sys.stdin.read()\nb = io.BytesIO()\nw = wave.open(b, 'wb')\n"
                      "w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)\n"
                      "w.writeframes(b'\\x00\\x10' * 800 * len(text.split())); w.close()\n"
                      "sys.stdout.buffer.write(b.getvalue())\n")
    e = CommandEngine([sys.executable, str(script)])
    await e.start()
    sp = await e.synthesize("two words")
    assert sp.sample_rate == 8000 and len(sp.pcm) == 1600
    with pytest.raises(TTSError):
        await CommandEngine(["definitely-not-a-program-xyz"]).start()


class MyVoice:  # a "plugin": e.g. a voice trained on my own recordings
    name = "my-voice"

    def __init__(self, lang: str, voice: str, options: dict[str, str]) -> None:
        self.lang, self.voice, self.options = lang, voice, options

    async def start(self) -> None: ...

    async def synthesize(self, text: str, speed: float = 1.0) -> Speech:
        return Speech(np.zeros(100, np.float32), 16000)

    async def close(self) -> None: ...


def test_plugin_engine_and_factory() -> None:
    e = load_plugin("plugin:tests.unit.test_dub:MyVoice", "ru", "me", {"checkpoint": "/x.pt"})
    assert isinstance(e, MyVoice) and e.options == {"checkpoint": "/x.pt"} and e.lang == "ru"
    with pytest.raises(TTSError):
        load_plugin("plugin:tests.unit.test_dub:NoSuchClass", "ru", "", {})
    cfg = Config(dub={"incoming": {"enabled": True, "engine": "plugin:tests.unit.test_dub:MyVoice"}})  # type: ignore[arg-type]
    assert isinstance(create(cfg, "incoming", "ru"), MyVoice)
    cfg = Config(dub={"incoming": {"engine": "auto"}})  # type: ignore[arg-type]
    eng = create(cfg, "incoming", "ru")
    assert eng.name == "piper" and eng.voice.startswith("piper-ru_RU")
    assert piper_voices("es")[0] == "piper-es_ES-davefx-medium" and len(piper_voices("es")) == 4  # installed first


def test_wav_decoding_and_resampling() -> None:
    sp = decode_wav(_wav(0.5, 22050))
    out = resample(sp.pcm, 22050, 24000)
    assert abs(len(out) - 12000) <= 1
    with pytest.raises(TTSError):
        decode_wav(b"not a wav")


def test_voice_samples_are_cut_and_saved_in_ljspeech_layout(tmp_path: Path) -> None:
    from callsubs.voice_samples import SR, VoiceCollector

    vc = VoiceCollector("ru", root=tmp_path / "ru")
    vc.feed(np.zeros(SR, np.float32))  # 1 s of silence
    vc.start(7, lag_sec=0.0)  # the first words appear now
    vc.feed(np.full(2 * SR, 0.3, np.float32))  # 2 s of "speech"
    path = vc.finish(7, "Hello | world", lag_sec=0.0)
    assert path is not None and path.parent.name == "wavs"
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR and 2.0 <= w.getnframes() / SR <= 2.6
    assert (tmp_path / "ru" / "metadata.csv").read_text() == f"{path.stem}|Hello world\n"
    assert oct(os.stat(path).st_mode & 0o777) == "0o600"
    vc.start(8, 0.0)
    assert vc.finish(8, "short", 0.0) is None  # under a second: not useful for training


def test_long_phrases_are_spoken_sentence_by_sentence() -> None:
    from callsubs.dub import split_sentences

    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]
    long = ", ".join(["word word word"] * 30)
    parts = split_sentences(long, max_chars=100)
    assert all(len(p) <= 101 for p in parts) and " ".join(parts).replace("  ", " ") == long


async def test_dub_is_refitted_to_the_original_duration() -> None:
    import asyncio

    eng, player = FakeEngine(), FakePlayer()
    d = Dubber("incoming", eng, player, DubLane(enabled=True, speed=1.0), max_lag_sec=6.0)
    await d.start()
    task = asyncio.create_task(d.run())
    d.say(1, "a b c d", src_sec=1.0)  # 2 s of synthesis for 1 s of original speech
    await asyncio.sleep(0.1)
    assert d.refits == 1 and eng.speeds == [1.0, 1.6]
    task.cancel()


async def test_early_sentences_are_spoken_once() -> None:
    import asyncio

    eng, player = FakeEngine(), FakePlayer()
    d = Dubber("incoming", eng, player, DubLane(enabled=True, speed=1.0), max_lag_sec=60.0)
    await d.start()
    d.say_early(1, "First sentence. Second is still")  # only the complete one
    d.say_early(1, "First sentence. Second is complete now. Third")
    assert [p.text for p in d.queue] == ["First sentence.", "Second is complete now."]
    d.say(1, "First sentence. Second is complete now. Third one ends.")  # the final: only the rest
    assert [p.text for p in d.queue][-1] == "Third one ends." and len(d.queue) == 3
    d.say(2, "A new utterance.")
    assert d.queue[-1].text == "A new utterance."
    task = asyncio.create_task(d.run())
    task.cancel()


def test_silence_around_a_phrase_is_trimmed() -> None:
    from callsubs.tts.base import trim_silence

    pcm = np.concatenate([np.zeros(5000), np.full(1000, 0.5), np.zeros(5000)]).astype(np.float32)
    out = trim_silence(pcm, 10000, keep_sec=0.01)
    assert len(out) == 1000 + 2 * 100 and trim_silence(np.zeros(10, np.float32), 1000).size == 0


def test_cloned_voice_moves_the_recogniser_to_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs import asr

    monkeypatch.setattr("callsubs.asr.sherpa_nemotron.cuda_build", lambda: True)
    monkeypatch.setattr("callsubs.models.is_installed", lambda name: True)
    monkeypatch.setattr("callsubs.models.nvidia_ok", lambda: True)
    plain = Config()
    assert asr.sherpa_choice(plain, 320, "test").device == "cuda"
    cloned = Config(dub={"incoming": {"enabled": True, "engine": "clone:me"}})  # type: ignore[arg-type]
    choice = asr.sherpa_choice(cloned, 320, "test")
    assert choice.device == "cpu" and "cloned voice" in choice.reason


async def test_pauses_follow_the_speaker() -> None:
    import asyncio

    from callsubs.dub import PausePolicy

    eng, player, clock = FakeEngine(), FakePlayer(), Clock()
    d = Dubber("incoming", eng, player, DubLane(enabled=True, speed=1.0), max_lag_sec=60.0, clock=clock,
               pauses=PausePolicy(True, 0.5, 1.2, 0.1))
    await d.start()
    d.say(1, "One two. Three four.")  # two sentences of one phrase: a breath between them
    d.say(2, "Five six.", gap_sec=1.0)  # the speaker was silent for 1 s before it
    d.say(3, "Seven eight.", gap_sec=0.0)  # went straight on
    d.say(4, "Nine ten.", gap_sec=5.0)  # a long silence is capped
    task = asyncio.create_task(d.run())
    lens = []
    for _ in range(5):
        for _ in range(40):
            await asyncio.sleep(0.01)
            if len(player.written) > len(lens):
                break
        lens.append(len(player.written[-1]) / PLAY_RATE)
        clock.t = d._play_end - 0.05  # the previous one is about to end: the queue is back to back
    task.cancel()
    speech = 1.0  # 0.5 s a word, two words each
    assert [round(x - speech, 2) for x in lens] == [0.0, 0.1, 0.5, 0.0, 1.2]


async def test_pauses_can_be_off_and_an_idle_player_counts() -> None:
    from callsubs.dub import PausePolicy, Phrase

    clock = Clock()
    d = Dubber("incoming", FakeEngine(), FakePlayer(), DubLane(enabled=True), 60.0, clock=clock,
               pauses=PausePolicy(follow=False))
    d.say(1, "A b. C d.", gap_sec=2.0)
    assert [p.pause for p in d.queue] == [0.0, 0.0]
    d2 = Dubber("incoming", FakeEngine(), FakePlayer(), DubLane(enabled=True), 60.0, clock=clock)
    d2._play_end = clock.t - 0.5  # silent for half a second already
    pcm = np.ones(10, np.float32)
    assert len(d2._with_pause(Phrase(1, "x", clock.t, None, 0.6), pcm)) == 10 + int(0.1 * PLAY_RATE)
    assert len(d2._with_pause(Phrase(1, "x", clock.t, None, 0.3), pcm)) == 10


async def test_original_voice_filter_sits_between_the_sound_and_my_headphones(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs.audio import voicefilter

    pulse = FakePulse()
    started: list[tuple[str, float]] = []
    stopped: list[str] = []

    async def start(self: voicefilter.VoiceFilter, target: str, cut_db: float, timeout: float = 4.0) -> str:
        started.append((target, cut_db))
        pulse.sinks["77"] = self.name  # the filter's own sink appears
        return self.name

    async def stop(self: voicefilter.VoiceFilter) -> None:
        stopped.append(self.name)
        pulse.sinks.pop("77", None)

    monkeypatch.setattr(voicefilter.VoiceFilter, "start", start)
    monkeypatch.setattr(voicefilter.VoiceFilter, "stop", stop)
    monkeypatch.setattr(voicefilter.VoiceFilter, "available", staticmethod(lambda: True))
    r = routing.AudioRouter(pulse, tmp_path / "routing.json")
    assert await r.intercept_incoming(original_volume=50, voice_cut_db=15) == "bluez_headset"
    loop = next(v for v in pulse.inputs.values() if v["app"] == "loopback")
    assert pulse.sinks[loop["sink"]] == "callsubs_vf_incoming" and started == [("bluez_headset", 15)]
    await r.restore()
    assert stopped == ["callsubs_vf_incoming"] and not pulse.modules


async def test_original_stays_as_it_is_when_the_filter_fails(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs.audio import voicefilter

    async def start(self: voicefilter.VoiceFilter, target: str, cut_db: float, timeout: float = 4.0) -> str:
        raise RuntimeError("no filter-chain")

    monkeypatch.setattr(voicefilter.VoiceFilter, "start", start)
    monkeypatch.setattr(voicefilter.VoiceFilter, "available", staticmethod(lambda: True))
    pulse = FakePulse()
    r = routing.AudioRouter(pulse, tmp_path / "routing.json")
    await r.intercept_incoming(original_volume=50, voice_cut_db=15)
    loop = next(v for v in pulse.inputs.values() if v["app"] == "loopback")
    assert pulse.sinks[loop["sink"]] == "bluez_headset"
    await r.restore()


def test_voice_filter_conf() -> None:
    from callsubs.audio.voicefilter import filter_conf

    c = filter_conf("callsubs_vf_incoming", 'sink"x', 15, "CallSubs")
    assert c.count("bq_peaking") == 3 and '"Gain" = -15.0' in c
    assert 'target.object = "sinkx"' in c  # no quote injection into the config
    assert 'node.name = "callsubs_vf_incoming"' in c and "media.class = Audio/Sink" in c


def test_block_separation_streams_without_seams() -> None:
    from callsubs.audio.separate import SR, BlockSeparator, mix

    def fake(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # "voice" = left channel, "background" = right
        v = np.zeros_like(x)
        v[0] = x[0]
        return v, x - v

    t = np.arange(SR * 6) / SR
    x = np.vstack([np.sin(2 * np.pi * 220 * t), 0.5 * np.sin(2 * np.pi * 330 * t)]).astype(np.float32)
    bs = BlockSeparator(fake, block=1.0, context=0.5, lookahead=0.3)
    out = []
    for i in range(0, x.shape[1], 1000):
        out += bs.feed(x[:, i:i + 1000])
    stems = np.concatenate(out, axis=1)
    y = mix(stems, 0.0, 1.0)
    assert np.allclose(mix(stems, 1.0, 0.0)[0], x[0, :y.shape[1]], atol=1e-5)  # the voice for another output
    assert y.shape[1] == SR * 5  # blocks wait for their lookahead
    assert np.abs(y[0]).max() < 1e-6  # the voice is gone
    assert np.allclose(y[1], x[1, :y.shape[1]], atol=1e-5)  # the background passes untouched, no seams
    assert bs.buf.shape[1] < SR * 2  # old sound is not kept


async def test_separation_replaces_the_loopback_and_falls_back(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from callsubs.audio import separate

    argvs: list[list[str]] = []
    stops: list[int] = []

    async def start(self: separate.SeparatorProcess, argv: list[str], timeout: float = 40.0) -> None:
        argvs.append(argv)
        if "fail" in argv[argv.index("--model") + 1]:
            raise RuntimeError("no GPU")

    async def stop(self: separate.SeparatorProcess) -> None:
        stops.append(1)

    monkeypatch.setattr(separate.SeparatorProcess, "start", start)
    monkeypatch.setattr(separate.SeparatorProcess, "stop", stop)
    pulse = FakePulse()
    r = routing.AudioRouter(pulse, tmp_path / "routing.json")
    await r.intercept_incoming(original_volume=10, separate=("/m/uvr.onnx", 90))
    # lane 2: the same film for the other side, through the same worker
    await r.virtual_mic(5, f"{routing.IN_SINK}.monitor", background_volume=70)
    assert await r.start_separation()
    assert r.separator is not None and not any(v["app"] == "loopback" for v in pulse.inputs.values())
    a = argvs[0]
    assert a[a.index("--source") + 1] == "callsubs_in.monitor"
    assert [x for x in a if x.startswith("--out=")] == ["--out=bluez_headset=0.1000:0.9000",
                                                        "--out=callsubs_out=0.0500:0.7000"]
    await r.separation_failed()  # the worker died: both outputs get their plain loopback
    assert set(r.loopback) == {"incoming", "outgoing"}
    await r.restore()
    assert not pulse.modules
    r2 = routing.AudioRouter(FakePulse(), tmp_path / "routing2.json")
    await r2.intercept_incoming(original_volume=10, separate=("/m/fail.onnx", 90))
    assert not await r2.start_separation()
    assert r2.separator is None and "incoming" in r2.loopback  # the plain original instead
    await r2.restore()
    r3 = routing.AudioRouter(FakePulse(), tmp_path / "routing3.json")
    await r3.intercept_incoming(original_volume=10, separate=("/m/uvr.onnx", 90))
    assert await r3.start_separation()
    await r3.restore()
    assert stops == [1], "a stop on purpose"


def test_separation_worker_without_its_model() -> None:
    from callsubs.audio.separate import NO_MODEL, main

    assert main(["--source", "x.monitor", "--out=-=0:1", "--model", "/nonexistent/uvr.onnx"]) == NO_MODEL
    from callsubs.audio.separate import _output

    assert _output("bluez_output.40_C1=0.1:0.9") == ("bluez_output.40_C1", 0.1, 0.9)
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        _output("sink=5:1")


def test_real_output_is_a_device_not_another_apps_virtual_sink() -> None:
    from callsubs.audio.routing import Device, pick_real_sink

    sinks = [Device("alsa_speakers", "SUSPENDED", "alsa"), Device("bluez_phones", "RUNNING", "bluez5"),
             Device("holovoice_in", "RUNNING", "")]
    assert pick_real_sink("alsa_speakers", sinks) == "alsa_speakers"  # a real default stays
    assert pick_real_sink("holovoice_in", sinks) == "bluez_phones"  # a virtual one: the playing device
    assert pick_real_sink("holovoice_in", sinks, "alsa_speakers") == "alsa_speakers"  # configured
    assert pick_real_sink("holovoice_in", [Device("holovoice_in", "RUNNING", "")]) == "holovoice_in"


async def test_previous_virtual_default_is_put_back(tmp_path: Path) -> None:
    pulse = FakePulse()
    pulse.sinks["2"] = "holovoice_in"  # another app's virtual sink is the default output
    pulse.default_sink = "holovoice_in"
    r = routing.AudioRouter(pulse, tmp_path / "routing.json")
    assert await r.intercept_incoming(original_volume=20) == "bluez_headset"  # I hear the dub there
    await r.restore()
    assert pulse.default_sink == "holovoice_in"  # as it was
    pulse.default_sink = "holovoice_in"
    r = routing.AudioRouter(pulse, tmp_path / "routing.json")
    await r.intercept_incoming(original_volume=20)
    del pulse.sinks["2"]  # the other app went away meanwhile
    await r.restore()
    assert pulse.default_sink == "bluez_headset"


def test_sentence_edges_fade_so_they_do_not_click() -> None:
    from callsubs.dub import fade_edges

    pcm = np.ones(PLAY_RATE, np.float32)
    out = fade_edges(pcm)
    n = int(0.008 * PLAY_RATE)
    assert out[0] == 0 and out[-1] == 0 and out[n] == 1 and out[len(out) // 2] == 1
    assert pcm[0] == 1  # the input is not changed
    assert len(fade_edges(np.ones(3, np.float32))) == 3


async def test_another_program_moving_our_sound_is_noticed(tmp_path: Path) -> None:
    pulse = FakePulse()
    r = routing.AudioRouter(pulse, tmp_path / "routing.json")
    await r.intercept_incoming(original_volume=20)
    assert await r.stolen() == []  # our dub stream (11) plays into my headphones
    pulse.sinks["9"] = "holovoice_in"
    pulse.inputs[11]["sink"] = "9"  # a voice app grabbed it
    assert await r.stolen() == [("callsubs-dub-incoming", "holovoice_in")]
    await r.restore()
