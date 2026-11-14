"""Pipeline assembly and lifecycle (ARCHITECTURE §1–2, Phase 6).

capture (subprocess) → lane thread [VAD → ASR → segmenter] → LaneTranslator → SubtitleStore →
overlay process; control socket / hotkeys / tray → commands; Health → status.
Stops cleanly on Ctrl+C, SIGTERM and ``ctl quit``; children also get PDEATHSIG (DL-17).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from callsubs import logs, models, paths, proc
from callsubs.asr import create as create_asr
from callsubs.asr import select as select_asr
from callsubs.asr import threads_for
from callsubs.asr.base import StreamingASR
from callsubs.assist import Assistant
from callsubs.assist import available as assist_available
from callsubs.audio import portroute
from callsubs.audio.bleed import BleedFilter
from callsubs.audio.capture import AudioCapture, DefaultDeviceWatcher, Frame
from callsubs.audio.routing import IN_SINK, AudioRouter, restore_stale
from callsubs.audio.vad import EnergyVad, SherpaSileroVad, SileroVad, VadModel
from callsubs.bus import AsrFinal, AsrPartial, Event, MtResult, SpeechEnd, SpeechStart
from callsubs.chatfeed import LANG_KEYS, SETTING_KEYS, SHARES, ChatFeed, SelfCheck
from callsubs.config import LANES, Config, Lane
from callsubs.dub import Dubber, PausePolicy, make_player
from callsubs.health import Health
from callsubs.hotkeys import HotkeyManager
from callsubs.i18n import ui_lang
from callsubs.ipc import ControlError, ControlServer, OverlayServer
from callsubs.mt import hybrid, languages
from callsubs.mt.glossary import Glossary
from callsubs.mt.providers import OpenAIChatTranslator
from callsubs.mt.refine import ExtraSource, Refiner, RefineRecord
from callsubs.mt.scheduler import LaneTranslator, PriorityGate, SchedParams, TranslatorSet
from callsubs.segment import PipelineParams, SegmentParams, SpeechPipeline
from callsubs.sessionlog import SessionLog, prune
from callsubs.sharewatch import ShareWatcher
from callsubs.startup import Startup
from callsubs.subtitles import SubtitleStore
from callsubs.voice_samples import VoiceCollector

log = logs.get("app")


def pipeline_params(cfg: Config) -> PipelineParams:
    return PipelineParams(
        vad_threshold=cfg.vad.threshold, min_speech_ms=cfg.vad.min_speech_ms, pause_ms=cfg.vad.pause_ms,
        sentence_pause_ms=cfg.vad.sentence_pause_ms,
        preroll_ms=cfg.vad.preroll_ms, reset_after_silence_sec=cfg.asr.reset_after_silence_sec,
        reset_min_stream_sec=cfg.asr.reset_min_stream_sec,
        reset_force_stream_sec=cfg.asr.reset_force_stream_sec,
        segment=SegmentParams(cfg.segment.max_utt_sec, cfg.segment.max_words, cfg.asr.late_tail_ms),
    )


def make_vad() -> VadModel:
    if models.is_installed("silero-vad"):
        from callsubs.asr.sherpa_nemotron import cuda_build

        if cuda_build():  # never load a second onnxruntime next to sherpa's CUDA one (DL-26)
            return SherpaSileroVad(models.model_path("silero-vad"))
        return SileroVad(models.model_path("silero-vad"))
    log.warning("Silero VAD not installed, using an energy VAD: run `callsubs models download`")
    return EnergyVad()


def _warm_up_asr(asr: StreamingASR) -> None:
    """One silent decode (CUDA kernels, onnxruntime arenas), then a fresh stream."""
    with contextlib.suppress(Exception):
        asr.accept(np.zeros(16000 * 2 // 3, dtype=np.float32))
        asr.poll()
        asr.reset()


def _ms(a: float | None, b: float | None) -> float | None:
    return round((a - b) * 1000) if a is not None and b is not None else None


def _nice_thread(increment: int) -> None:
    with contextlib.suppress(OSError, AttributeError):
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), increment)


@dataclass
class LaneRuntime:
    name: Lane
    capture: AudioCapture
    pipeline: SpeechPipeline
    translator: LaneTranslator
    executor: ThreadPoolExecutor
    utt_start_wall: dict[int, float] = field(default_factory=dict)
    utt_end_wall: dict[int, float] = field(default_factory=dict)
    open_utt: int | None = None
    speech_end_wall: float = 0.0
    speech_start_lag: float | None = None  # lag of the last VAD speech start (session audio log)


class App:
    def __init__(self, cfg: Config, overlay_cmd: list[str] | None = None, tray: bool = True,
                 overlay: bool = True, hotkeys: bool = True, config_path: Path | None = None) -> None:
        self.cfg = cfg
        self.config_path = config_path
        self.stop_event = asyncio.Event()
        self.overlay_server = OverlayServer(snapshot=self._snapshot, on_message=self._on_overlay)
        self.store = SubtitleStore(cfg, self.overlay_server.broadcast)
        self.control = ControlServer(self._on_control)
        self.health = Health(self.store.set_status, self._set_partials)
        self.lanes: dict[Lane, LaneRuntime] = {}
        # lanes without a capture of their own: they translate the first lane's speech (DL-51)
        self.mirrors: dict[Lane, LaneTranslator] = {}
        self.gate = PriorityGate()
        self.bleed = BleedFilter()
        self.factory = hybrid.TranslatorFactory(cfg, self.health.backend)
        self.assistant: Assistant | None = None
        self.share_watcher: ShareWatcher | None = None
        self._auto_share = False  # the share preset / hide-all was switched on by the watcher
        self.hotkeys = HotkeyManager(cfg.hotkeys, self._on_hotkey)
        self.watcher: DefaultDeviceWatcher | None = None
        self.overlay_cmd = overlay_cmd
        self.want_tray = tray
        self.want_overlay = overlay
        self.want_hotkeys = hotkeys
        self.children: dict[str, asyncio.subprocess.Process] = {}
        self._tasks: list[asyncio.Task[Any]] = []
        self._bg: set[asyncio.Future[Any]] = set()
        self.refiner: Refiner | None = None
        self.router: AudioRouter | portroute.PortRouter | None = None
        self.dubbers: dict[Lane, Dubber] = {}
        self.dub_sinks: dict[Lane, str] = {}
        self.voice: VoiceCollector | None = None
        self.phrase_audio: dict[Lane, Any] = {}  # intonation of finished phrases (questions, DL-68)
        self._pitch_ex = ThreadPoolExecutor(1, thread_name_prefix="pitch", initializer=_nice_thread,
                                            initargs=(10,))
        self.slog: SessionLog | None = None
        self.speakers: dict[Lane, Any] = {}  # SpeakerTracker per lane (DL-69)
        self._embedder: Any = None
        self.plan: hybrid.MtPlan | None = None  # of the first enabled lane (status line)
        self.plans: dict[Lane, hybrid.MtPlan] = {}
        self.started = time.monotonic()
        # conversation panel (DL-98): its own socket and window process; the feed projects the store
        self.chat_server = OverlayServer(paths.chat_socket(), snapshot=self._chat_snapshot, on_message=self._on_chat)
        self.chat = ChatFeed(self.store, cfg, self.chat_server.broadcast)
        self.chat.lang = ui_lang(cfg.ui.language, cfg.session.mine)
        self.chat.capture = "heuristic" if sys.platform.startswith("linux") else "excluded"
        # the other side's copy in their language (DL-99): a second feed, socket and window process
        self.their_server = OverlayServer(paths.chat_socket("their"), snapshot=lambda: self.their.snapshot(),
                                          on_message=self._on_their)
        self.their = ChatFeed(self.store, cfg, self.their_server.broadcast, role="their")
        self.their.lang = ui_lang("auto", cfg.chat.their_lang)
        self.their.capture = "shared"
        self.store.on_change = self._chat_changed
        self.store.on_removed = self._chat_removed
        self._chat_tasks: dict[str, asyncio.Task[None]] = {}
        self._share_saved: dict[str, Any] = {}  # settings a share mode changed for the session, to restore
        self.chat_ver = 0  # bumped when the core saved chat settings (the panel re-reads them)
        self.startup = Startup(self._notice if cfg.ui.startup_notice else None,
                               mine=cfg.session.mine, ui_language=cfg.ui.language)

    # ================================================================== startup

    async def setup(self) -> None:
        paths.ensure_runtime_dir()
        await self.control.start()
        # the overlay first: start-up progress is shown where the subtitles will appear
        await self.overlay_server.start()
        await self.chat_server.start()
        await self.their_server.start()
        if self.want_overlay:
            self._spawn_child("overlay", self.overlay_cmd or [
                *proc.module_argv("callsubs.overlay"), "--backend", self.cfg.overlay.backend,
                "--socket", str(self.overlay_server.path)])
        st = self.startup
        enabled = [ln for ln in LANES if self.cfg.lane_enabled(ln)]
        self.plans = {ln: await hybrid.resolve_mode(self.cfg, ln) for ln in enabled}
        self.plan = self.plans[enabled[0]]
        for ln, plan in self.plans.items():
            src, dst = self.cfg.lane_langs(ln)
            log.info("translator", lane=ln, src=src, dst=dst, mode=plan.mode, reason=plan.reason)
        own = [ln for ln in enabled if not self.cfg.mirrored(ln)]
        choices = {ln: select_asr(self.cfg, ln) for ln in own}
        for ln, ch in choices.items():
            log.info("asr", lane=ln, backend=ch.backend, model=ch.model, reason=ch.reason)
        glossary = Glossary.load()
        params = pipeline_params(self.cfg)
        loop = asyncio.get_running_loop()
        # translation servers load their models while the ASR model loads below (faster start)
        tsets = {ln: self.factory.lane_set(self.plans[ln], ln) for ln in enabled}
        modes = sorted({p.mode for p in self.plans.values() if p.mode != "none"})
        if not modes:
            st.skip("translator")
        else:
            st.begin("translator", ", ".join(modes))
        await self.factory.start_all()
        self._background(self._warm_up_translation())
        await self._setup_routing(enabled)
        st.begin("asr", (choices[own[0]].model or "") if own else "")
        for ln in enabled:
            if ln not in choices:
                src, dst = self.cfg.lane_langs(ln)
                sched = SchedParams(min_words=self.cfg.mt.min_words_partial,
                                    final_timeout_sec=self.cfg.mt.final_timeout_sec,
                                    context_turns=self.cfg.mt.context_turns,
                                    partials_enabled=self.cfg.mt.translate_outgoing_partials)
                self.mirrors[ln] = LaneTranslator(ln, src, dst, tsets[ln], self._on_mt, sched, glossary, self.gate,
                                                  self.health.backend)
                self.store.mirror_lanes.add(ln)
                log.info("second language for the same sound", lane=ln, src=src, dst=dst)
                continue
            ex = ThreadPoolExecutor(1, thread_name_prefix=f"asr-{ln}",
                                    initializer=_nice_thread, initargs=(0 if ln == "incoming" else 5,))
            asr: StreamingASR = await loop.run_in_executor(
                ex, create_asr, self.cfg, ln, choices[ln], threads_for(self.cfg, ln, choices))
            st.done("asr")
            st.begin("asr_warmup")
            await loop.run_in_executor(ex, _warm_up_asr, asr)
            st.done("asr_warmup")
            pipe = SpeechPipeline(ln, asr, make_vad(), params)
            src, dst = self.cfg.lane_langs(ln)
            tset = tsets[ln]
            partials = self.cfg.mt.translate_outgoing_partials or ln == "incoming"
            sched = SchedParams(min_words=self.cfg.mt.min_words_partial,
                                final_timeout_sec=self.cfg.mt.final_timeout_sec,
                                context_turns=self.cfg.mt.context_turns, partials_enabled=partials)
            tr = LaneTranslator(ln, src, dst, tset, self._on_mt, sched, glossary, self.gate, self.health.backend)
            src_dev = self.cfg.audio.incoming_source if ln == "incoming" else self.cfg.audio.mic
            port_cable = getattr(self.router, "capture_device", "")  # Windows / macOS: the cable (DL-94)
            if ln == "incoming" and port_cable:
                src_dev = port_cable
            elif ln == "incoming" and "incoming" in self.dub_sinks:
                src_dev = IN_SINK  # dubbing: their sound is recorded from the interception sink
            cap = AudioCapture(
                ln, src_dev,
                self.cfg.audio.capture_tool,
                on_backlog=partial(self._cap_backlog, ln),
                on_reconnect=partial(self._on_reconnect, ln),
                on_error=partial(self._cap_error, ln),
                on_recovered=partial(self._cap_recovered, ln),
            )
            self.lanes[ln] = LaneRuntime(ln, cap, pipe, tr, ex)
        self._setup_selfcheck(glossary)
        self._setup_theirs(glossary)
        self.chat.shares = [m for m in SHARES if (m != "subtitles" or "outgoing" in self.lanes)
                            and (m != "theirs" or "incoming" in self.lanes)]
        if "outgoing" in self.lanes and "incoming" in self.lanes:
            inc, out = self.lanes["incoming"].pipeline, self.lanes["outgoing"].pipeline
            gate_db = self.cfg.audio.mic_gate_dbfs
            out.gate.suppressed = lambda: inc.speaking and out.level_db < gate_db
        s = self.cfg.session
        with contextlib.suppress(OSError):
            if n := prune(s.keep_days):
                log.info("old session logs deleted", count=n)
        if s.save_transcript or s.save_audio:
            # speech text and sound: private to the user (dir 0700, files 0600 regardless of umask)
            self.slog = SessionLog(self.cfg, {
                "their": s.their, "mine": s.mine, "translator": self.plan.mode,
                "lanes_detail": {ln: {"langs": self.cfg.lane_langs(ln), "fast": self.plans[ln].mode,
                                      "asr": choices[ln].backend if ln in choices else "same as incoming",
                                      "careful": self.cfg.lane_engine(ln, "careful")}
                                 for ln in enabled},
                "asr": {ln: choices[ln].model for ln in choices}, "lanes": enabled,
                "scope": self.cfg.overlay.incoming.scope, "refine": self.cfg.mt.refine.model_dump()})

    async def _setup_routing(self, enabled: list[Lane]) -> None:
        """Dubbing (DL-55): intercept the sound before the captures start; a guard undoes it if we die.
        A mirrored lane 2 (the same sound in a second language) is dubbed into the virtual microphone:
        I hear my language, the other side of the call hears theirs (DL-57)."""
        d = self.cfg.dub
        want = [ln for ln in enabled if d.lane(ln).enabled]
        own = [ln for ln in enabled if not self.cfg.mirrored(ln)]
        linux = sys.platform.startswith("linux")
        try:
            if await (restore_stale() if linux else portroute.restore_stale()):
                log.warning("audio routing of a previous session that ended abnormally was restored")
        except Exception as e:
            log.warning("cannot check for a stale audio routing", error=str(e))
        # macOS cannot record what the speakers play: the computer's sound goes through BlackHole even
        # for subtitles alone, at full volume (DL-94)
        listen_only = sys.platform == "darwin" and "incoming" in enabled and "incoming" not in want
        if not want and not listen_only:
            self.startup.skip("dub")
            return
        self.startup.begin("dub", ", ".join(want) or "incoming")
        self.router = AudioRouter() if linux else portroute.PortRouter()
        if listen_only:
            try:
                await self.router.intercept_incoming(100, 0.0, None, d.output_device)
            except Exception as e:
                log.warning("the computer's sound cannot be captured", error=str(e))
                self.startup.fail("dub", str(e))
                self.health.backend("capture-incoming", False, str(e))
                await self.router.restore()
                self.router = None
                return
            if not want:
                self.startup.done("dub")
                await self._spawn_guard()
                return
            # and lane 2 is dubbed too (into the virtual microphone): on to that below
        try:
            if "incoming" in want:
                self.dub_sinks["incoming"] = await self.router.intercept_incoming(
                    d.incoming.original_volume, d.incoming.original_voice_cut_db, await self._separation(),
                    d.output_device)
            if "outgoing" in want:
                original = None  # my real microphone
                if self.cfg.mirrored("outgoing"):  # the film's own sound, quieter, under the dub
                    original = f"{IN_SINK}.monitor" if "incoming" in self.dub_sinks else "@DEFAULT_MONITOR@"
                self.dub_sinks["outgoing"] = await self.router.virtual_mic(
                    d.outgoing.original_volume, original, d.outgoing.original_voice_cut_db,
                    d.outgoing.background_volume if d.incoming.separate_voice else None)
            if await self.router.start_separation():
                self._tasks.append(asyncio.create_task(self._watch_separation(), name="separate"))
        except Exception as e:
            log.warning("audio interception failed: dubbing off", error=str(e))
            self.startup.fail("dub", str(e))
            await self.router.restore()
            self.router, self.dub_sinks = None, {}
            return
        await self._spawn_guard()
        from callsubs.tts.engines import create as create_tts

        for ln, sink in self.dub_sinks.items():
            try:
                engine = create_tts(self.cfg, ln, self.cfg.lane_langs(ln)[1])
            except Exception as e:
                log.warning("no voice for dubbing", lane=ln, error=str(e))
                continue
            voices = self._speaker_voices(ln, engine)
            self.dubbers[ln] = Dubber(ln, engine, make_player(sink, ln), d.lane(ln), d.max_lag_sec,
                                      pauses=PausePolicy(d.follow_pauses, d.pause_scale, d.max_pause_sec,
                                                         d.sentence_pause_sec),
                                      voices=voices,
                                      speaker_of=(lambda utt, pos, ln=ln: self.store.speaker_of(ln, utt, pos))  # type: ignore[misc]
                                      if voices is not None else None)
        if d.collect_my_voice and "outgoing" in own and not self.cfg.mirrored("outgoing"):
            self.voice = VoiceCollector(self.cfg.lane_langs("outgoing")[0])
            log.info("collecting my voice samples", path=str(self.voice.dir))

    async def _separation(self) -> tuple[str, int] | None:
        """(model, background %) when the original's voice should be separated from its background (DL-76)."""
        from callsubs import models

        dl = self.cfg.dub.incoming
        if not dl.separate_voice or not sys.platform.startswith("linux"):  # the worker needs PipeWire
            return None
        loop = asyncio.get_running_loop()
        if not await loop.run_in_executor(None, models.nvidia_ok):
            log.warning("voice separation needs an NVIDIA GPU: the original plays as it is")
            return None
        name = dl.separation_model
        if not models.is_installed(name):
            try:
                await loop.run_in_executor(None, models.download, name)  # 30 MB, once
            except Exception as e:
                log.warning("voice separation model download failed", error=str(e))
                return None
        return str(models.model_path(name)), dl.background_volume

    async def _watch_separation(self) -> None:
        """The separation worker died (GPU out of memory, too slow …): the plain original takes over."""
        router = self.router
        if router is None or router.separator is None or router.separator.done is None:
            return
        rc = await router.separator.done
        if self.router is not router or router.separator is None:
            return  # stopped on purpose
        log.warning("voice separation stopped: the original plays as it is", rc=rc)
        self.health.backend("separate", False, f"exited {rc}")
        with contextlib.suppress(Exception):
            await router.separation_failed()

    def _speaker_voices(self, ln: Lane, engine: Any) -> Any:
        """Other voices for other speakers (DL-72): Piper voices of the language, or the service's ids."""
        from callsubs import models
        from callsubs.config import provider_ref
        from callsubs.tts.engines import OpenAITTSEngine, PiperEngine, piper_voices
        from callsubs.tts.voiceset import SpeakerVoices

        dl = self.cfg.dub.lane(ln)
        sp = self.cfg.speakers
        src_lane: Lane = "incoming" if self.cfg.mirrored(ln) else ln
        if not (dl.voice_per_speaker and sp.enabled and getattr(sp, src_lane, False)):
            return None
        lang = self.cfg.lane_langs(ln)[1]

        def gender(v: str) -> str | None:
            info = models.voice_info(v)
            return str(info["gender"]) if info and info.get("gender") else None

        if isinstance(engine, PiperEngine):
            names = dl.speaker_voices or [v for v in piper_voices(lang) if models.is_installed(v)]
            make: Any = PiperEngine
            main = engine.voice
        elif isinstance(engine, OpenAITTSEngine) and dl.speaker_voices:
            pname = provider_ref(dl.engine)
            assert pname is not None
            names = dl.speaker_voices
            main = dl.voice

            def make(v: str) -> Any:
                return OpenAITTSEngine(pname, self.cfg.providers[pname], v)
        else:
            return None  # a clone / command / plugin speaks with its one voice
        cands = [(v, gender(v)) for v in names]
        if not [v for v, _ in cands if v != main]:
            return None
        return SpeakerVoices(engine, main, cands, make, max_voices=min(4, len(sp.palette) or 4))

    async def _spawn_guard(self) -> None:
        """Detached on purpose (no PDEATHSIG): it must outlive a crashed core to restore the sound."""
        assert self.router is not None
        with contextlib.suppress(OSError):
            await asyncio.create_subprocess_exec(
                *proc.module_argv("callsubs.audio.guard"), "--pid", str(os.getpid()),
                "--state", str(self.router.path), stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                # Windows: out of the core's kill-on-close job (else it dies with the core) and windowless
                **({"creationflags": 0x01000000 | 0x08000000} if sys.platform == "win32"
                   else {"start_new_session": True}))

    async def _start_dubbers(self) -> None:
        for ln, dub in list(self.dubbers.items()):
            try:
                await dub.start()
            except Exception as e:
                log.warning("dubbing voice failed to start", lane=ln, error=str(e))
                self.health.backend(f"dub-{ln}", False, str(e)[:120])
                del self.dubbers[ln]
                continue
            self._tasks.append(asyncio.create_task(dub.run(), name=f"dub-{ln}"))
        if self.router is not None:
            self.startup.done("dub")

    async def start(self) -> None:
        if assist_available(self.cfg) and "incoming" in self.lanes:
            self.assistant = Assistant(self.cfg, self.store.show_assist, self.health.backend)
            self.store.on_question = self._on_question
            self._background(self._start_assistant())
        self._setup_refiner()
        rq = self.cfg.mt.refine
        if rq.questions and (rq.questions_fast or self.store.refine_enabled):
            from callsubs.questions import PhraseAudio

            self.phrase_audio = {ln: PhraseAudio() for ln in self.lanes}
        self._setup_speakers()
        if self.want_tray:
            self._spawn_child("tray", proc.module_argv("callsubs.tray"), restart=False)
        for ln, lane in self.lanes.items():
            self._tasks += [
                asyncio.create_task(lane.capture.run(), name=f"capture-{ln}"),
                asyncio.create_task(self._lane_loop(lane), name=f"lane-{ln}"),
                asyncio.create_task(lane.translator.run(), name=f"mt-{ln}"),
            ]
        for ln, mtr in self.mirrors.items():
            self._tasks.append(asyncio.create_task(mtr.run(), name=f"mt-{ln}"))
        for name, feed in (("selfcheck", self.chat), ("theirs", self.their)):
            if feed.selfcheck is not None and feed.selfcheck.translator is not None:
                self._tasks.append(asyncio.create_task(feed.selfcheck.translator.run(), name=f"mt-{name}"))
        if self.cfg.chat.enabled:
            self._chat_set(True, persist=False)
        sm = self.cfg.share_mode
        if sm.auto_detect and (os.environ.get("DISPLAY") or os.environ.get("XDG_SESSION_TYPE") == "wayland"):
            self.share_watcher = ShareWatcher(self._on_share_detected, sm.detect_patterns)
            self._tasks.append(asyncio.create_task(self.share_watcher.run(), name="share-watcher"))
        self.watcher = DefaultDeviceWatcher([lane.capture for lane in self.lanes.values()])
        self._tasks.append(asyncio.create_task(self.watcher.run(), name="device-watcher"))
        self._tasks.append(asyncio.create_task(self._ticker(), name="ticker"))
        if self.refiner is not None:
            self._tasks.append(asyncio.create_task(self.refiner.run(), name="refiner"))
        if self.dubbers or self.router is not None:
            self._background(self._start_dubbers())
            self._tasks.append(asyncio.create_task(self._follow_streams(), name="follow-streams"))
        method = await self.hotkeys.start() if self.want_hotkeys else "off"
        if method == "overlay":  # macOS: the overlay process registers them and reports presses
            self.store.hotkeys = self.hotkeys.bindings()
            self.overlay_server.broadcast(self.store.snapshot()[0])
        if paths.on_battery():
            log.warning("on battery: CPU/GPU are power-limited, expect slower subtitles — plug in the charger")
            self.startup.warn("battery")
        self.startup.done("capture")
        self.startup.ready()
        log.info("ready", lanes=list(self.lanes), hotkeys=method, overlay_socket=str(self.overlay_server.path),
                 startup_ms=self.startup.total_ms())

    # ================================================================== lane processing

    async def _lane_loop(self, lane: LaneRuntime) -> None:
        loop = asyncio.get_running_loop()
        q = lane.capture.queue
        while True:
            frames: list[Frame] = [await q.get()]
            while not q.empty():
                frames.append(q.get_nowait())
            if self.store.paused:
                continue
            pcm = np.concatenate([f.pcm for f in frames])
            t_end = frames[-1].t
            if self.slog is not None:
                self.slog.pcm(lane.name, pcm)
            if self.voice is not None and lane.name == "outgoing":
                self.voice.feed(pcm)
            pa = self.phrase_audio.get(lane.name)
            if pa is not None:
                pa.feed(pcm)
            try:
                events = await loop.run_in_executor(lane.executor, lane.pipeline.process, pcm, t_end)
            except Exception as e:
                log.exception("ASR failure", lane=lane.name, error=str(e))
                self.health.backend(f"asr-{lane.name}", False, str(e))
                await asyncio.sleep(0.5)
                continue
            wall_end = time.monotonic()
            for ev in events:
                lag = max(0.0, t_end - getattr(ev, "t", t_end))
                if self.slog is not None:
                    self._log_marks(lane, ev, lag)
                if self.voice is not None and lane.name == "outgoing":
                    self._voice_marks(lane, ev, lag)
                if lane.name in self.phrase_audio:
                    self._phrase_marks(lane, ev, lag)
                self._dispatch(lane, ev, wall_end - lag)
            self.health.update_load(lane.name, lane.capture.backlog_ms, lane.pipeline.rtf.value,
                                    lane.capture.dropped_frames)

    def _dispatch(self, lane: LaneRuntime, ev: Event, wall: float) -> None:
        ln = lane.name
        if isinstance(ev, SpeechStart):
            self.health.speech_start(ln, wall)
        elif isinstance(ev, SpeechEnd):
            lane.speech_end_wall = wall
        elif isinstance(ev, AsrPartial):
            if lane.open_utt != ev.utt_id:
                lane.open_utt = ev.utt_id
                lane.utt_start_wall[ev.utt_id] = wall
            if ln == "incoming":
                self.bleed.heard(ev.utt_id, ev.text, lane.utt_start_wall.get(ev.utt_id, wall))
            elif self.cfg.audio.bleed_filter and self._is_bleed(lane, ev.utt_id, ev.text):
                return
            self.health.asr_partial(ln, ev.utt_id)
            if self._assist_live() and ln == "incoming" and self.store._is_new(ln, ev.utt_id):
                self.assistant.them_speaking()  # type: ignore[union-attr]
            self.store.on_asr(ev)
            lane.translator.on_partial(ev)
            self._mirror(ln, ev)
            self._self_check(ln, ev)
        elif isinstance(ev, AsrFinal):
            if ev.revision == 0:
                lane.utt_end_wall[ev.utt_id] = lane.speech_end_wall if lane.speech_end_wall > \
                    lane.utt_start_wall.get(ev.utt_id, wall) else wall
                self.health.speech_end(ln, ev.utt_id, lane.speech_end_wall or wall)
                self.health.asr_final(ln, ev.utt_id)
            if ln == "incoming":
                self.bleed.heard(ev.utt_id, ev.text, lane.utt_start_wall.get(ev.utt_id, wall))
            elif self.cfg.audio.bleed_filter and self._is_bleed(lane, ev.utt_id, ev.text):
                log.info("outgoing utterance suppressed as echo of incoming", utt=ev.utt_id)
                self.store.discard(ln, ev.utt_id)
                return
            self.store.on_asr(ev)
            lane.translator.on_final(ev)
            self._mirror(ln, ev)
            self._self_check(ln, ev)
            if self._assist_live() and ev.revision == 0 and ev.text:
                assert self.assistant is not None
                if ln == "incoming":
                    self.assistant.heard(ev.text)
                else:  # I answered: the suggestion has served its purpose
                    self.assistant.said(ev.text)
                    self.store.clear_assist()
        if len(lane.utt_start_wall) > 200:
            for k in sorted(lane.utt_start_wall)[:100]:
                del lane.utt_start_wall[k]
                lane.utt_end_wall.pop(k, None)

    def _utt_gap(self, ln: Lane, utt: int) -> float | None:
        """The speaker's silence before this utterance: its start − the end of the previous one (DL-71)."""
        lane = self.lanes.get(ln) or (self.lanes.get("incoming") if self.cfg.mirrored(ln) else None)
        if lane is None:
            return None
        start = lane.utt_start_wall.get(utt)
        prev = [u for u in lane.utt_end_wall if u < utt]
        if start is None or not prev:
            return None
        return max(0.0, start - 0.4 - lane.utt_end_wall[max(prev)])  # first partial ≈ 0.4 s after the speech

    def _utt_seconds(self, ln: Lane, utt: int) -> float | None:
        """How long the original utterance lasted (first words → final), for fitting the dub."""
        lane = self.lanes.get(ln) or (self.lanes.get("incoming") if self.cfg.mirrored(ln) else None)
        if lane is None:
            return None
        start = lane.utt_start_wall.get(utt)
        end = lane.utt_end_wall.get(utt)
        if start is None or end is None or end <= start:
            return None
        return end - start + 0.4  # the first partial appears ~0.4 s after the speech starts

    def _phrase_marks(self, lane: LaneRuntime, ev: Event, lag: float) -> None:
        pa = self.phrase_audio[lane.name]
        if isinstance(ev, AsrPartial):
            pa.begin(ev.utt_id, lag)
        elif isinstance(ev, AsrFinal) and ev.revision == 0:
            clip = pa.end(ev.utt_id, lag)
            if clip is not None:
                rq = self.cfg.mt.refine
                if rq.questions and (rq.questions_fast or self.store.refine_enabled):
                    self._background(self._measure_rise(lane.name, ev.utt_id, clip))
                if lane.name in self.speakers:
                    self._background(self._measure_speaker(lane.name, ev.utt_id, clip))

    async def _measure_rise(self, ln: Lane, utt: int, clip: Any) -> None:
        from callsubs.questions import final_rise

        loop = asyncio.get_running_loop()
        try:
            rise = await loop.run_in_executor(self._pitch_ex, final_rise, clip)
        except Exception:
            return
        self.store.set_rise(ln, utt, rise)
        if ln == "incoming":
            for mln in self.mirrors:  # the same phrase in a second language
                self.store.set_rise(mln, utt, rise)

    def _on_question(self, ln: Lane, utt: int, src: str) -> None:
        """A phrase of the other side turned out to be a question (DL-80): a suggestion that answers it."""
        if ln == "incoming" and self.assistant is not None and self._assist_live():
            self.assistant.asked(src)

    def _setup_speakers(self) -> None:
        """Who is speaking (DL-69): a voice embedding of every finished phrase, clustered per lane."""
        from callsubs import models
        from callsubs.questions import PhraseAudio
        from callsubs.speakers import Embedder, SpeakerTracker

        sp = self.cfg.speakers
        lanes = [ln for ln in self.lanes if sp.enabled and getattr(sp, ln, False)]
        if not lanes:
            return
        if not models.is_installed("wespeaker-resnet34"):
            log.warning("speakers: model wespeaker-resnet34 not installed (callsubs models download "
                        "wespeaker-resnet34)")
            return
        try:
            self._embedder = Embedder(str(models.model_path("wespeaker-resnet34")))
        except Exception as e:
            log.warning("speakers: embedder failed", error=str(e))
            return
        for ln in lanes:
            self.speakers[ln] = SpeakerTracker(sp.threshold, sp.min_new_sec, len(sp.palette) or 8)
            self.phrase_audio.setdefault(ln, PhraseAudio())
        log.info("speakers on", lanes=lanes)

    def _voice_segments(self, clip: Any) -> list[tuple[int, int, Any]]:
        """(start, end sample, embedding) of each person in the phrase: one segment, or — for a long
        phrase — the parts between speaker changes found in 1.5 s windows (DL-74)."""
        import numpy as np

        from callsubs.speakers import HOP_SEC, SR, change_points, windows

        sp = self.cfg.speakers
        if not sp.split or len(clip) < sp.split_min_sec * SR:
            return [(0, len(clip), self._embedder(clip))]
        embs = [self._embedder(w) for w in windows(clip)]
        starts = change_points(embs)
        if len(starts) == 1:
            m = np.sum(embs, axis=0)
            return [(0, len(clip), m / max(1e-9, float(np.linalg.norm(m))))]
        out = []
        for k, a in enumerate(starts):
            b = starts[k + 1] if k + 1 < len(starts) else len(embs)
            m = np.sum(embs[a:b], axis=0)
            out.append((int(a * HOP_SEC * SR), int(b * HOP_SEC * SR) if b < len(embs) else len(clip),
                        m / max(1e-9, float(np.linalg.norm(m)))))
        return out

    async def _measure_speaker(self, ln: Lane, utt: int, clip: Any) -> None:
        loop = asyncio.get_running_loop()
        try:
            segs = await loop.run_in_executor(self._pitch_ex, self._voice_segments, clip)
        except Exception as e:
            log.debug("speakers: embedding failed", error=str(e))
            return
        who: list[tuple[float, int, Any]] = []  # (share of the phrase's time, voice, its sound)
        for a, b, emb in segs:
            n = self.speakers[ln].assign(emb, (b - a) / 16000)
            if n is not None and (not who or who[-1][1] != n):
                who.append((a / max(1, len(clip)), n, clip[a:b]))
        if not who:
            return
        for _, n, part in who:
            for dln, dub in self.dubbers.items():  # a voice of the same sex for a new speaker (DL-72)
                if dub.voices is not None and n not in dub.voices.assigned \
                        and (dln == ln or (ln == "incoming" and self.cfg.mirrored(dln))):
                    from callsubs.speakers import median_pitch

                    with contextlib.suppress(Exception):
                        dub.voices.add_pitch(n, await loop.run_in_executor(self._pitch_ex, median_pitch, part))
        n0 = who[0][1]
        turns = [(round(f, 3), n) for f, n, _ in who[1:]]
        self.store.set_speaker(ln, utt, n0, turns)
        if ln == "incoming":
            for mln in self.mirrors:  # the same voice in a second language
                self.store.set_speaker(mln, utt, n0, turns)
        if self.slog is not None:
            rec: dict[str, Any] = {"type": "speaker", "lane": ln, "utt": utt, "speaker": n0}
            if turns:
                rec["turns"] = turns
            self.slog.write(rec)

    def _voice_marks(self, lane: LaneRuntime, ev: Event, lag: float) -> None:
        assert self.voice is not None
        if isinstance(ev, AsrPartial):
            self.voice.start(ev.utt_id, lag)
        elif isinstance(ev, AsrFinal) and ev.revision == 0 and ev.text \
                and self.voice.finish(ev.utt_id, ev.text, lag) is not None:
            log.debug("voice sample saved", utt=ev.utt_id)

    def _assist_live(self) -> bool:
        """Reply suggestions are generated: not while the conversation panel is on (unless allowed)."""
        return self.assistant is not None and not (self.chat.on and not self.cfg.chat.assist)

    def _self_check(self, ln: Lane, ev: AsrPartial | AsrFinal) -> None:
        """My speech, also translated into the language I read (conversation panel, DL-98); theirs into
        their language while their copy is shown (DL-99)."""
        if self.store.paused:
            return
        for feed in (self.chat, self.their):
            sc = feed.selfcheck
            if ln == feed.own and sc is not None and feed.on:
                sc.heard(ev)

    def _mirror(self, ln: Lane, ev: AsrPartial | AsrFinal) -> None:
        """The first lane's speech also goes to lanes that translate it into another language."""
        if ln != "incoming":
            return
        for mln, mtr in self.mirrors.items():
            mev = replace(ev, lane=mln)
            if isinstance(mev, AsrPartial):
                self.health.asr_partial(mln, mev.utt_id)
                self.store.on_asr(mev)
                mtr.on_partial(mev)
            else:
                self.store.on_asr(mev)
                mtr.on_final(mev)

    def _log_marks(self, lane: LaneRuntime, ev: Event, lag: float) -> None:
        """Positions of an utterance in the session audio file."""
        assert self.slog is not None
        if isinstance(ev, SpeechStart):
            lane.speech_start_lag = lag
        elif isinstance(ev, AsrPartial) and lane.open_utt != ev.utt_id:
            # first words of a new utterance: it began at the VAD speech start (if one is pending)
            start_lag = lane.speech_start_lag if lane.speech_start_lag is not None else lag
            self.slog.mark(lane.name, ev.utt_id, "audio_t0", start_lag)
            lane.speech_start_lag = None
        elif isinstance(ev, AsrFinal) and ev.revision == 0:
            self.slog.mark(lane.name, ev.utt_id, "audio_t1", lag)

    def _is_bleed(self, lane: LaneRuntime, utt: int, text: str) -> bool:
        start = lane.utt_start_wall.get(utt, time.monotonic())
        return self.bleed.is_bleed(text, start, time.monotonic())

    def _on_mt(self, r: MtResult) -> None:
        self.store.on_mt(r)
        dub = self.dubbers.get(r.lane)
        if dub is not None and dub.ready and not self.store.paused:
            if r.final:
                dub.say(r.utt_id, r.text or r.src_text, self._utt_seconds(r.lane, r.utt_id),
                        self._utt_gap(r.lane, r.utt_id))
            elif self.cfg.dub.early and r.text and r.unstable_from:
                dub.say_early(r.utt_id, r.text[:r.unstable_from], self._utt_gap(r.lane, r.utt_id))
        if r.text:
            self.health.text_shown(r.lane, r.utt_id, r.final)
            if self.startup.first_text is None and r.lane == "incoming":
                self.startup.text_shown()
        if r.final and self.slog is not None and (r.text or r.src_text):
            u = self.health.utts.get((r.lane, r.utt_id))
            timings: dict[str, float | None] = {}
            if u is not None:
                timings = {
                    "first_text_ms": _ms(u.first_text, u.speech_start),
                    "final_after_end_ms": _ms(u.final_text, u.speech_end),
                    "asr_final_after_end_ms": _ms(u.asr_final, u.speech_end),
                }
            self.slog.utterance(r.lane, r.utt_id, r.src_text, r.text, r.translator, r.untranslated, timings)

    def _cap_backlog(self, ln: Lane, ms: float) -> None:
        lane = self.lanes[ln]
        self.health.update_load(ln, ms, lane.pipeline.rtf.value, lane.capture.dropped_frames)

    def _cap_error(self, ln: Lane, msg: str) -> None:
        self.health.backend(f"capture-{ln}", False, msg)

    def _cap_recovered(self, ln: Lane) -> None:
        self.health.backend(f"capture-{ln}", True, "ok")

    def _on_reconnect(self, ln: Lane, reason: str) -> None:
        self._background(self._force_end(self.lanes[ln]))

    async def _force_end(self, lane: LaneRuntime) -> None:
        """Close the open utterance in the lane's own thread (never concurrently with process())."""
        loop = asyncio.get_running_loop()
        events = await loop.run_in_executor(lane.executor, lane.pipeline.force_end, lane.capture.samples / 16000)
        for ev in events:
            self._dispatch(lane, ev, time.monotonic())

    def _set_partials(self, ln: Lane, enabled: bool) -> None:
        if ln in self.mirrors:
            self.mirrors[ln].p.partials_enabled = enabled and self.cfg.mt.translate_outgoing_partials
            return
        lane = self.lanes.get(ln)
        if lane is None:
            return
        lane.pipeline.partials_enabled = enabled
        lane.translator.p.partials_enabled = enabled and (self.cfg.mt.translate_outgoing_partials or ln == "incoming")

    async def _ticker(self) -> None:
        while True:
            await asyncio.sleep(0.2)
            self.store.tick()
            self.startup.tick()
            for ln, tr in self._translators().items():
                m = tr.metrics
                if m.first_token_ms or m.last_token_ms:
                    self.health.mt_times(ln, list(m.first_token_ms), list(m.last_token_ms))
                    m.first_token_ms.clear()
                    m.last_token_ms.clear()

    async def _follow_streams(self) -> None:
        """Apps that pin their output device bypass the new default: move them into the interception."""
        warned: set[str] = set()
        while True:
            await asyncio.sleep(2.0)
            if self.router is not None:
                with contextlib.suppress(Exception):
                    await self.router.follow_new_streams()
                with contextlib.suppress(Exception):
                    for app_name, sink in await self.router.stolen():
                        if sink not in warned:  # once per foreign output: the user decides what to do
                            warned.add(sink)
                            log.warning("another program moved CallSubs sound to its own output", stream=app_name,
                                        output=sink)
                            self.health.backend("routing", False, f"another program moved the dub to '{sink}': "
                                                "close it or set it to pass sound through")

    def _translators(self) -> dict[Lane, LaneTranslator]:
        return {**{ln: lane.translator for ln, lane in self.lanes.items()}, **self.mirrors}

    # ================================================================== overlay / control

    def _snapshot(self) -> list[dict[str, Any]]:
        return self.store.snapshot()

    def _on_overlay(self, m: dict[str, Any]) -> None:
        if m.get("t") == "ready":
            self.store.monitors = list(m.get("monitors") or [])
            names = [x.get("name") for x in self.store.monitors]
            log.info("overlay connected", backend=m.get("backend"), monitors=names)
        elif m.get("t") == "error":
            log.warning("overlay error", msg=m.get("msg"))
        elif m.get("t") == "broadcast_closed":
            self.cfg.broadcast.enabled = False  # the user closed the window: off until switched on again
            log.info("broadcast window closed")
        elif m.get("t") == "broadcast_lost":
            log.warning("broadcast source window closed: choose it again in the panel")
            self.store.broadcast_lost = True
        elif m.get("t") == "hotkey" and self.store.hotkeys:
            action = str(m.get("action") or "")
            if action in self.store.hotkeys:
                self._on_hotkey(action)
        elif m.get("t") == "moved":
            lane, mon = str(m.get("lane") or ""), str(m.get("monitor") or "")
            try:
                x, y = float(m.get("x_pct", 50)), float(m.get("y_pct", 90))
            except (TypeError, ValueError):
                return
            x, y = min(max(x, 0.0), 100.0), min(max(y, 0.0), 100.0)
            if self.store.moved(lane, mon, x, y):
                self._persist_position(lane)

    def _on_share_detected(self, sharing: bool) -> None:
        hide = self.cfg.share_mode.auto_action == "hide_all"
        if sharing:
            already = self.store.hidden_all if hide else self.store.share_active
            if not already:
                self.store.hide_all("on") if hide else self.store.share_mode("on")
                self._auto_share = True
        elif self._auto_share:
            self.store.hide_all("off") if hide else self.store.share_mode("off")
            self._auto_share = False
        self._sync_chat_view()

    def _on_hotkey(self, action: str) -> None:
        cmd = {"toggle_incoming": {"cmd": "toggle", "lane": "incoming"},
               "toggle_outgoing": {"cmd": "toggle", "lane": "outgoing"},
               "share_mode": {"cmd": "share_mode", "arg": "toggle"},
               "pause": {"cmd": "resume" if self.store.paused else "pause"},
               "hide_all": {"cmd": "hide_all", "arg": "toggle"},
               "scope": {"cmd": "scope", "arg": "next"},
               "assist": {"cmd": "assist", "arg": "toggle"},
               "move": {"cmd": "move_mode", "arg": "toggle"},
               "chat": {"cmd": "chat", "arg": "toggle"},
               "quit": {"cmd": "quit"}}.get(action)
        if cmd is not None:
            self._background(self._on_control(cmd))

    async def _on_control(self, req: dict[str, Any]) -> dict[str, Any]:
        cmd = req.get("cmd")
        lane = req.get("lane")
        if cmd in ("toggle", "show", "hide"):
            if lane not in LANES:
                return {"ok": False, "error": "lane must be incoming or outgoing"}
            if cmd == "toggle":
                visible = self.store.toggle(lane)
            else:
                self.store.set_visible(lane, cmd == "show")
                visible = self.store.views[lane].visible
            return {"ok": True, "lane": lane, "visible": visible}
        if cmd in ("share_mode", "hide_all"):
            self._auto_share = False  # a manual choice wins over the detector
        if cmd == "share_mode":
            arg = str(req.get("arg") or "toggle")
            if arg not in ("on", "off", "toggle"):
                return {"ok": False, "error": "share_mode arg must be on|off|toggle"}
            on = self.store.share_mode(arg)
            self._sync_chat_view()
            return {"ok": True, "share_mode": on}
        if cmd in ("hide_all", "assist"):
            arg = str(req.get("arg") or "toggle")
            if arg not in ("on", "off", "toggle"):
                return {"ok": False, "error": f"{cmd} arg must be on|off|toggle"}
            if cmd == "hide_all":
                hidden = self.store.hide_all(arg)
                self._sync_chat_view()
                return {"ok": True, "hidden_all": hidden}
            if self.assistant is None:
                return {"ok": False, "error": "reply suggestions are off: `callsubs models download "
                        f"{self.cfg.assist.model}` and [assist] enabled = true"}
            return {"ok": True, "assist": self.store.set_assist(arg)}
        if cmd == "chat_share":
            mode = str(req.get("arg") or "")
            if mode not in SHARES:
                return {"ok": False, "error": f"chat_share arg must be one of {'|'.join(SHARES)}"}
            if not self.chat.on and mode != "off":
                return {"ok": False, "error": "the conversation panel is off"}
            if mode not in self.chat.shares:
                return {"ok": False, "error": f"{mode} is not available (my microphone lane is off?)"}
            return {"ok": True, "chat_share": self._chat_share(mode)}
        if cmd in ("chat", "chat_share_out"):
            arg = str(req.get("arg") or "toggle")
            if arg not in ("on", "off", "toggle"):
                return {"ok": False, "error": f"{cmd} arg must be on|off|toggle"}
            if cmd == "chat":
                return {"ok": True, "chat": self._chat_set(not self.chat.on if arg == "toggle" else arg == "on")}
            if not self.chat.on:
                return {"ok": False, "error": "the conversation panel is off"}
            if "outgoing" not in self.lanes:
                return {"ok": False, "error": "my microphone lane is off"}
            on = not self.chat.share_out if arg == "toggle" else arg == "on"
            self._chat_share("subtitles" if on else "off" if self.chat.share_out else self.chat.share)
            return {"ok": True, "chat_share_out": self.chat.share_out}
        if cmd == "scope":
            lanes = [lane] if lane in LANES else list(self._translators())
            try:
                return {"ok": True, "scope": self.store.set_scope(lanes, str(req.get("arg") or "next"))}
            except ValueError as e:
                return {"ok": False, "error": str(e)}
        if cmd == "pause":
            await self._pause(True)
            return {"ok": True, "paused": True}
        if cmd == "resume":
            await self._pause(False)
            return {"ok": True, "paused": False}
        if cmd == "quit":
            self.stop_event.set()
            return {"ok": True}
        if cmd == "status":
            st = self.store.state()
            st.update({"ok": True, "translator": self.plan.mode if self.plan else None,
                       "translators": {ln: p.mode for ln, p in self.plans.items()},
                       "langs": {ln: list(self.cfg.lane_langs(ln)) for ln in self._translators()},
                       "uptime_sec": round(time.monotonic() - self.started),
                       "overlay_clients": self.overlay_server.connected,
                       "chat_clients": self.chat_server.connected,
                       "chat_share_out": self.chat.share_out,
                       "chat_share": self.chat.share,
                       "chat_their_clients": self.their_server.connected,
                       "chat_ver": self.chat_ver,
                       "sharing_detected": bool(self.share_watcher and self.share_watcher.sharing),
                       "startup": self.startup.state(),
                       "refine": self.refiner.stats() if self.refiner else None,
                       "session_log": str(self.slog.dir) if self.slog else None,
                       "dub": {ln: d.stats() for ln, d in self.dubbers.items()},
                       "routing": {"real_sink": self.router.state.real_sink, "mic": "CallSubs-Microphone"
                                   if "outgoing" in self.dub_sinks else None} if self.router else None,
                       "voice_samples": self.voice.saved if self.voice else None,
                       "pid": os.getpid(),
                       "levels": {ln: round(lane.pipeline.level_db, 1) for ln, lane in self.lanes.items()},
                       "speaking": {ln: lane.pipeline.speaking for ln, lane in self.lanes.items()}})
            return st
        if cmd == "stats":
            out = {"ok": True, **self.health.stats()}
            if self.refiner is not None:
                out["refine"] = self.refiner.stats()
            return out
        if cmd == "history":
            ln: Lane = "outgoing" if lane == "outgoing" else "incoming"
            return {"ok": True, "lane": ln, **self.store.history(ln, int(req.get("since") or 0))}
        if cmd == "speaker_name":
            ln = "outgoing" if lane == "outgoing" else "incoming"
            try:
                n = int(req.get("speaker") or 0)
            except (TypeError, ValueError):
                n = 0
            if n < 1:
                return {"ok": False, "error": "speaker must be a voice number ≥ 1"}
            name = self.store.name_speaker(ln, n, str(req.get("name") or ""))
            if ln == "incoming":
                for mln in self.mirrors:  # the same people in the second language
                    self.store.name_speaker(mln, n, name)
            return {"ok": True, "lane": ln, "speaker": n, "name": name}
        if cmd == "reload":
            return {"ok": True, **self._reload()}
        if cmd == "broadcast":
            arg = str(req.get("arg") or "toggle")
            if arg not in ("on", "off", "toggle"):
                return {"ok": False, "error": "broadcast arg must be on|off|toggle"}
            return {"ok": True, "broadcast": self.store.set_broadcast(arg)}
        if cmd == "move_mode":
            arg = str(req.get("arg") or "toggle")
            if arg not in ("on", "off", "toggle"):
                return {"ok": False, "error": "move_mode arg must be on|off|toggle"}
            return {"ok": True, "move_mode": self.store.set_move_mode(arg)}
        if cmd == "dub_test":
            ln = "outgoing" if lane == "outgoing" else "incoming"
            dub = self.dubbers.get(ln)
            if dub is None or not dub.ready:
                return {"ok": False, "error": f"dubbing of the {ln} lane is off or its voice is still loading"}
            from callsubs.langdata import phrase

            dub.say(0, str(req.get("text") or phrase("dub_test", self.cfg.lane_langs(ln)[1])))
            return {"ok": True}
        if cmd == "preview":
            self.store.preview(str(req.get("lane") or "incoming"))
            return {"ok": True}
        return {"ok": False, "error": f"unknown command {cmd!r}"}

    def _persist_position(self, lane: str) -> None:
        """Write a dragged position into config.toml (only those keys: the panel may have other edits)."""
        from callsubs.config import load_config, save_config

        try:
            on_disk = load_config(self.config_path)
            src = self.cfg.overlay.assist if lane == "assist" else self.cfg.overlay.lane(lane)  # type: ignore[arg-type]
            dst = on_disk.overlay.assist if lane == "assist" else on_disk.overlay.lane(lane)  # type: ignore[arg-type]
            dst.position, dst.x_pct, dst.y_pct, dst.monitor = src.position, src.x_pct, src.y_pct, src.monitor
            save_config(on_disk, self.config_path)
        except Exception as e:  # a broken config file: keep the position for this session only
            log.warning("cannot save the subtitle position", error=str(e))

    # settings that apply without a restart; the rest is reported back as "restart_needed"
    LIVE_SECTIONS = ("overlay", "segment", "share_mode", "ui", "logging", "broadcast", "chat")

    def _reload(self) -> dict[str, Any]:
        """Re-read config.toml (the control panel saved it) and apply what can change live."""
        from callsubs.config import load_config

        new = load_config(self.config_path)
        old = self.cfg
        restart = [name for name in type(old).model_fields
                   if name not in (*self.LIVE_SECTIONS, "mt", "assist") and getattr(old, name) != getattr(new, name)]
        if old.mt.model_copy(update={"refine": new.mt.refine}) != new.mt:
            restart.append("mt")
        if old.mt.refine != new.mt.refine and (old.mt.refine.backend != new.mt.refine.backend
                                               or (self.refiner is None and new.mt.refine.enabled)):
            restart.append("mt.refine")
        if old.assist.model_copy(update={"show_sec": new.assist.show_sec, "enabled": new.assist.enabled}) \
                != new.assist:
            restart.append("assist")
        if old.chat.selfcheck_lang != new.chat.selfcheck_lang:
            restart.append("chat.selfcheck_lang")
        geometry = {k: getattr(old.chat, k) for k in ("monitor", "x", "y", "width", "height")}
        new.chat.selfcheck_lang = old.chat.selfcheck_lang  # applies after a restart
        for key in self._share_saved:  # session-only changes stay until switched off in the panel window
            section, _, rest = key.partition(".")
            obj_new, obj_old = getattr(new, section), getattr(old, section)
            *path, attr = rest.split(".")
            for name in path:
                obj_new, obj_old = getattr(obj_new, name), getattr(obj_old, name)
            setattr(obj_new, attr, getattr(obj_old, attr))
        langs_before = {ln: old.lane_langs(ln) for ln in LANES}, old.chat.their_lang
        for name in self.LIVE_SECTIONS:
            setattr(old, name, getattr(new, name))
        for k, v in geometry.items():  # the window reports where it is; the panel may hold an older copy
            setattr(old.chat, k, v)
        old.mt.refine = new.mt.refine
        old.assist.show_sec = new.assist.show_sec
        if self.refiner is not None:
            self.store.refine_enabled = new.mt.refine.enabled
        if old.assist.enabled != new.assist.enabled and self.assistant is not None:
            old.assist.enabled = new.assist.enabled
            self.store.set_assist("on" if new.assist.enabled else "off")
        self.store.restyle()
        if self.chat.on:
            self.store.set_chat_mode(True, self._chat_keep())
            self.chat_server.broadcast({"t": "chat_style", "style": self.chat.style()})
        if old.chat.enabled != self.chat.on:
            self._chat_set(old.chat.enabled, persist=False)
        elif langs_before != ({ln: old.lane_langs(ln) for ln in LANES}, old.chat.their_lang):
            restart += self._apply_langs()
        log.info("settings reloaded", restart_needed=restart)
        return {"restart_needed": restart}

    async def _pause(self, on: bool) -> None:
        if self.store.paused == on:
            return
        for lane in self.lanes.values():
            lane.capture.paused = on
            if on:
                await self._force_end(lane)
        if on:
            if self.assistant is not None:
                self.assistant.cancel()
            self.store.clear_all()
        self.store.paused = on
        log.info("paused" if on else "resumed")

    async def _warm_up_translation(self) -> None:
        """First real request is slow (cold GPU kernels, empty prompt cache): pay it at startup."""
        local = getattr(self.factory, "_local", None)
        if local is None:
            if any(p.mode != "none" for p in self.plans.values()):
                self.startup.done("translator")
            return
        if not await local.wait_ready(90):
            self.startup.fail("translator", "llama-server did not start")
            return
        from callsubs.mt.base import MTRequest

        self.startup.begin("translator", "warm-up")
        t0 = time.monotonic()
        for ln in self.cfg.lane_langs("incoming"), self.cfg.lane_langs("outgoing"):
            with contextlib.suppress(Exception):
                async for _ in local.translate(MTRequest("incoming", 0, 0, ln[0], ln[1], "Hello, how are you?", False)):
                    pass
        self.startup.done("translator")
        log.info("translation warmed up", ms=round((time.monotonic() - t0) * 1000))

    async def _start_assistant(self) -> None:
        """Translation first: the suggestion model takes only the VRAM that is left (DL-30)."""
        local = getattr(self.factory, "_local", None)
        if local is not None:
            await local.wait_ready(90)
        if self.assistant is not None and not self.stop_event.is_set():
            await self.assistant.start()
            log.info("reply suggestions on", model=self.cfg.assist.model)

    def _setup_refiner(self) -> None:
        """Careful second pass (DL-42): which engine re-translates finished sentences, per lane."""
        local = getattr(self.factory, "_local", None)
        translators: dict[Lane, Any] = {}
        engines: dict[Lane, str] = {}
        for ln in self._translators():
            plan = self.plans.get(ln)
            engine = self.cfg.lane_engine(ln, "careful")
            if plan is None or plan.mode == "none" or engine == "off":
                continue
            if engine == "auto":
                if local is None:
                    continue  # Claude / API finals are already the careful translation
                engine = "local"
            t = self._careful_translator(ln, engine, local)
            if t is not None:
                translators[ln], engines[ln] = t, engine
        if not translators:
            return

        async def idle() -> None:
            # lowest priority: never delays a final or an incoming partial
            while not (self.gate.finals_idle.is_set() and self.gate.incoming_idle.is_set()):
                await self.gate.finals_idle.wait()
                await self.gate.incoming_idle.wait()

        langs = {ln: self.cfg.lane_langs(ln) for ln in self._translators()}
        self.refiner = Refiner(self.store, translators, engines, langs, idle, lambda: self.health.mt_slow,
                               self._on_refined)
        self.store.refine_enabled = True
        self.store.refine_lanes = set(translators)
        self.store.on_finished = lambda ln: self.refiner.kick() if self.refiner else None
        log.info("careful pass on", engines=engines)
        writes: tuple[tuple[str, ChatFeed, Lane], ...] = (("selfcheck", self.chat, "incoming"),
                                                         ("theirs", self.their, "outgoing"))
        for name, feed, wl in writes:
            sc = feed.selfcheck
            if sc is None or sc.translator is None:
                continue
            # the careful engine of the lane that already writes the reader's language, if it does; else
            # the local model
            careful = translators.get(wl) if self.cfg.lane_langs(wl)[1] == sc.dst else None
            careful = careful or local
            if careful is not None:
                sc.careful = True
                self.refiner.extra.append(ExtraSource(name, careful, (sc.src, sc.dst), sc.job, sc.apply,
                                                      engines.get(wl, "local")))
                sc.on_change = partial(self._self_changed, feed)

    def _self_changed(self, feed: ChatFeed, utt: int) -> None:
        feed.self_changed(utt)
        if self.refiner is not None:
            st = feed.selfcheck.texts.get(utt) if feed.selfcheck else None
            if st is not None and st.final and not st.done:
                self.refiner.kick()

    def _careful_translator(self, ln: Lane, engine: str, local: Any) -> Any:
        from callsubs.config import provider_ref

        if engine == "local":
            if local is None:
                log.warning("careful pass: the local model is not running", lane=ln)
            return local
        if engine == "assist":
            server = self._assist_server()
            if server is None:
                log.warning("careful pass: the suggestion model is not installed", lane=ln)
                return None
            t: Any = OpenAIChatTranslator(lambda: f"http://{server.host}:{server.port}/v1"
                                          if server.ready.is_set() else None, careful=True, temperature=0.1)
        elif (name := provider_ref(engine)) is not None:
            t = self.factory.provider(name, ln, careful=True)
        else:
            t = self.factory.claude(engine, ln)
        self._background(t.start())
        return t

    def _assist_server(self) -> Any:
        if self.assistant is not None:
            return self.assistant.server
        if not assist_available(self.cfg.model_copy(update={"assist": self.cfg.assist.model_copy(
                update={"enabled": True})})):
            return None
        self.assistant = Assistant(self.cfg, self.store.show_assist, self.health.backend, suggest=False)
        self._background(self._start_assistant())
        return self.assistant.server

    def _on_refined(self, rec: RefineRecord) -> None:
        if self.slog is not None:
            self.slog.refine(rec.lane, rec.ids, rec.src, rec.fast, rec.refined, rec.ms, rec.engine)

    def _background(self, coro: Any) -> None:
        task = asyncio.ensure_future(coro)
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)

    # ================================================================== conversation panel (DL-98)

    def _notice(self, text: str | None) -> None:
        self.store.set_notice(text)
        self.chat.notice(text)

    def _setup_selfcheck(self, glossary: Glossary) -> None:
        """My utterances in my own language for the conversation panel: a translator of their own on the
        fastest engine that takes any language pair (the local model, or a translation service)."""
        if not self.chat.outgoing_me or "outgoing" not in self.lanes:
            return
        src, dst = self.cfg.selfcheck_langs()
        sc = SelfCheck(src, dst, self.chat.self_changed)
        self.chat.selfcheck = sc
        sc.translator = self._check_translator(src, dst, sc, glossary)
        if sc.translator is not None:
            log.info("self-check translation", src=src, dst=dst)

    def _setup_theirs(self, glossary: Glossary) -> None:
        """The other side's utterances in their own language, for their copy of the panel (DL-99)."""
        if "incoming" not in self.lanes:
            return
        src, dst = self.cfg.theirs_langs()
        sc = SelfCheck(src, dst, self.their.self_changed, lane="incoming")
        self.their.selfcheck = sc
        sc.translator = self._check_translator(src, dst, sc, glossary)

    def _check_translator(self, src: str, dst: str, sc: SelfCheck, glossary: Glossary) -> LaneTranslator | None:
        """A translator of its own for a reader's view, below both lanes in priority (it is scheduled as
        the second lane: it waits for the first lane's partials). Built even when the languages are the
        same now: the switch to native languages may change that during the call."""
        tset: TranslatorSet | None = None
        plans = [p.mode for p in self.plans.values()]
        if hybrid.local_available(self.cfg) and any(m in ("local", "hybrid") for m in plans):
            loc = self.factory.local()
            tset = TranslatorSet(loc, loc, debounce_ms=self.factory.local_debounce())
        else:
            from callsubs.config import provider_ref

            name = next((n for m in plans if (n := provider_ref(m)) is not None), None)
            if name is not None:
                pt = self.factory.provider(name, "outgoing")
                self._background(pt.start())
                tset = TranslatorSet(pt, pt, debounce_ms=self.cfg.mt.debounce_ms_claude)
        if tset is None:
            log.info("no translator for any language pair: the recognised text is shown", reader=sc.lane)
            return None
        sched = SchedParams(min_words=self.cfg.mt.min_words_partial, final_timeout_sec=self.cfg.mt.final_timeout_sec,
                            context_turns=self.cfg.mt.context_turns, partials_enabled=True)
        tr = LaneTranslator("outgoing", src, dst, tset, sc.on_mt, sched, glossary, self.gate,
                            lambda comp, ok, msg: None)
        tr.set_langs(src, dst)
        return tr

    def _chat_snapshot(self) -> list[dict[str, Any]]:
        return self.chat.snapshot()

    def _chat_changed(self, ln: Lane) -> None:
        self.chat.changed(ln)
        self.their.changed(ln)

    def _chat_removed(self, ln: Lane, utt: int) -> None:
        self.chat.removed(ln, utt)
        self.their.removed(ln, utt)

    def _on_chat(self, m: dict[str, Any]) -> None:
        t = m.get("t")
        if t == "chat_ready":
            log.info("conversation panel connected")
        elif t == "chat_closed":
            log.info("conversation panel closed by the user")
            self._chat_set(False)
        elif t == "chat_share":
            mode = str(m.get("mode") or "off")
            if mode in self.chat.shares:
                self._chat_share(mode)
        elif t == "share_out":  # the window before DL-99
            self._chat_share("subtitles" if m.get("on") else "off")
        elif t in ("chat_moved", "chat_geom"):
            try:
                geo = {k: int(m.get(k) or 0) for k in ("x", "y", "width", "height")}
            except (TypeError, ValueError):
                return
            geo["width"], geo["height"] = max(0, geo["width"]), max(0, geo["height"])
            self.their.geometry = geo
            if self.their.on:
                self.their_server.broadcast({"t": "follow", **geo})
            if t == "chat_moved":
                c = self.cfg.chat
                c.monitor = str(m.get("monitor") or "")[:64]
                c.x, c.y, c.width, c.height = geo["x"], geo["y"], geo["width"], geo["height"]
                self._persist_chat(("monitor", "x", "y", "width", "height"))
        elif t == "chat_setting":
            key = str(m.get("key") or "")
            if key not in SETTING_KEYS and key not in LANG_KEYS:
                return
            try:
                setattr(self.cfg.chat, key, m.get("value"))
            except ValueError as e:
                log.warning("bad chat setting", key=key, error=str(e))
                return
            if key in LANG_KEYS:
                restart = self._apply_langs()
                if restart:
                    self.chat.notice(self.startup.tr("The new languages need a restart of the subtitles: {what}",
                                                     what=", ".join(restart)))
            else:
                self.chat_server.broadcast({"t": "chat_style", "style": self.chat.style()})
                self.their_server.broadcast({"t": "chat_style", "style": self.their.style()})
            self._persist_chat((key,))

    def _on_their(self, m: dict[str, Any]) -> None:
        if m.get("t") == "chat_ready":
            self.chat_server.broadcast({"t": "raise"})  # my window above their copy (Windows / macOS)

    def _apply_langs(self) -> list[str]:
        """The call's languages changed (the panel's languages, the native switch, the panel on or off):
        recognition hints from the next pause, translation from the next request (DL-99). Returns what
        cannot change without a restart."""
        restart: list[str] = []
        for ln, lane in self.lanes.items():
            src, dst = self.cfg.lane_langs(ln)
            lane.pipeline.set_language(src)
            tr = lane.translator
            if (src, dst) == (tr.src, tr.dst):
                continue
            fixed = any(t.name in ("claude-cli", "claude-api") for t in tr.t.all())
            if (dst != tr.dst and fixed) or (tr.t.passthrough and not languages.same(src, dst)):
                restart.append(f"lanes.{ln}")  # a Claude prompt names one pair; no translator at all
            tr.set_langs(src, dst)
        for ln, mtr in self.mirrors.items():
            mtr.set_langs(*self.cfg.lane_langs(ln))
        if self.refiner is not None:
            for ln in list(self.refiner.langs):
                self.refiner.langs[ln] = self.cfg.lane_langs(ln)
        for feed, langs in ((self.chat, self.cfg.selfcheck_langs()), (self.their, self.cfg.theirs_langs())):
            sc = feed.selfcheck
            if sc is None:
                continue
            sc.set_langs(*langs)
            if self.refiner is not None:
                for ex in self.refiner.extra:
                    if ex.apply == sc.apply:
                        ex.langs = langs
        lang = ui_lang("auto", self.cfg.chat.their_lang)
        if lang != self.their.lang:
            self.their.lang = lang
            if self.their.on:
                self.their_server.broadcast(self.their.hello())
        if self.chat.on:
            self.chat_server.broadcast({"t": "langs", "langs": self.chat.langs()})
        log.info("call languages", langs={ln: self.cfg.lane_langs(ln) for ln in self.lanes}, restart_needed=restart)
        return restart

    def _chat_set(self, on: bool, persist: bool = True) -> bool:
        """Conversation panel on/off: the window, the hidden bottom subtitles, the paused suggestions."""
        if on == self.chat.on:
            return on
        if on:
            self.cfg.chat.enabled = True  # the call's languages follow the panel's (DL-99)
            self._apply_langs()
            self.chat.start()
            if self.chat.selfcheck is not None:  # an utterance being spoken: the self-check starts with it
                cur = self.store.cur["outgoing"]
                if cur is not None and cur.src:
                    self.chat.selfcheck.heard(AsrPartial("outgoing", cur.id, cur.src, len(cur.src), 0.0))
            self.store.set_chat_mode(True, self._chat_keep())
            if self.assistant is not None and not self.cfg.chat.assist:
                self.assistant.cancel()
                self.store.clear_assist()
            for m in self.chat.snapshot():
                self.chat_server.broadcast(m)
            self._sync_chat_view()
            self._supervise("me")
        else:
            if self.chat.share != "off":
                self._chat_share("off")
            self.chat.stop()
            self.chat_server.broadcast({"t": "quit"})
            self._unsupervise("me")
            self.store.set_chat_mode(False)
            self.cfg.chat.enabled = False
            self._apply_langs()
        log.info("conversation panel", on=on)
        if persist:
            self._persist_chat(("enabled",))
        return on

    def _chat_keep(self) -> set[str]:
        keep: set[str] = {"assist"} if self.cfg.chat.assist else set()
        if self.chat.share_out and not sys.platform.startswith("linux"):
            keep.add("outgoing")
        return keep

    def _supervise(self, role: str) -> None:
        task = self._chat_tasks.get(role)
        if self.want_overlay and (task is None or task.done()):
            self._chat_tasks[role] = asyncio.ensure_future(self._supervise_chat(role))

    def _unsupervise(self, role: str) -> None:
        task = self._chat_tasks.pop(role, None)
        if task is not None:
            task.cancel()

    async def _supervise_chat(self, role: str = "me") -> None:
        """A chat window process; restarted after a crash, not after the user closed it."""
        feed, server = (self.chat, self.chat_server) if role == "me" else (self.their, self.their_server)
        argv = [*proc.module_argv("callsubs.chat"), "--socket", str(server.path), "--role", role]
        name = "chat" if role == "me" else f"chat-{role}"
        backoff = 0.5
        p: asyncio.subprocess.Process | None = None
        try:
            while feed.on and not self.stop_event.is_set():
                started = time.monotonic()
                try:
                    p = await proc.spawn(argv, stdin=asyncio.subprocess.DEVNULL)
                except OSError as e:
                    log.warning("cannot start the conversation panel", role=role, error=str(e))
                    return
                self.children[name] = p
                code = await p.wait()
                if code == 0 or not feed.on:
                    if feed.on and role == "me":  # it closed itself without a word: off as well
                        self._chat_set(False)
                    return
                log.warning("conversation panel exited, restarting", role=role, code=code)
                backoff = 0.5 if time.monotonic() - started > 30 else min(backoff * 2, 5.0)
                await asyncio.sleep(backoff)
        finally:
            self.children.pop(name, None)
            if p is not None and p.returncode is None:
                self._background(proc.terminate(p, grace=2.0))

    def _sync_chat_view(self) -> None:
        """Hide-all and the share preset apply to the panel as to their subtitles (Linux cannot leave a
        window out of a screen share; Windows / macOS do, so only hide-all hides it there). Shown to the
        other side on purpose (``mirror``, or their copy in the broadcast window): only hide-all."""
        if not self.chat.on:
            return
        visible = not self.store.hidden_all
        monitor = ""
        if sys.platform.startswith("linux") and self.store.share_active and self.chat.share in ("off", "subtitles"):
            v = self.store.views["incoming"]
            visible = visible and v.visible
            monitor = v.monitor
        if visible != self.chat.visible:
            self.chat.visible = visible
            self.chat_server.broadcast({"t": "visibility", "visible": visible})
        self.chat_server.broadcast({"t": "placement", "monitor": monitor})
        their = not self.store.hidden_all
        if self.their.on and their != self.their.visible:
            self.their.visible = their
            self.their_server.broadcast({"t": "visibility", "visible": their})

    def _chat_share(self, mode: str) -> str:
        """What the other side is shown (session only, off by default, DL-99): nothing; my speech
        translated, as subtitles; this window; a copy of it in their language."""
        if mode == self.chat.share or (mode != "off" and (not self.chat.on or mode not in self.chat.shares)):
            return self.chat.share
        old = self.chat.share
        if old == "subtitles":
            self._share_out(False)
        elif old == "theirs":
            self._their_set(False)
        self.chat.share = mode
        if mode == "subtitles":
            self._share_out(True)
        elif mode == "theirs":
            self._their_set(True)
        self._restore_shared(keep=mode)
        self.chat_server.broadcast({"t": "share", "mode": mode})
        self._sync_chat_view()
        log.info("shown to the other side", mode=mode)
        return mode

    def _save_shared(self, key: str, value: Any) -> None:
        """Change a setting for a share mode, remembering the value to restore (``section.field…``)."""
        obj: Any = self.cfg
        *path, attr = key.split(".")
        for name in path:
            obj = getattr(obj, name)
        self._share_saved.setdefault(key, getattr(obj, attr))
        setattr(obj, attr, value)

    def _restore_shared(self, keep: str) -> None:
        if keep != "off":
            return
        for key, value in self._share_saved.items():
            obj: Any = self.cfg
            *path, attr = key.split(".")
            for name in path:
                obj = getattr(obj, name)
            setattr(obj, attr, value)
        self._share_saved.clear()

    def _share_out(self, on: bool) -> None:
        """My translation as subtitles for the other side: Linux — my lane in the broadcast window (which
        the call app shares); Windows / macOS — my lane's window in the shared picture (it is on my screen
        too: the system cannot show a window to the share only)."""
        linux = sys.platform.startswith("linux")
        if on:
            if linux:
                self._save_shared("broadcast.outgoing.visible", True)
                self._save_shared("broadcast.enabled", True)
            else:
                self._save_shared("overlay.outgoing.in_screen_share", True)
        else:
            self._restore_shared("off")
        self.chat.share = "subtitles" if on else "off"
        if linux:
            self.store.set_broadcast("on" if self.cfg.broadcast.enabled else "off")
        else:
            self.store.restyle()
            self.store.set_chat_mode(True, self._chat_keep())

    def _their_set(self, on: bool) -> None:
        """Their copy of the panel, in their language, lying exactly under mine: Windows / macOS leave
        my window out of the share, so the share shows theirs; X11 cannot, so the broadcast window (which
        the call app shares instead of the screen) paints theirs where mine is (DL-99)."""
        if on:
            if sys.platform.startswith("linux"):
                self._save_shared("broadcast.source", "screen")
                self._save_shared("broadcast.incoming.visible", False)
                self._save_shared("broadcast.outgoing.visible", False)
                self._save_shared("broadcast.enabled", True)
                self.store.set_broadcast("on")
            self.their.start()
            sc = self.their.selfcheck
            cur = self.store.cur["incoming"]
            if sc is not None and cur is not None and cur.src:  # an utterance being spoken starts with it
                sc.heard(AsrPartial("incoming", cur.id, cur.src, len(cur.src), 0.0))
            self.their.visible = not self.store.hidden_all
            for m in self.their.snapshot():
                self.their_server.broadcast(m)
            self._supervise("their")
        else:
            self.their.stop()
            self.their_server.broadcast({"t": "quit"})
            self._unsupervise("their")
            self._restore_shared("off")
            if sys.platform.startswith("linux"):
                self.store.set_broadcast("on" if self.cfg.broadcast.enabled else "off")

    def _persist_chat(self, keys: tuple[str, ...]) -> None:
        """Write chat settings into config.toml (only those keys: the panel may have other edits)."""
        from callsubs.config import load_config, save_config

        try:
            on_disk = load_config(self.config_path)
            for k in keys:
                setattr(on_disk.chat, k, getattr(self.cfg.chat, k))
            save_config(on_disk, self.config_path)
            self.chat_ver += 1
        except Exception as e:  # a broken config file: keep it for this session only
            log.warning("cannot save the conversation panel settings", error=str(e))

    # ================================================================== children

    def _spawn_child(self, name: str, argv: list[str], restart: bool = True) -> None:
        async def supervise() -> None:
            backoff = 0.5
            while not self.stop_event.is_set():
                started = time.monotonic()
                try:
                    p = await proc.spawn(argv, stdin=asyncio.subprocess.DEVNULL)
                except OSError as e:
                    log.warning("cannot start child", child=name, error=str(e))
                    return
                self.children[name] = p
                code = await p.wait()
                if self.stop_event.is_set() or not restart:
                    return
                log.warning("child exited, restarting", child=name, code=code)
                self.health.backend(name, False, f"exited with code {code}")
                backoff = 0.5 if time.monotonic() - started > 30 else min(backoff * 2, 5.0)
                await asyncio.sleep(backoff)

        self._tasks.append(asyncio.create_task(supervise(), name=f"child-{name}"))

    # ================================================================== shutdown

    async def shutdown(self) -> None:
        log.info("stopping")
        self.stop_event.set()
        await self.hotkeys.stop()
        for lane in self.lanes.values():
            await lane.capture.stop()
        for tr in self._translators().values():
            await tr.stop()
        if self.watcher is not None:
            await self.watcher.stop()
        await self.overlay_server.close()
        await self.chat_server.close()
        await self.their_server.close()
        for task in self._chat_tasks.values():
            task.cancel()
        for name, p in list(self.children.items()):
            await proc.terminate(p, grace=2.0)
            log.debug("child stopped", child=name)
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        await self.factory.close_all()
        if self.assistant is not None:
            await self.assistant.close()
        await self.control.close()
        for lane in self.lanes.values():
            lane.executor.shutdown(wait=False, cancel_futures=True)
        self._pitch_ex.shutdown(wait=False, cancel_futures=True)
        for dub in self.dubbers.values():
            with contextlib.suppress(Exception):
                await dub.close()
        if self.router is not None:
            try:
                await self.router.restore()
            except Exception as e:  # the guard / the next start will retry from the state file
                log.warning("audio routing restore failed", error=str(e))
        if self.slog is not None:
            summary: dict[str, Any] = {"stats": self.health.stats()}
            if self.refiner is not None:
                summary["refine"] = self.refiner.stats()
            self.slog.close(summary)
        from callsubs.asr import nemo_gpu

        nemo_gpu.shutdown_workers()


async def amain(cfg: Config, config_path: Path | None = None, tray: bool = True) -> int:
    proc.kill_children_with_me()  # Windows: no orphans even if the core is killed
    app = App(cfg, tray=tray, config_path=config_path)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, app.stop_event.set)
        except (NotImplementedError, RuntimeError):  # Windows: the panel stops the core over the socket
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(app.stop_event.set))
    try:
        await app.setup()
        await app.start()
    except ControlError as e:
        print(f"callsubs: {e}", file=sys.stderr)
        await app.shutdown()
        return 1
    except RuntimeError as e:
        print(f"callsubs: {e}", file=sys.stderr)
        await app.shutdown()
        return 2
    await app.stop_event.wait()
    await app.shutdown()
    return 0


def run(cfg: Config, config_path: Path | None = None, tray: bool = True) -> int:
    return asyncio.run(amain(cfg, config_path, tray))
