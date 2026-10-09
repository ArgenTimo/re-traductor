"""Pipeline assembly and lifecycle (ARCHITECTURE §1–2, Phase 6).

capture (subprocess) → lane thread [VAD → ASR → segmenter] → LaneTranslator → SubtitleStore →
overlay process; control socket / hotkeys / tray → commands; Health → status.
Stops cleanly on Ctrl+C, SIGTERM and ``ctl quit``; children also get PDEATHSIG (DL-17).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import Any

import numpy as np

from callsubs import logs, models, paths, proc
from callsubs.asr import create as create_asr
from callsubs.asr import select as select_asr
from callsubs.asr import threads_for
from callsubs.asr.base import StreamingASR
from callsubs.assist import Assistant
from callsubs.assist import available as assist_available
from callsubs.audio.bleed import BleedFilter
from callsubs.audio.capture import AudioCapture, DefaultDeviceWatcher, Frame
from callsubs.audio.vad import EnergyVad, SherpaSileroVad, SileroVad, VadModel
from callsubs.bus import AsrFinal, AsrPartial, Event, MtResult, SpeechEnd, SpeechStart
from callsubs.config import LANES, Config, Lane
from callsubs.health import Health
from callsubs.hotkeys import HotkeyManager
from callsubs.ipc import ControlError, ControlServer, OverlayServer
from callsubs.mt import hybrid
from callsubs.mt.glossary import Glossary
from callsubs.mt.scheduler import LaneTranslator, PriorityGate, SchedParams
from callsubs.segment import PipelineParams, SegmentParams, SpeechPipeline
from callsubs.sharewatch import ShareWatcher
from callsubs.subtitles import SubtitleStore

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


TURN_REFINE_MAX_CHARS = 700  # longer turns keep the piecewise translation (prompt cost, VRAM ctx)


def _warm_up_asr(asr: StreamingASR) -> None:
    """One silent decode (CUDA kernels, onnxruntime arenas), then a fresh stream."""
    with contextlib.suppress(Exception):
        asr.accept(np.zeros(16000 * 2 // 3, dtype=np.float32))
        asr.poll()
        asr.reset()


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
    open_utt: int | None = None
    speech_end_wall: float = 0.0


class App:
    def __init__(self, cfg: Config, overlay_cmd: list[str] | None = None, tray: bool = True,
                 overlay: bool = True, hotkeys: bool = True) -> None:
        self.cfg = cfg
        self.stop_event = asyncio.Event()
        self.overlay_server = OverlayServer(snapshot=self._snapshot, on_message=self._on_overlay)
        self.store = SubtitleStore(cfg, self.overlay_server.broadcast)
        self.control = ControlServer(self._on_control)
        self.health = Health(self.store.set_status, self._set_partials)
        self.lanes: dict[Lane, LaneRuntime] = {}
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
        self._turn_job: asyncio.Task[None] | None = None
        self._transcript: Any = None
        self.plan: hybrid.MtPlan | None = None
        self.started = time.monotonic()

    # ================================================================== startup

    async def setup(self) -> None:
        paths.ensure_runtime_dir()
        await self.control.start()
        self.plan = await hybrid.resolve_mode(self.cfg)
        log.info("translator", mode=self.plan.mode, reason=self.plan.reason)
        enabled = [ln for ln in LANES if self.cfg.lane_enabled(ln)]
        choices = {ln: select_asr(self.cfg, ln) for ln in enabled}
        for ln, ch in choices.items():
            log.info("asr", lane=ln, backend=ch.backend, model=ch.model, reason=ch.reason)
        glossary = Glossary.load()
        params = pipeline_params(self.cfg)
        loop = asyncio.get_running_loop()
        # translation servers load their models while the ASR model loads below (faster start)
        tsets = {ln: self.factory.lane_set(self.plan, ln) for ln in enabled}
        await self.factory.start_all()
        self._background(self._warm_up_translation())
        for ln in enabled:
            ex = ThreadPoolExecutor(1, thread_name_prefix=f"asr-{ln}",
                                    initializer=_nice_thread, initargs=(0 if ln == "incoming" else 5,))
            asr: StreamingASR = await loop.run_in_executor(
                ex, create_asr, self.cfg, ln, choices[ln], threads_for(self.cfg, ln, choices))
            await loop.run_in_executor(ex, _warm_up_asr, asr)
            pipe = SpeechPipeline(ln, asr, make_vad(), params)
            src, dst = self.cfg.lane_langs(ln)
            tset = tsets[ln]
            partials = self.cfg.mt.translate_outgoing_partials or ln == "incoming"
            sched = SchedParams(min_words=self.cfg.mt.min_words_partial,
                                final_timeout_sec=self.cfg.mt.final_timeout_sec,
                                context_turns=self.cfg.mt.context_turns, partials_enabled=partials)
            tr = LaneTranslator(ln, src, dst, tset, self._on_mt, sched, glossary, self.gate, self.health.backend)
            cap = AudioCapture(
                ln, self.cfg.audio.incoming_source if ln == "incoming" else self.cfg.audio.mic,
                self.cfg.audio.capture_tool,
                on_backlog=partial(self._cap_backlog, ln),
                on_reconnect=partial(self._on_reconnect, ln),
                on_error=partial(self._cap_error, ln),
                on_recovered=partial(self._cap_recovered, ln),
            )
            self.lanes[ln] = LaneRuntime(ln, cap, pipe, tr, ex)
        if "outgoing" in self.lanes and "incoming" in self.lanes:
            inc, out = self.lanes["incoming"].pipeline, self.lanes["outgoing"].pipeline
            gate_db = self.cfg.audio.mic_gate_dbfs
            out.gate.suppressed = lambda: inc.speaking and out.level_db < gate_db
        if self.cfg.session.save_transcript:
            # speech text: private to the user (dir 0700, file 0600 regardless of umask)
            tdir = paths.transcripts_dir()
            tdir.mkdir(mode=0o700, parents=True, exist_ok=True)
            tdir.chmod(0o700)
            fn = tdir / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl"
            fd = os.open(fn, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
            self._transcript = os.fdopen(fd, "a", encoding="utf-8")
            log.info("saving transcript", path=str(fn))

    async def start(self) -> None:
        await self.overlay_server.start()
        if assist_available(self.cfg) and "incoming" in self.lanes:
            self.assistant = Assistant(self.cfg, self.store.show_assist, self.health.backend)
            self._background(self._start_assistant())
        if self.want_overlay:
            self._spawn_child("overlay", self.overlay_cmd or [
                sys.executable, "-m", "callsubs.overlay", "--backend", self.cfg.overlay.backend,
                "--socket", str(self.overlay_server.path)])
        if self.want_tray:
            self._spawn_child("tray", [sys.executable, "-m", "callsubs.tray"], restart=False)
        for ln, lane in self.lanes.items():
            self._tasks += [
                asyncio.create_task(lane.capture.run(), name=f"capture-{ln}"),
                asyncio.create_task(self._lane_loop(lane), name=f"lane-{ln}"),
                asyncio.create_task(lane.translator.run(), name=f"mt-{ln}"),
            ]
        sm = self.cfg.share_mode
        if sm.auto_detect and (os.environ.get("DISPLAY") or os.environ.get("XDG_SESSION_TYPE") == "wayland"):
            self.share_watcher = ShareWatcher(self._on_share_detected, sm.detect_patterns)
            self._tasks.append(asyncio.create_task(self.share_watcher.run(), name="share-watcher"))
        self.watcher = DefaultDeviceWatcher([lane.capture for lane in self.lanes.values()])
        self._tasks.append(asyncio.create_task(self.watcher.run(), name="device-watcher"))
        self._tasks.append(asyncio.create_task(self._ticker(), name="ticker"))
        method = await self.hotkeys.start() if self.want_hotkeys else "off"
        if paths.on_battery():
            log.warning("on battery: CPU/GPU are power-limited, expect slower subtitles — plug in the charger")
        log.info("ready", lanes=list(self.lanes), hotkeys=method, overlay_socket=str(self.overlay_server.path))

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
            try:
                events = await loop.run_in_executor(lane.executor, lane.pipeline.process, pcm, t_end)
            except Exception as e:
                log.exception("ASR failure", lane=lane.name, error=str(e))
                self.health.backend(f"asr-{lane.name}", False, str(e))
                await asyncio.sleep(0.5)
                continue
            wall_end = time.monotonic()
            for ev in events:
                self._dispatch(lane, ev, wall_end - max(0.0, t_end - getattr(ev, "t", t_end)))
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
            if self.assistant is not None and ln == "incoming" and self.store._is_new(ln, ev.utt_id):
                self.assistant.them_speaking()
            self.store.on_asr(ev)
            lane.translator.on_partial(ev)
        elif isinstance(ev, AsrFinal):
            if ev.revision == 0:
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
            if self.assistant is not None and ev.revision == 0 and ev.text:
                if ln == "incoming":
                    self.assistant.heard(ev.text)
                else:  # I answered: the suggestion has served its purpose
                    self.assistant.said(ev.text)
                    self.store.clear_assist()
        if len(lane.utt_start_wall) > 200:
            for k in sorted(lane.utt_start_wall)[:100]:
                del lane.utt_start_wall[k]

    def _is_bleed(self, lane: LaneRuntime, utt: int, text: str) -> bool:
        start = lane.utt_start_wall.get(utt, time.monotonic())
        return self.bleed.is_bleed(text, start, time.monotonic())

    def _on_mt(self, r: MtResult) -> None:
        self.store.on_mt(r)
        if r.text:
            self.health.text_shown(r.lane, r.utt_id, r.final)
        if r.final and r.lane == "incoming" and r.translator != "none" and not r.untranslated:
            self._schedule_turn_refine()
        if r.final and self._transcript is not None and r.text:
            rec = {"t": datetime.now().isoformat(timespec="seconds"), "lane": r.lane, "utt": r.utt_id,
                   "src": r.src_text, "dst": r.text, "translator": r.translator}
            self._transcript.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._transcript.flush()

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
        lane = self.lanes.get(ln)
        if lane is None:
            return
        lane.pipeline.partials_enabled = enabled
        lane.translator.p.partials_enabled = enabled and (self.cfg.mt.translate_outgoing_partials or ln == "incoming")

    async def _ticker(self) -> None:
        while True:
            await asyncio.sleep(0.2)
            self.store.tick()
            for ln, lane in self.lanes.items():
                m = lane.translator.metrics
                if m.first_token_ms or m.last_token_ms:
                    self.health.mt_times(ln, list(m.first_token_ms), list(m.last_token_ms))
                    m.first_token_ms.clear()
                    m.last_token_ms.clear()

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

    def _on_hotkey(self, action: str) -> None:
        cmd = {"toggle_incoming": {"cmd": "toggle", "lane": "incoming"},
               "toggle_outgoing": {"cmd": "toggle", "lane": "outgoing"},
               "share_mode": {"cmd": "share_mode", "arg": "toggle"},
               "pause": {"cmd": "resume" if self.store.paused else "pause"},
               "hide_all": {"cmd": "hide_all", "arg": "toggle"},
               "scope": {"cmd": "scope", "arg": "next"},
               "assist": {"cmd": "assist", "arg": "toggle"},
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
            return {"ok": True, "share_mode": self.store.share_mode(arg)}
        if cmd in ("hide_all", "assist"):
            arg = str(req.get("arg") or "toggle")
            if arg not in ("on", "off", "toggle"):
                return {"ok": False, "error": f"{cmd} arg must be on|off|toggle"}
            if cmd == "hide_all":
                return {"ok": True, "hidden_all": self.store.hide_all(arg)}
            if self.assistant is None:
                return {"ok": False, "error": "reply suggestions are off: `callsubs models download "
                        f"{self.cfg.assist.model}` and [assist] enabled = true"}
            return {"ok": True, "assist": self.store.set_assist(arg)}
        if cmd == "scope":
            lanes = [lane] if lane in LANES else list(self.lanes)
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
                       "uptime_sec": round(time.monotonic() - self.started),
                       "overlay_clients": self.overlay_server.connected,
                       "sharing_detected": bool(self.share_watcher and self.share_watcher.sharing)})
            return st
        if cmd == "stats":
            return {"ok": True, **self.health.stats()}
        return {"ok": False, "error": f"unknown command {cmd!r}"}

    async def _pause(self, on: bool) -> None:
        if self.store.paused == on:
            return
        for lane in self.lanes.values():
            lane.capture.paused = on
            if on:
                await self._force_end(lane)
        if on:
            self.store.clear_all()
        self.store.paused = on
        log.info("paused" if on else "resumed")

    async def _warm_up_translation(self) -> None:
        """First real request is slow (cold GPU kernels, empty prompt cache): pay it at startup."""
        local = getattr(self.factory, "_local", None)
        if local is None or not await local.wait_ready(90):
            return
        from callsubs.mt.base import MTRequest

        t0 = time.monotonic()
        for ln in self.cfg.lane_langs("incoming"), self.cfg.lane_langs("outgoing"):
            with contextlib.suppress(Exception):
                async for _ in local.translate(MTRequest("incoming", 0, 0, ln[0], ln[1], "Hello, how are you?", False)):
                    pass
        log.info("translation warmed up", ms=round((time.monotonic() - t0) * 1000))

    async def _start_assistant(self) -> None:
        """Translation first: the suggestion model takes only the VRAM that is left (DL-30)."""
        local = getattr(self.factory, "_local", None)
        if local is not None:
            await local.wait_ready(90)
        if self.assistant is not None and not self.stop_event.is_set():
            await self.assistant.start()
            log.info("reply suggestions on", model=self.cfg.assist.model)

    def _schedule_turn_refine(self) -> None:
        """Scope ``turn``: re-translate the whole turn as one text after each final (DL-39) — the
        piecewise translations of short utterances read better once the model sees them together."""
        local = getattr(self.factory, "_local", None)
        job = self.store.turn_job("incoming")
        if local is None or job is None or self.health.mt_slow or len(job[2]) > TURN_REFINE_MAX_CHARS:
            return
        if self._turn_job is not None:
            self._turn_job.cancel()
        self._turn_job = asyncio.create_task(self._refine_turn(local, job), name="turn-refine")

    async def _refine_turn(self, local: Any, job: tuple[int, int, str]) -> None:
        from callsubs.mt.base import MTRequest

        gen, count, text = job
        await asyncio.sleep(0.15)
        # lowest priority: never delays a final or an incoming partial
        await self.gate.finals_idle.wait()
        await self.gate.incoming_idle.wait()
        src, dst = self.cfg.lane_langs("incoming")
        out = ""
        try:
            async for piece in local.translate(MTRequest("incoming", 0, 0, src, dst, text, True)):
                out = piece
        except Exception as e:
            log.debug("turn refinement failed", error=str(e))
            return
        self.store.apply_turn_refined("incoming", gen, count, out)

    def _background(self, coro: Any) -> None:
        task = asyncio.ensure_future(coro)
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)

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
            await lane.translator.stop()
        if self.watcher is not None:
            await self.watcher.stop()
        await self.overlay_server.close()
        for name, p in self.children.items():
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
        if self._transcript is not None:
            self._transcript.close()
        from callsubs.asr import nemo_gpu

        nemo_gpu.shutdown_workers()


async def amain(cfg: Config) -> int:
    app = App(cfg)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, app.stop_event.set)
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


def run(cfg: Config) -> int:
    return asyncio.run(amain(cfg))
