"""Benchmarks (ASR.md §6, TESTING §3). Results → ``bench-results/<date>-<host>.json``."""

from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
import unicodedata
import wave
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from callsubs import models
from callsubs.config import Config, Lane

SR = 16000


def fixtures_dir() -> Path:
    env = os.environ.get("CALLSUBS_FIXTURES")
    if env:
        return Path(env)
    for base in (Path.cwd(), Path(__file__).resolve().parents[2]):
        if (base / "tests/fixtures").is_dir():
            return base / "tests/fixtures"
    return Path.cwd() / "tests/fixtures"


def results_path() -> Path:
    d = Path.cwd() / "bench-results"
    d.mkdir(exist_ok=True)
    return d / f"{date.today().isoformat()}-{socket.gethostname()}.json"


def save_results(section: str, data: dict[str, Any]) -> Path:
    p = results_path()
    try:
        allres = json.loads(p.read_text())
    except (OSError, ValueError):
        allres = {}
    data = {**data, "load_avg": os.getloadavg()[0], "time": time.strftime("%H:%M:%S")}
    allres[section] = data
    p.write_text(json.dumps(allres, ensure_ascii=False, indent=1) + "\n")
    return p


def norm_words(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower().replace("ё", "е")
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def wer(ref: str, hyp: str) -> float:
    r, h = norm_words(ref).split(), norm_words(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


def pct(xs: list[float], q: float) -> float:
    return float(np.percentile(np.array(xs), q)) if xs else float("nan")


def load_wav(p: Path) -> np.ndarray:
    with wave.open(str(p)) as w:
        if w.getframerate() != SR or w.getnchannels() != 1:
            raise ValueError(f"{p}: expected 16 kHz mono")
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


# ------------------------------------------------------------------------------------- ASR


@dataclass
class LaneStats:
    refs: list[str] = field(default_factory=list)
    hyp_finals: list[str] = field(default_factory=list)
    first_partial: list[float] = field(default_factory=list)
    final_after_end: list[float] = field(default_factory=list)
    audio_sec: float = 0.0
    compute_sec: float = 0.0
    fed_sec: float = 0.0

    def summary(self) -> dict[str, float]:
        return {
            "wer": round(wer(" ".join(self.refs), " ".join(self.hyp_finals)) * 100, 1),
            "rtf_audio": round(self.compute_sec / max(self.audio_sec, 1e-9), 3),
            "rtf_fed": round(self.compute_sec / max(self.fed_sec, 1e-9), 3),
            "first_partial_p50_s": round(pct(self.first_partial, 50), 2),
            "first_partial_p95_s": round(pct(self.first_partial, 95), 2),
            "final_after_end_p50_s": round(pct(self.final_after_end, 50), 2),
            "final_after_end_p95_s": round(pct(self.final_after_end, 95), 2),
            "audio_sec": round(self.audio_sec, 1),
        }


def make_vad() -> Any:
    from callsubs.audio.vad import EnergyVad, SileroVad

    if models.is_installed("silero-vad"):
        return SileroVad(models.model_path("silero-vad"))
    return EnergyVad()


def pipeline_params(cfg: Config) -> Any:
    from callsubs.segment import PipelineParams, SegmentParams

    return PipelineParams(
        vad_threshold=cfg.vad.threshold, min_speech_ms=cfg.vad.min_speech_ms, pause_ms=cfg.vad.pause_ms,
        preroll_ms=cfg.vad.preroll_ms, reset_after_silence_sec=cfg.asr.reset_after_silence_sec,
        reset_min_stream_sec=cfg.asr.reset_min_stream_sec,
        segment=SegmentParams(cfg.segment.max_utt_sec, cfg.segment.max_words, cfg.asr.late_tail_ms),
    )


def run_lane_on_files(pipe: Any, wavs: list[Path], realtime: bool, stats: LaneStats, chunk_ms: int = 20) -> None:
    """Feed fixtures through a SpeechPipeline; measure per-mark latencies (TESTING §3)."""
    from callsubs.bus import AsrFinal, AsrPartial

    step = int(SR * chunk_ms / 1000)
    for wav in wavs:
        pcm = load_wav(wav)
        marks = json.loads(wav.with_suffix(".json").read_text())
        stats.refs += [m["text"] for m in marks]
        finals: dict[int, str] = {}
        first_seen: dict[int, float] = {}
        final_time: dict[int, float] = {}
        t_wall0 = time.monotonic()
        offset_t = stats.audio_sec  # pipelines keep their own audio clock across files
        for off in range(0, pcm.size + SR * 2, step):
            blk = pcm[off:off + step]
            if blk.size < step:
                blk = np.concatenate([blk, np.zeros(step - blk.size, np.float32)])
            t_end = offset_t + (off + step) / SR
            if realtime:
                delay = t_wall0 + (off + step) / SR - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            c0 = time.perf_counter()
            evs = pipe.process(blk, t_end)
            dt = time.perf_counter() - c0
            stats.compute_sec += dt
            # emission time in the file's own timeline (+ compute lag of this call)
            t_emit = (time.monotonic() - t_wall0) if realtime else (off + step) / SR + dt
            for e in evs:
                if isinstance(e, AsrPartial) and e.utt_id not in first_seen:
                    first_seen[e.utt_id] = t_emit
                elif isinstance(e, AsrFinal):
                    finals[e.utt_id] = e.text
                    if e.revision == 0:
                        final_time[e.utt_id] = t_emit
        stats.audio_sec += pcm.size / SR + 2
        # utterance starts → first partial; true pauses (>= 1 s) → final latency
        order = sorted(first_seen.items(), key=lambda kv: kv[1])
        for i, m in enumerate(marks):
            gap_before = m["start"] - marks[i - 1]["end"] if i else 9.0
            if gap_before >= 1.0:
                cands = [t for _, t in order if t >= m["start"]]
                if cands and cands[0] - m["start"] < 5.0:
                    stats.first_partial.append(cands[0] - m["start"])
            gap_after = marks[i + 1]["start"] - m["end"] if i + 1 < len(marks) else 9.0
            if gap_after >= 1.0:
                cands = [t for t in final_time.values() if t >= m["end"]]
                if cands and min(cands) - m["end"] < 5.0:
                    stats.final_after_end.append(min(cands) - m["end"])
        text = " ".join(finals[k] for k in sorted(finals))
        stats.hyp_finals.append(text)
    stats.fed_sec = getattr(pipe.rtf, "total_audio", 0.0) or stats.audio_sec


def _lane_cfg(cfg: Config, lane: Lane, lang: str) -> Config:
    c = cfg.model_copy(deep=True)
    if lane == "incoming":
        c.session.their = lang
    else:
        c.session.mine = lang
    return c


def bench_asr(cfg: Config, lang: str | None = None, realtime: bool = False) -> int:
    from callsubs import asr as asr_mod
    from callsubs.segment import SpeechPipeline

    fx = fixtures_dir()
    langs = [lang] if lang else ["en", "ru"]
    if not all(sorted((fx / lg).glob("*.wav")) for lg in langs):
        print(f"no fixtures in {fx}; run scripts/make_fixtures.py first")
        return 2
    results: dict[str, Any] = {"realtime": realtime}
    print(f"fixtures: {fx}   load avg {os.getloadavg()[0]:.1f}")
    for lg in langs:
        c = _lane_cfg(cfg, "incoming", lg)
        choice = asr_mod.select(c, "incoming")
        a = asr_mod.create(c, "incoming", choice, c.asr.threads_incoming)
        pipe = SpeechPipeline("incoming", a, make_vad(), pipeline_params(c))
        st = LaneStats()
        run_lane_on_files(pipe, sorted((fx / lg).glob("*.wav")), realtime, st)
        results[f"single_{lg}"] = {"backend": choice.backend, "model": choice.model, **st.summary()}
        print(f"  single {lg} [{choice.backend}/{choice.model}]: {results[f'single_{lg}']}")
    if len(langs) == 2:
        c = cfg.model_copy(deep=True)
        c.session.their, c.session.mine = langs[0], langs[1]
        c.session.incoming_enabled = c.session.outgoing_enabled = True
        asrs = asr_mod.create_all(c)
        pipes = {ln: SpeechPipeline(ln, asrs[ln], make_vad(), pipeline_params(c)) for ln in asrs}
        stats = {ln: LaneStats() for ln in pipes}
        langs_by_lane = {"incoming": langs[0], "outgoing": langs[1]}

        def work(ln: Lane) -> None:
            run_lane_on_files(pipes[ln], sorted((fx / langs_by_lane[ln]).glob("*.wav")), realtime, stats[ln])

        th = [threading.Thread(target=work, args=(ln,)) for ln in pipes]
        t0 = time.monotonic()
        for t in th:
            t.start()
        for t in th:
            t.join()
        wall = time.monotonic() - t0
        for ln, s in stats.items():
            results[f"dual_{ln}_{langs_by_lane[ln]}"] = s.summary()
            print(f"  dual {ln} ({langs_by_lane[ln]}): {s.summary()}")
        audio = max(s.audio_sec for s in stats.values())
        results["dual_wall_rtf"] = round(wall / audio, 3)
        print(f"  dual wall RTF {wall / audio:.3f}")
    p = save_results("asr", results)
    print(f"→ {p}")
    return 0


CONVERSATIONAL = {
    "en": [
        "Hi, how was your weekend?", "We went hiking in the mountains, it was amazing.",
        "So, about the release, I think we need two more weeks.", "The main problem is the database migration.",
        "Can you share your screen for a second?", "I can't hear you very well, could you repeat that?",
        "Let's schedule a follow-up meeting on Thursday.", "Our customers in Germany asked for a Russian localization.",
        "Honestly, I'm not sure that's going to work", "but we can try it and see what happens.",
        "What's your opinion on the new design?", "The deadline is the end of the month, right?",
        "I'll send you the document after the call.", "Sorry, my internet connection is a bit unstable today.",
        "Do you have any questions so far?", "We should probably talk to Anna about the budget.",
        "That makes sense, thank you for explaining.", "Okay, so the next step is",
        "testing everything on the staging server.", "Great, talk to you tomorrow then. Bye!",
    ],
    "ru": [
        "Привет, как прошли выходные?", "Мы ездили на дачу, погода была отличная.",
        "Слушай, по поводу релиза, мне кажется, нужно ещё две недели.", "Главная проблема сейчас в миграции базы.",
        "Можешь показать экран на секунду?", "Тебя плохо слышно, повтори, пожалуйста.",
        "Давай созвонимся ещё раз в четверг.", "Клиенты из Германии попросили русскую локализацию.",
        "Честно говоря, я не уверен, что это сработает,", "но можно попробовать и посмотреть, что получится.",
        "Что думаешь про новый дизайн?", "Дедлайн же в конце месяца, правильно?",
        "Я пришлю документ после созвона.", "Извини, у меня сегодня интернет немного тормозит.",
        "Есть пока вопросы?", "Наверное, стоит обсудить бюджет с Анной.",
        "Понятно, спасибо, что объяснил.", "Хорошо, значит следующий шаг —",
        "протестировать всё на стейджинге.", "Отлично, тогда до завтра, пока!",
    ],
}


def mt_phrases(lang: str, n: int) -> list[str]:
    """Conversational phrases first, then FLEURS dev sentences (3–40 words) if downloaded."""
    import csv
    import random

    from callsubs import paths

    out = list(CONVERSATIONAL.get(lang, []))
    tsv = paths.data_dir() / "datasets/fleurs" / {"en": "en_us", "ru": "ru_ru"}.get(lang, lang) / "dev.tsv"
    if tsv.is_file():
        seen: set[str] = set()
        rows: list[str] = []
        with open(tsv, newline="") as f:
            for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if row[2] not in seen and 3 <= len(row[2].split()) <= 40:
                    seen.add(row[2])
                    rows.append(row[2])
        random.Random(7).shuffle(rows)
        out += rows
    return out[:n]


def bench_mt(cfg: Config, lang: str | None = None, n: int = 200) -> int:
    import asyncio

    return asyncio.run(_bench_mt(cfg, lang, n))


async def _bench_mt(cfg: Config, lang: str | None, n: int) -> int:
    from callsubs.mt import hybrid
    from callsubs.mt.base import MTRequest, Translator, TranslatorError
    from callsubs.mt.claude_api import api_key
    from callsubs.mt.claude_cli import cli_status

    pairs = [("en", "ru"), ("ru", "en")] if lang is None else [(lang, "ru" if lang != "ru" else "en")]
    fac = hybrid.TranslatorFactory(cfg)
    backends: dict[str, Translator] = {}
    if hybrid.local_available(cfg):
        backends["local"] = fac.local()
    if (await cli_status(cfg.mt.claude_cli.bin))[0]:
        backends["claude-cli"] = fac.claude("claude-cli", "incoming")
    if api_key(cfg.mt.claude_api):
        backends["claude-api"] = fac.claude("claude-api", "incoming")
    if not backends:
        print("no translator available")
        return 2
    await fac.start_all()
    if "local" in backends:
        await fac.local().wait_ready(120)
    results: dict[str, Any] = {}
    outputs: dict[str, dict[str, list[str]]] = {}
    try:
        for src, dst in pairs:
            phrases = mt_phrases(src, n)
            for name, tr in backends.items():
                if name.startswith("claude"):
                    # one claude process per direction (its system prompt names the languages)
                    tr = fac.claude(name, "incoming" if src == cfg.session.their else "outgoing")
                    await tr.start()
                first: list[float] = []
                last: list[float] = []
                outs: list[str] = []
                errors = 0
                for i, ph in enumerate(phrases):
                    req = MTRequest("incoming", i, 0, src, dst, ph, True)
                    t0 = time.perf_counter()
                    f = -1.0
                    out = ""
                    try:
                        async for piece in tr.translate(req):
                            out = piece
                            if f < 0:
                                f = time.perf_counter() - t0
                    except TranslatorError:
                        errors += 1
                    last.append(time.perf_counter() - t0)
                    first.append(f if f >= 0 else last[-1])
                    outs.append(out)
                conv = len([p for p in phrases if p in CONVERSATIONAL.get(src, [])])
                key = f"{name} {src}->{dst}"
                results[key] = {
                    "n": len(phrases), "errors": errors,
                    "first_p50_ms": round(pct(first, 50) * 1000), "first_p95_ms": round(pct(first, 95) * 1000),
                    "last_p50_ms": round(pct(last, 50) * 1000), "last_p95_ms": round(pct(last, 95) * 1000),
                    "conversational_last_p50_ms": round(pct(last[:conv], 50) * 1000) if conv else None,
                }
                outputs.setdefault(f"{src}->{dst}", {})[name] = outs
                print(f"  {key}: {results[key]}")
        for direction, by in outputs.items():
            if "local" in by:
                for other in ("claude-cli", "claude-api"):
                    if other in by:
                        diff = sum(norm_words(a) != norm_words(b) for a, b in zip(by["local"], by[other], strict=False))
                        results[f"local_vs_{other} {direction} differ_share"] = round(diff / len(by["local"]), 3)
        p = save_results("mt", results)
        print(f"→ {p}")
    finally:
        await fac.close_all()
    return 0


def bench_e2e(cfg: Config, lang: str | None = None, realtime: bool = False) -> int:
    """Whole pipeline on both lanes at 1x speed (TESTING §3).

    ``--realtime``: fixtures are played with pw-play into two temporary null sinks and captured
    from their monitors (real PipeWire path). Without it, the same WAVs are fed straight into
    the capture queues at 1x (no PipeWire needed). Latencies come from the app's own health
    metrics: VAD speech onset → first translated text, speech end → final translation.
    """
    import asyncio

    return asyncio.run(_bench_e2e(cfg, lang or "en", realtime))


async def _bench_e2e(cfg: Config, their: str, realtime: bool) -> int:
    import asyncio
    import shutil

    from callsubs.app import App
    from callsubs.audio.capture import FRAME_SAMPLES, Frame

    fx = fixtures_dir()
    mine = "ru" if their != "ru" else "en"
    files = {ln: sorted((fx / lg).glob("short_*.wav")) + sorted((fx / lg).glob("dialog_*.wav"))
             for ln, lg in (("incoming", their), ("outgoing", mine))}
    if not files["incoming"]:
        print(f"no fixtures in {fx}")
        return 2
    c = cfg.model_copy(deep=True)
    c.session.their, c.session.mine = their, mine
    c.session.incoming_enabled = c.session.outgoing_enabled = True
    c.audio.bleed_filter = False  # two different speakers, not an echo
    mods: list[str] = []

    async def sh(*cmd: str) -> str:
        p = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE)
        out, _ = await p.communicate()
        return out.decode().strip()

    if realtime:
        if not (shutil.which("pactl") and shutil.which("pw-play")):
            print("--realtime needs pactl and pw-play")
            return 2
        for name in ("callsubs_bench_in", "callsubs_bench_out"):
            mods.append(await sh("pactl", "load-module", "module-null-sink", f"sink_name={name}",
                                 f"sink_properties=device.description={name}"))
        c.audio.incoming_source = "callsubs_bench_in"
        c.audio.mic = "callsubs_bench_out.monitor"
    app = App(c, tray=False, overlay=False, hotkeys=False)
    try:
        await app.setup()
        await app.start()
        local = getattr(app.factory, "_local", None)
        if local is not None:
            await local.wait_ready(120)
        await asyncio.sleep(1.0)
        t0 = time.monotonic()

        async def play(ln: str) -> None:
            for wav in files[ln]:
                if realtime:
                    target = "callsubs_bench_in" if ln == "incoming" else "callsubs_bench_out"
                    p = await asyncio.create_subprocess_exec("pw-play", "--target", target, str(wav))
                    await p.wait()
                else:
                    lane = app.lanes[ln]  # type: ignore[index]
                    pcm = load_wav(wav)
                    start = time.monotonic()
                    for i in range(0, pcm.size, FRAME_SAMPLES):
                        blk = pcm[i:i + FRAME_SAMPLES]
                        if blk.size < FRAME_SAMPLES:
                            break
                        lane.capture.samples += FRAME_SAMPLES
                        await lane.capture.queue.put(Frame(blk, lane.capture.samples / SR))
                        delay = start + (i + FRAME_SAMPLES) / SR - time.monotonic()
                        if delay > 0:
                            await asyncio.sleep(delay)
                await asyncio.sleep(2.0)

        if not realtime:
            for lane in app.lanes.values():  # synthetic feed instead of parec
                await lane.capture.stop()
        await asyncio.gather(play("incoming"), play("outgoing"))
        await asyncio.sleep(8.0)  # let finals and Claude refinements land
        wall = time.monotonic() - t0
        st = app.health.stats()
        res: dict[str, Any] = {"realtime_pipewire": realtime, "wall_sec": round(wall, 1),
                               "translator": app.plan.mode if app.plan else None}
        for ln, d in st["lanes"].items():
            res[ln] = {k: d[k] for k in ("rtf", "dropped_frames", "degraded", "asr_first_partial",
                                         "asr_final_after_end", "first_text", "final_text_after_end",
                                         "mt_first_token_ms", "mt_last_token_ms")}
            rt = app.lanes[ln].pipeline.rtf
            res[ln]["rtf_total"] = round(rt.total_compute / max(rt.total_audio, 1e-9), 3)
            m = app.lanes[ln].translator.metrics
            res[ln]["finals"] = m.finals
            res[ln]["finals_from_cache"] = m.finals_from_cache
            res[ln]["refine_changed"] = m.refine_changed
            res[ln]["refine_timeouts"] = m.refine_timeouts
            res[ln]["mt_errors"] = m.errors
        res["errors"] = st["errors"]
        for ln in ("incoming", "outgoing"):
            d = res[ln]
            ft = d["first_text"]
            print(f"  {ln}: rtf_total={d['rtf_total']} first_text p50/p95={ft['p50']}/{ft['p95']}s "
                  f"final_after_end p50/p95={d['final_text_after_end']['p50']}/{d['final_text_after_end']['p95']}s "
                  f"asr_first_partial p50={d['asr_first_partial']['p50']}s finals={d['finals']} "
                  f"cache={d['finals_from_cache']} dropped={d['dropped_frames']}")
        p = save_results("e2e_realtime" if realtime else "e2e", res)
        print(f"→ {p}")
    finally:
        await app.shutdown()
        for mod in mods:
            await sh("pactl", "unload-module", mod)
    return 0
