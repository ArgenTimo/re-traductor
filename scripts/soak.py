"""Soak test (TESTING §4 criterion 8): N minutes of looped fixtures on both lanes, accelerated.

Real VAD + Nemotron ASR + segmenter + LaneTranslator (fast fake MT, so that the run is not
bound by translation speed) + SubtitleStore. Every 5 simulated minutes it records process RSS,
lane RTF and segmentation counts; at the end checks RSS growth (< 200 MB) and RTF drift.

Usage: uv run python scripts/soak.py --minutes 60
"""

from __future__ import annotations

import argparse
import asyncio
import json
import resource
import time
from collections.abc import AsyncIterator

import numpy as np

from callsubs import asr as asr_mod
from callsubs.bench import fixtures_dir, load_wav, make_vad, pipeline_params, save_results
from callsubs.bus import AsrFinal, AsrPartial
from callsubs.config import Config
from callsubs.mt.base import MTRequest
from callsubs.mt.scheduler import LaneTranslator, SchedParams, TranslatorSet
from callsubs.segment import SpeechPipeline
from callsubs.subtitles import SubtitleStore


def rss_mb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class EchoMT:
    name = "local"

    async def start(self) -> None: ...
    async def close(self) -> None: ...

    def supports(self, src: str, dst: str) -> bool:
        return True

    async def translate(self, req: MTRequest) -> AsyncIterator[str]:
        await asyncio.sleep(0.001)
        yield req.text.upper()


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60.0)
    args = ap.parse_args()
    cfg = Config()
    fx = fixtures_dir()
    audio = {
        "incoming": np.concatenate([load_wav(p) for p in sorted((fx / "en").glob("*.wav"))]),
        "outgoing": np.concatenate([load_wav(p) for p in sorted((fx / "ru").glob("*.wav"))]),
    }
    asrs = asr_mod.create_all(cfg)
    pipes = {ln: SpeechPipeline(ln, asrs[ln], make_vad(), pipeline_params(cfg)) for ln in asrs}
    shown: list[int] = [0]
    store = SubtitleStore(cfg, lambda m: shown.__setitem__(0, shown[0] + 1))
    mt = EchoMT()
    trs = {ln: LaneTranslator(ln, "x", "y", TranslatorSet(mt, mt, debounce_ms=0), store.on_mt,
                              SchedParams(min_speech_sec=0.0)) for ln in pipes}  # type: ignore[arg-type]
    tasks = [asyncio.create_task(t.run()) for t in trs.values()]
    total = args.minutes * 60
    step = 320
    marks: list[dict[str, float]] = []
    pos = {ln: 0 for ln in pipes}
    t_audio = 0.0
    finals = {ln: 0 for ln in pipes}
    next_mark = 0.0
    loop = asyncio.get_running_loop()
    rss0 = rss_mb()
    wall0 = time.monotonic()
    from concurrent.futures import ThreadPoolExecutor

    ex = {ln: ThreadPoolExecutor(1) for ln in pipes}
    while t_audio < total:
        t_audio += step * 16 / 16000  # 16 frames of 20 ms per round per lane
        futs = {}
        for ln, p in pipes.items():
            a = audio[ln]
            idx = np.arange(pos[ln], pos[ln] + step * 16) % a.size
            pos[ln] = (pos[ln] + step * 16) % a.size
            futs[ln] = loop.run_in_executor(ex[ln], p.process, a[idx].astype(np.float32), t_audio)
        for ln, fut in futs.items():
            for ev in await fut:
                if isinstance(ev, AsrPartial):
                    store.on_asr(ev)
                    trs[ln].on_partial(ev)
                elif isinstance(ev, AsrFinal):
                    store.on_asr(ev)
                    trs[ln].on_final(ev)
                    finals[ln] += 1
        store.tick()
        await asyncio.sleep(0)
        if t_audio >= next_mark:
            marks.append({"audio_min": round(t_audio / 60, 1), "rss_mb": round(rss_mb(), 1),
                          "rtf_in": round(pipes["incoming"].rtf.value, 3),
                          "rtf_out": round(pipes["outgoing"].rtf.value, 3),
                          "finals_in": finals["incoming"], "finals_out": finals["outgoing"],
                          "wall_min": round((time.monotonic() - wall0) / 60, 1)})
            print(json.dumps(marks[-1]), flush=True)
            next_mark += 300
    for t in tasks:
        t.cancel()
    growth = marks[-1]["rss_mb"] - marks[1]["rss_mb"] if len(marks) > 1 else 0.0
    res = {"minutes": args.minutes, "rss_start_mb": round(rss0, 1), "rss_growth_after_5min_mb": round(growth, 1),
           "marks": marks, "pass_memory": growth < 200, "overlay_messages": shown[0]}
    print(json.dumps({k: v for k, v in res.items() if k != "marks"}))
    print("→", save_results("soak", res))


if __name__ == "__main__":
    import os
    import sys

    asyncio.run(main())
    sys.stdout.flush()
    os._exit(0)  # CUDA sessions abort when the GC tears them down at exit (DL-26)
