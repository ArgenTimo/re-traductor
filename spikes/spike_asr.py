"""Spike 2: Nemotron 3.5 streaming ASR on CPU via sherpa-onnx.

Measures, per fixture language: WER, RTF, per-chunk decode time, latency of the first
partial after speech onset (audio time + compute), then both lanes concurrently in two
threads (incoming=en, outgoing=ru), as in the real app.

Usage: uv run python spikes/spike_asr.py [--model-dir DIR] [--threads 4] [--dual]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import threading
import time
import unicodedata
import wave
from dataclasses import dataclass, field
from pathlib import Path

import jiwer
import numpy as np
import sherpa_onnx

SR = 16000
MODELS = Path.home() / ".local/share/callsubs/models"
FIX = Path(__file__).resolve().parent.parent / "tests/fixtures"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower().replace("ё", "е")
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load(p: Path) -> np.ndarray:
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def recognizer(model_dir: Path, threads: int, feat_dim: int = 128) -> sherpa_onnx.OnlineRecognizer:
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(model_dir / "tokens.txt"),
        encoder=str(model_dir / "encoder.int8.onnx"),
        decoder=str(model_dir / "decoder.int8.onnx"),
        joiner=str(model_dir / "joiner.int8.onnx"),
        num_threads=threads,
        feature_dim=feat_dim,
        decoding_method="greedy_search",
        enable_endpoint_detection=False,
        rule1_min_trailing_silence=1.2,
        rule2_min_trailing_silence=0.6,
        rule3_min_utterance_length=20,
    )


@dataclass
class Result:
    hyp: list[str] = field(default_factory=list)
    chunk_ms: list[float] = field(default_factory=list)
    first_partial_lat: list[float] = field(default_factory=list)
    final_lat: list[float] = field(default_factory=list)
    audio_sec: float = 0.0
    cpu_sec: float = 0.0
    refs: list[str] = field(default_factory=list)
    compute_sec: float = 0.0


def run_file(rec: sherpa_onnx.OnlineRecognizer, wav: Path, lang: str, chunk_ms: int,
             realtime: bool, res: Result) -> None:
    """Continuous stream (no reset on pauses), utterances cut by text offset at segment ends."""
    pcm = load(wav)
    segs = json.loads(wav.with_suffix(".json").read_text())
    step = int(SR * chunk_ms / 1000)
    st = rec.create_stream()
    st.set_option("language", lang)
    seg_i, seen_partial, offset, last_text = 0, False, 0, ""
    changed_at = 0.0
    t_start = time.monotonic()
    cpu0 = time.process_time()
    total = len(pcm) + SR
    for off in range(0, total, step):
        chunk = pcm[off: off + step]
        if chunk.size < step:
            chunk = np.concatenate([chunk, np.zeros(step - chunk.size, dtype=np.float32)])
        audio_t = (off + step) / SR
        if realtime:
            delay = t_start + audio_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        t0 = time.perf_counter()
        st.accept_waveform(SR, chunk)
        while rec.is_ready(st):
            rec.decode_stream(st)
        text = rec.get_result(st)
        dt = time.perf_counter() - t0
        res.chunk_ms.append(dt * 1000)
        res.compute_sec += dt
        if text != last_text:
            changed_at = audio_t + dt
            last_text = text
        cur = text[offset:].strip()
        if seg_i < len(segs):
            seg = segs[seg_i]
            if audio_t >= seg["start"] and cur and not seen_partial:
                res.first_partial_lat.append(audio_t + dt - seg["start"])
                seen_partial = True
            # VAD-like cut: pause_ms (0.6 s) after the segment end
            if audio_t >= seg["end"] + 0.6:
                res.hyp.append(cur)
                res.final_lat.append(max(0.0, changed_at - seg["end"]))
                offset = len(text)
                seg_i += 1
                seen_partial = False
    res.cpu_sec += time.process_time() - cpu0
    res.audio_sec += len(pcm) / SR
    res.refs += [s["text"] for s in segs]


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    return float(np.percentile(np.array(xs), q))


def summary(name: str, lang: str, res: Result) -> dict[str, float]:
    ref = norm(" ".join(res.refs))
    hyp = norm(" ".join(res.hyp))
    nodig = [(r, h) for r, h in zip(res.refs, res.hyp, strict=False) if not re.search(r"\d", r)]
    out = {
        "wer": round(jiwer.wer(ref, hyp) * 100, 1),
        "wer_nodigits": round(jiwer.wer(norm(" ".join(r for r, _ in nodig)),
                                        norm(" ".join(h for _, h in nodig))) * 100, 1),
        "rtf": round(res.compute_sec / res.audio_sec, 3),
        "cpu_per_audio_s": round(res.cpu_sec / res.audio_sec, 2),
        "chunk_p50_ms": round(pct(res.chunk_ms, 50), 1),
        "chunk_p95_ms": round(pct(res.chunk_ms, 95), 1),
        "first_partial_p50_s": round(pct(res.first_partial_lat, 50), 2),
        "first_partial_p95_s": round(pct(res.first_partial_lat, 95), 2),
        "text_settle_after_end_p50_s": round(pct(res.final_lat, 50), 2),
        "text_settle_after_end_p95_s": round(pct(res.final_lat, 95), 2),
    }
    print(f"  {name:<16} " + "  ".join(f"{k}={v}" for k, v in out.items()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nemotron-3.5-160ms-int8")
    ap.add_argument("--chunk-ms", type=int, default=160)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dual", action="store_true", help="two lanes concurrently (en+ru)")
    ap.add_argument("--out-model", default=None, help="model dir for outgoing lane in --dual")
    ap.add_argument("--out-chunk-ms", type=int, default=None)
    ap.add_argument("--out-threads", type=int, default=2)
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    rec = recognizer(MODELS / args.model, args.threads)
    print(f"model {args.model} loaded in {time.monotonic() - t0:.1f}s, threads={args.threads}")
    results: dict[str, object] = {}
    if not args.dual:
        for lang in ("en", "ru"):
            res = Result()
            for wav in sorted((FIX / lang).glob("*.wav")):
                run_file(rec, wav, lang, args.chunk_ms, args.realtime, res)
            results[lang] = summary(f"{lang} single", lang, res)
            if args.show:
                print("   HYP:", " | ".join(res.hyp)[:600])
        # language auto vs forced on ru
        res = Result()
        for wav in sorted((FIX / "ru").glob("*.wav")):
            run_file(rec, wav, "auto", args.chunk_ms, args.realtime, res)
        results["ru_auto"] = summary("ru language=auto", "ru", res)
    else:
        out_model = args.out_model or args.model
        rec2 = rec if out_model == args.model else recognizer(MODELS / out_model, args.out_threads)
        lanes = {
            "incoming(en)": ("en", rec, args.chunk_ms),
            "outgoing(ru)": ("ru", rec2, args.out_chunk_ms or args.chunk_ms),
        }
        res_map = {k: Result() for k in lanes}

        def worker(key: str) -> None:
            lang, r, cms = lanes[key]
            for wav in sorted((FIX / lang).glob("*.wav")):
                run_file(r, wav, lang, cms, args.realtime, res_map[key])

        th = [threading.Thread(target=worker, args=(k,)) for k in lanes]
        tw = time.monotonic()
        for t in th:
            t.start()
        for t in th:
            t.join()
        wall = time.monotonic() - tw
        for k, (lang, _, _) in lanes.items():
            results[k] = summary(k, lang, res_map[k])
        audio = max(r.audio_sec for r in res_map.values())
        print(f"  dual wall={wall:.1f}s for {audio:.1f}s audio per lane → wall RTF {wall / audio:.3f}")
        results["dual_wall_rtf"] = round(wall / audio, 3)
    _ = statistics
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
