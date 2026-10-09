"""Build dialog-like WAV fixtures from FLEURS (CC-BY-4.0).

Concatenates FLEURS dev utterances (silence-trimmed, levelled to -24 dBFS RMS) with pauses
(0.7–1.4 s) into ~70 s files:

    tests/fixtures/<lang>/dialog_NN.wav   16 kHz mono s16
    tests/fixtures/<lang>/dialog_NN.txt   reference transcript (one utterance per line)
    tests/fixtures/<lang>/dialog_NN.json  [{"start": s, "end": s, "text": ...}, ...]

Usage:
    uv run python scripts/make_fixtures.py --fleurs ~/.local/share/callsubs/datasets/fleurs

FLEURS dev tarballs (data/<lang>/audio/dev.tar.gz + dev.tsv) must be downloaded first.
WAV files are not committed (see .gitignore); this script regenerates them deterministically.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import tarfile
import wave
from pathlib import Path

import numpy as np

LANGS = {"en": "en_us", "ru": "ru_ru"}
SR = 16000


def read_wav(data: bytes) -> np.ndarray:
    import io

    import soundfile as sf

    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    assert sr == SR, sr
    mono = normalize_loudness(trim_silence(audio.mean(axis=1)))
    return (np.clip(mono, -1.0, 1.0) * 32767).astype(np.int16)


def normalize_loudness(x: np.ndarray, target_dbfs: float = -24.0, peak: float = 0.9) -> np.ndarray:
    """Some FLEURS clips are recorded at -55 dBFS; call apps deliver AGC-levelled speech."""
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
    gain = 10 ** (target_dbfs / 20) / rms
    gain = min(gain, peak / (float(np.abs(x).max()) + 1e-12))
    return (x * gain).astype(np.float32)


def trim_silence(x: np.ndarray, margin_s: float = 0.05) -> np.ndarray:
    """Cut leading/trailing silence so that segment marks match speech onset/offset."""
    frame = int(0.02 * SR)
    n = len(x) // frame
    if n == 0:
        return x
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    loud = db > db.max() - 22.0
    # require 3 consecutive loud frames so that clicks/breaths are not taken as onset
    run = np.convolve(loud.astype(int), np.ones(3, dtype=int), mode="valid") == 3
    voiced = np.nonzero(run)[0]
    if voiced.size == 0:
        return x
    m = int(margin_s * SR)
    return x[max(0, voiced[0] * frame - m): min(len(x), (voiced[-1] + 3) * frame + m)]


def load_lang(root: Path, code: str) -> list[tuple[str, np.ndarray]]:
    rows: dict[str, str] = {}
    with open(root / code / "dev.tsv", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            rows.setdefault(row[1], row[2])  # filename -> raw transcription
    out: list[tuple[str, np.ndarray]] = []
    with tarfile.open(root / code / "dev.tar.gz") as tar:
        for m in tar:
            name = Path(m.name).name
            if not m.isfile() or name not in rows:
                continue
            fobj = tar.extractfile(m)
            assert fobj is not None
            out.append((rows[name], read_wav(fobj.read())))
    out.sort(key=lambda x: x[0])
    return out


def build(items: list[tuple[str, np.ndarray]], target_sec: float, rng: random.Random, max_dur: float = 14.0) -> tuple[
    np.ndarray, list[dict[str, object]]
]:
    chunks: list[np.ndarray] = [np.zeros(int(0.5 * SR), dtype=np.int16)]
    t = 0.5
    segs: list[dict[str, object]] = []
    while t < target_sec and items:
        text, pcm = items.pop()
        dur = len(pcm) / SR
        if dur > max_dur or re.search(r"\d", text):
            continue  # digits: ASR spells numbers out, WER would measure normalisation, not recognition
        segs.append({"start": round(t, 3), "end": round(t + dur, 3), "text": text})
        chunks.append(pcm)
        t += dur
        pause = rng.uniform(0.7, 1.4)
        chunks.append(np.zeros(int(pause * SR), dtype=np.int16))
        t += pause
    return np.concatenate(chunks), segs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleurs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("tests/fixtures"))
    ap.add_argument("--count", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=70.0)
    ap.add_argument("--short-count", type=int, default=2, help="extra files of short, call-like utterances")
    args = ap.parse_args()
    for lang, code in LANGS.items():
        rng = random.Random(1234)
        items = load_lang(args.fleurs.expanduser(), code)
        rng.shuffle(items)
        d = args.out / lang
        d.mkdir(parents=True, exist_ok=True)
        jobs = [(f"dialog_{i:02d}", 14.0) for i in range(1, args.count + 1)]
        jobs += [(f"short_{i:02d}", 4.5) for i in range(1, args.short_count + 1)]
        for name, max_dur in jobs:
            pcm, segs = build(items, args.seconds, rng, max_dur)
            stem = d / name
            with wave.open(str(stem.with_suffix(".wav")), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR)
                w.writeframes(pcm.tobytes())
            stem.with_suffix(".txt").write_text("\n".join(str(s["text"]) for s in segs) + "\n")
            stem.with_suffix(".json").write_text(json.dumps(segs, ensure_ascii=False, indent=1) + "\n")
            print(f"{stem}.wav  {len(pcm) / SR:.1f}s  {len(segs)} utterances")


if __name__ == "__main__":
    main()
