"""Voice calibration (DL-63): my voices for cloning, ``~/.local/share/callsubs/voices/<name>/``:
``ref.wav`` (a clean 5–20 s sample, 24 kHz mono), ``ref.txt`` (what is said in it), ``meta.json``.
A voice is used by the dub engine ``clone:<name>`` (tts/clone.py). Private: 0700/0600.

Sources of a sample: the microphone (I read a prompted text), the computer's sound (a video, a call
— handy for testing; only clone voices you are allowed to), or the best clip of the collected
samples of my voice (voice_samples.py).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from callsubs import paths

RATE = 24000
NAME = re.compile(r"^[\w\- ]{1,40}$", re.UNICODE)

PROMPTS = {
    "ru": "Сегодня отличная погода, и я решил немного прогуляться по парку. Мне нравится слушать, как шумят "
          "деревья и поют птицы. Вечером я обычно читаю книгу или смотрю интересный фильм.",
    "en": "Today the weather is wonderful, so I decided to take a short walk in the park. I like listening to the "
          "trees and the birds. In the evening I usually read a book or watch an interesting film.",
    "uk": "Сьогодні чудова погода, і я вирішив трохи прогулятися парком. Мені подобається слухати, як шумлять "
          "дерева і співають птахи.",
    "es": "Hoy hace un tiempo estupendo, así que decidí dar un paseo por el parque. Me gusta escuchar los árboles "
          "y los pájaros.",
    "de": "Heute ist wunderbares Wetter, deshalb bin ich ein bisschen im Park spazieren gegangen. Ich höre gern "
          "den Bäumen und den Vögeln zu.",
}


@dataclass(frozen=True, slots=True)
class VoiceProfile:
    name: str
    dir: Path
    text: str
    lang: str
    seconds: float
    source: str

    @property
    def wav(self) -> Path:
        return self.dir / "ref.wav"


def voices_dir() -> Path:
    return paths.data_dir() / "voices"


def _private_dir(p: Path) -> Path:
    p.mkdir(mode=0o700, parents=True, exist_ok=True)
    p.chmod(0o700)
    return p


def _write_private(p: Path, data: bytes) -> None:
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


def wav_bytes(pcm: np.ndarray, rate: int = RATE) -> bytes:
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as w:
        raw, rate, ch = w.readframes(w.getnframes()), w.getframerate(), w.getnchannels()
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, rate


def clean_sample(pcm: np.ndarray, rate: int) -> np.ndarray:
    """Trim the silence at both ends and normalise to −20 dBFS RMS (cloning copies the loudness too)."""
    from callsubs.tts.base import trim_silence

    pcm = trim_silence(pcm.astype(np.float32), rate, threshold=0.02, keep_sec=0.15)
    rms = float(np.sqrt(np.mean(pcm ** 2))) if len(pcm) else 0.0
    if rms > 1e-4:
        pcm = np.clip(pcm * (0.1 / rms), -1.0, 1.0)
    return pcm.astype(np.float32)


def save_profile(name: str, pcm: np.ndarray, rate: int, text: str, lang: str, source: str) -> VoiceProfile:
    name = name.strip()
    if not NAME.fullmatch(name):
        raise ValueError("voice name: letters, digits, spaces, '-' and '_' (up to 40)")
    from callsubs.tts.base import resample

    pcm = resample(clean_sample(pcm, rate), rate, RATE)
    if len(pcm) < 3 * RATE:
        raise ValueError("the sample is shorter than 3 seconds of speech")
    d = _private_dir(_private_dir(voices_dir()) / name)
    _write_private(d / "ref.wav", wav_bytes(pcm))
    _write_private(d / "ref.txt", text.strip().encode())
    meta = {"lang": lang, "source": source, "seconds": round(len(pcm) / RATE, 1),
            "created": datetime.now().isoformat(timespec="seconds")}
    _write_private(d / "meta.json", json.dumps(meta, ensure_ascii=False).encode())
    return load_profile(name)


def load_profile(name: str) -> VoiceProfile:
    d = voices_dir() / name
    meta = json.loads((d / "meta.json").read_text())
    return VoiceProfile(name, d, (d / "ref.txt").read_text().strip(), str(meta.get("lang", "")),
                        float(meta.get("seconds", 0)), str(meta.get("source", "")))


def list_profiles() -> list[VoiceProfile]:
    d = voices_dir()
    out = []
    for p in sorted(d.iterdir()) if d.is_dir() else []:
        if (p / "ref.wav").is_file() and (p / "meta.json").is_file():
            out.append(load_profile(p.name))
    return out


def delete_profile(name: str) -> None:
    d = voices_dir() / name
    if d.is_dir() and d.parent == voices_dir():
        shutil.rmtree(d)


async def record(source: str, seconds: float, device: str | None = None) -> tuple[np.ndarray, int]:
    """``source``: "mic" (the default microphone or ``device``) or "computer" (what plays now)."""
    exe = shutil.which("parec")
    if exe is None:
        raise RuntimeError("parec not found (install pulseaudio-utils)")
    dev = device or ("@DEFAULT_MONITOR@" if source == "computer" else "@DEFAULT_SOURCE@")
    rate = 16000
    p = await asyncio.create_subprocess_exec(
        exe, f"--device={dev}", "--format=s16le", f"--rate={rate}", "--channels=1", "--raw",
        "--client-name=callsubs-calibration", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    assert p.stdout is not None
    want = int(seconds * rate) * 2
    data = b""
    try:
        while len(data) < want:
            chunk = await asyncio.wait_for(p.stdout.read(want - len(data)), seconds + 5)
            if not chunk:
                break
            data += chunk
    finally:
        p.kill()
        await p.wait()
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0, rate


def best_collected_clip(lang: str, target_sec: float = 12.0) -> tuple[np.ndarray, int, str] | None:
    """From the collected samples of my voice: consecutive clips joined up to ~``target_sec``."""
    from callsubs.voice_samples import samples_dir

    d = samples_dir(lang)
    meta = d / "metadata.csv"
    if not meta.is_file():
        return None
    rows = [ln.split("|", 1) for ln in meta.read_text(encoding="utf-8").splitlines() if "|" in ln]
    pcs: list[np.ndarray] = []
    texts: list[str] = []
    rate = 16000
    total = 0.0
    for sid, text in reversed(rows):  # the newest first
        wav = d / "wavs" / f"{sid}.wav"
        if not wav.is_file():
            continue
        pcm, rate = read_wav(wav)
        pcs.insert(0, pcm)
        texts.insert(0, text)
        total += len(pcm) / rate
        if total >= target_sec:
            break
    if not pcs:
        return None
    gap = np.zeros(int(0.25 * rate), np.float32)
    joined = np.concatenate([x for pc in pcs for x in (pc, gap)])
    return joined, rate, " ".join(texts)
