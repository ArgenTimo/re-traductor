"""My voice samples for training a voice of my own (``dub.collect_my_voice``, DL-55).

Each phrase I say into the microphone is saved as a WAV clip with its recognised text, in the
LJSpeech layout most voice trainers read (Piper, Coqui/XTTS fine-tuning, F5-TTS …):

    ~/.local/share/callsubs/voice-samples/<lang>/wavs/<id>.wav   16 kHz mono 16-bit
    ~/.local/share/callsubs/voice-samples/<lang>/metadata.csv    <id>|<text>

Opt-in, private (0700/0600), never sent anywhere. A trained voice is then used through a dub
engine: ``plugin:<module>:<Class>``, ``command`` or an OpenAI-compatible speech server.
"""

from __future__ import annotations

import os
import wave
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from callsubs import logs, paths

log = logs.get("voice")

SR = 16000
PRE_SEC = 0.25  # before the first recognised words (the speech starts a bit earlier)
TAIL_SEC = 0.3
MIN_SEC, MAX_SEC = 1.0, 20.0


def samples_dir(lang: str) -> Path:
    return paths.data_dir() / "voice-samples" / lang


class VoiceCollector:
    def __init__(self, lang: str, root: Path | None = None, keep_sec: float = 40.0) -> None:
        self.dir = root or samples_dir(lang)
        for d in (self.dir.parent, self.dir, self.dir / "wavs"):
            d.mkdir(mode=0o700, parents=True, exist_ok=True)
            d.chmod(0o700)
        self._ring: deque[np.ndarray] = deque()
        self._ring_start = 0  # absolute sample number of the first sample in the ring
        self._total = 0
        self.keep = int(keep_sec * SR)
        self._starts: dict[int, int] = {}
        self.saved = 0

    def feed(self, pcm: np.ndarray) -> None:
        self._ring.append(pcm.astype(np.float32, copy=False))
        self._total += len(pcm)
        while self._total - self._ring_start - len(self._ring[0]) > self.keep:
            self._ring_start += len(self._ring.popleft())

    def start(self, utt: int, lag_sec: float) -> None:
        self._starts.setdefault(utt, self._total - int((lag_sec + PRE_SEC) * SR))
        if len(self._starts) > 50:
            for k in sorted(self._starts)[:25]:
                del self._starts[k]

    def finish(self, utt: int, text: str, lag_sec: float) -> Path | None:
        start = self._starts.pop(utt, None)
        text = " ".join(text.replace("|", " ").split())
        if start is None or not text:
            return None
        end = self._total - int(max(0.0, lag_sec - TAIL_SEC) * SR)
        start = max(start, self._ring_start)
        if not MIN_SEC * SR <= end - start <= MAX_SEC * SR:
            return None
        buf = np.concatenate(list(self._ring)) if self._ring else np.zeros(0, np.float32)
        clip = buf[start - self._ring_start:end - self._ring_start]
        if len(clip) < MIN_SEC * SR:
            return None
        sid = datetime.now().strftime("%Y%m%d-%H%M%S-") + f"{utt:04d}"
        path = self.dir / "wavs" / f"{sid}.wav"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | paths.SAFE_OPEN, 0o600)
        with os.fdopen(fd, "wb") as f, wave.open(f, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((np.clip(clip, -1, 1) * 32767).astype(np.int16).tobytes())
        meta = self.dir / "metadata.csv"
        fd = os.open(meta, os.O_WRONLY | os.O_CREAT | os.O_APPEND | paths.SAFE_OPEN, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as mf:
            mf.write(f"{sid}|{text}\n")
        self.saved += 1
        return path
