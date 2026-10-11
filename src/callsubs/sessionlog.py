"""Session log for analytics (``session.save_transcript`` / ``session.save_audio``, DL-43).

One directory per session: ``~/.local/share/callsubs/sessions/<YYYYmmdd-HHMMSS>/`` (0700):

- ``transcript.jsonl`` (0600) — one JSON object per line:
  ``start`` (languages, translator, ASR model), ``utt`` (a finished utterance: recognised text, fast
  translation, translator, latencies, position in the audio file), ``refine`` (careful translation
  of a block of utterances and how long it took), ``end`` (stage latency summary);
- ``incoming.flac`` (or ``.wav`` without libsndfile) — the incoming sound exactly as recognised,
  16 kHz mono; ``audio_t0``/``audio_t1`` in ``utt`` records are seconds in this file.

Speech text and sound stay on this machine and are written only when the user enabled it.
Sessions older than ``session.keep_days`` are deleted at start.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import IO, Any

import numpy as np

from callsubs import logs, paths
from callsubs.config import Config, Lane

log = logs.get("sessionlog")

RATE = 16000


def sessions_dir() -> Path:
    return paths.data_dir() / "sessions"


def _private_dir(p: Path) -> Path:
    p.mkdir(mode=0o700, parents=True, exist_ok=True)
    p.chmod(0o700)
    return p


def _private_file(p: Path, binary: bool = False) -> IO[Any]:
    """Created 0600 regardless of umask, never through a symlink."""
    flags = os.O_WRONLY | os.O_CREAT | paths.SAFE_OPEN | (os.O_TRUNC if binary else os.O_APPEND)
    fd = os.open(p, flags, 0o600)
    return os.fdopen(fd, "wb") if binary else os.fdopen(fd, "a", encoding="utf-8")


def prune(keep_days: int, now: float | None = None) -> int:
    """Delete session directories (and old-style transcripts) older than ``keep_days``."""
    if keep_days <= 0:
        return 0
    limit = (now or time.time()) - keep_days * 86400
    n = 0
    for base in (sessions_dir(), paths.transcripts_dir()):
        if not base.is_dir():
            continue
        for p in base.iterdir():
            try:
                if p.is_symlink() or p.stat().st_mtime >= limit:
                    continue
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink()
                n += 1
            except OSError:
                continue
    return n


class AudioWriter:
    """16 kHz mono int16; FLAC through libsndfile if available, else WAV."""

    def __init__(self, stem: Path) -> None:
        self.samples = 0
        self._sf: Any = None
        self._wav: wave.Wave_write | None = None
        try:
            import soundfile  # type: ignore[import-untyped]

            self.path = stem.with_suffix(".flac")
            fh = _private_file(self.path, binary=True)
            self._sf = soundfile.SoundFile(fh, mode="w", samplerate=RATE, channels=1, format="FLAC",
                                           subtype="PCM_16")
            self._fh = fh
        except (ImportError, OSError, RuntimeError):
            self.path = stem.with_suffix(".wav")
            self._fh = _private_file(self.path, binary=True)
            self._wav = wave.open(self._fh, "wb")  # noqa: SIM115 — kept open for the session
            self._wav.setnchannels(1)
            self._wav.setsampwidth(2)
            self._wav.setframerate(RATE)

    @property
    def seconds(self) -> float:
        return self.samples / RATE

    def write(self, pcm: np.ndarray) -> None:
        data = (np.clip(pcm, -1.0, 1.0) * 32767).astype(np.int16)
        if self._sf is not None:
            self._sf.write(data)
        elif self._wav is not None:
            self._wav.writeframes(data.tobytes())
        self.samples += len(data)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            if self._sf is not None:
                self._sf.close()
            if self._wav is not None:
                self._wav.close()
        with contextlib.suppress(Exception):
            self._fh.close()


class SessionLog:
    def __init__(self, cfg: Config, info: dict[str, Any]) -> None:
        self.cfg = cfg
        self.dir = _private_dir(_private_dir(sessions_dir()) / f"{datetime.now():%Y%m%d-%H%M%S}")
        self.text = _private_file(self.dir / "transcript.jsonl") if cfg.session.save_transcript else None
        self.audio: dict[Lane, AudioWriter] = {}
        if cfg.session.save_audio:
            self.audio["incoming"] = AudioWriter(self.dir / "incoming")
        self._marks: dict[tuple[Lane, int], dict[str, float]] = {}  # utterance positions in the audio file
        self.write({"type": "start", **info})
        log.info("session log", path=str(self.dir), transcript=self.text is not None, audio=bool(self.audio))

    # ---------------------------------------------------------------- audio

    def pcm(self, lane: Lane, pcm: np.ndarray) -> None:
        w = self.audio.get(lane)
        if w is not None:
            w.write(pcm)

    def audio_pos(self, lane: Lane, lag_sec: float = 0.0) -> float | None:
        """Position in the lane's audio file of an event ``lag_sec`` before the newest sample."""
        w = self.audio.get(lane)
        return round(max(0.0, w.seconds - lag_sec), 2) if w is not None else None

    def mark(self, lane: Lane, utt: int, key: str, lag_sec: float) -> None:
        """Remember where utterance ``utt`` starts/ends (``audio_t0``/``audio_t1``) in the audio file."""
        pos = self.audio_pos(lane, lag_sec)
        if pos is None:
            return
        self._marks.setdefault((lane, utt), {}).setdefault(key, pos)
        if len(self._marks) > 200:
            for k in list(self._marks)[:100]:
                del self._marks[k]

    # ---------------------------------------------------------------- text

    def write(self, rec: dict[str, Any]) -> None:
        if self.text is None:
            return
        rec = {"t": datetime.now().isoformat(timespec="milliseconds"), **rec}
        self.text.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.text.flush()

    def utterance(self, lane: Lane, utt: int, src: str, dst: str, translator: str, untranslated: bool,
                  timings: dict[str, float | None]) -> None:
        rec: dict[str, Any] = {"type": "utt", "lane": lane, "utt": utt, "src": src, "fast": dst,
                               "translator": translator, "untranslated": untranslated,
                               **{k: v for k, v in timings.items() if v is not None},
                               **self._marks.pop((lane, utt), {})}
        self.write(rec)

    def refine(self, lane: Lane, ids: list[int], src: str, fast: str, refined: str | None, ms: float,
               engine: str) -> None:
        self.write({"type": "refine", "lane": lane, "utts": ids, "src": src, "fast": fast,
                    "refined": refined, "ms": round(ms), "engine": engine})

    def close(self, summary: dict[str, Any] | None = None) -> None:
        self.write({"type": "end", **(summary or {})})
        for w in self.audio.values():
            w.close()
        if self.text is not None:
            self.text.close()
