"""Who is speaking (DL-69): online speaker clustering per lane, step 1 of diarization.

Each finished phrase (its sound, cut by ``questions.PhraseAudio``) gets a voice embedding
(WeSpeaker ResNet34 via sherpa-onnx, CPU, tens of ms per phrase); it joins the closest known
voice if the cosine similarity is high enough, otherwise — if the phrase is long enough to trust —
it becomes a new voice. Works whatever the call looks like: several people at the other end or at
my microphone. Voices are numbered per lane (1, 2, …); the overlay, the session text and the log
show them with their own colour.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SR = 16000

PALETTE = ("#FFD166", "#06D6A0", "#EF476F", "#4CC9F0", "#F78C6B", "#B388EB", "#9BE564", "#FF9EC4")


def colour(speaker: int) -> str:
    return PALETTE[(speaker - 1) % len(PALETTE)]


class Embedder:
    """sherpa-onnx speaker embeddings (call from one worker thread)."""

    def __init__(self, model: str, threads: int = 1) -> None:
        import sherpa_onnx

        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=model, num_threads=threads, provider="cpu")
        self._x = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

    def __call__(self, pcm: np.ndarray) -> np.ndarray:
        s = self._x.create_stream()
        s.accept_waveform(SR, pcm.astype(np.float32, copy=False))
        s.input_finished()
        e = np.asarray(self._x.compute(s), dtype=np.float32)
        n = float(np.linalg.norm(e))
        return e / n if n > 0 else e


def median_pitch(pcm: np.ndarray) -> float | None:
    """Median F0 of a phrase, Hz (None: too little voiced speech). One phrase is noisy (±30 Hz)."""
    from callsubs.questions import pitch_track

    f0 = pitch_track(pcm[: 6 * SR][::2], SR // 2)
    f0 = f0[~np.isnan(f0)] if len(f0) else f0
    return float(np.median(f0)) if len(f0) >= 20 else None


def gender_of(pitches: list[float]) -> str | None:
    """"male" / "female" from the median of a speaker's phrase pitches (≤ 155 Hz / ≥ 175 Hz)."""
    if not pitches:
        return None
    med = float(np.median(pitches))
    return "male" if med <= 155 else "female" if med >= 175 else None


@dataclass
class _Voice:
    centroid: np.ndarray
    seconds: float


@dataclass
class SpeakerTracker:
    threshold: float = 0.8  # cosine similarity to join a known voice
    min_new_sec: float = 1.5  # a shorter phrase never creates a new voice (too unreliable)
    max_speakers: int = 8
    voices: list[_Voice] = field(default_factory=list)

    def assign(self, emb: np.ndarray, seconds: float) -> int | None:
        """1-based voice number, or None when the phrase is too short to tell and nothing matches."""
        if self.voices:
            sims = [float(np.dot(emb, v.centroid)) for v in self.voices]
            best = int(np.argmax(sims))
            if sims[best] >= self.threshold or len(self.voices) >= self.max_speakers:
                self._update(best, emb, seconds)
                return best + 1
            if seconds < self.min_new_sec:
                return best + 1 if sims[best] >= self.threshold * 0.7 else None
        elif seconds < self.min_new_sec:
            return None
        self.voices.append(_Voice(emb.copy(), seconds))
        return len(self.voices)

    def _update(self, i: int, emb: np.ndarray, seconds: float) -> None:
        v = self.voices[i]
        w = min(seconds, 10.0)  # a running mean weighted by speech time, capped (voices drift a little)
        c = v.centroid * min(v.seconds, 60.0) + emb * w
        n = float(np.linalg.norm(c))
        v.centroid = c / n if n > 0 else c
        v.seconds += seconds
