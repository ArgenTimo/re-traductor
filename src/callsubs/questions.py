"""Is it a question? (DL-68) — from the original: its words, its punctuation and the voice's
intonation. Used by the careful pass: a question gets "?" (instead of the "." recognition often
puts) and its own colour.

Scores, summed per source sentence (question if ≥ 2):
- the recogniser already put "?" — 2 (it also puts it on indirect questions:
  "…не скрывает, зачем…?");
- an interrogative word opening the sentence — 2 for unambiguous ones ("почему", "why", "сколько"),
  1 for words that also start statements ("как", "когда", "how", "when");
- the particle "ли" in the main clause (its first three words), tag questions ("…, да?", "…, right?",
  "isn't it"), English inversion
  ("do you…", "is it…", "can we…") — 2;
- intonation: pitch at the end of the phrase vs. the phrase (semitones): a rise ≥ 4 decides on its own
  only for a short (≤ 8 words) finished sentence — a long phrase rising at its end is usually an
  unfinished thought; ≥ 2 → 1; a clear fall ≤ −2 → −1; jumps > 9 are pitch-tracking (octave) errors.
  Measured live (DL-68): statements with "?" from the recogniser fall by ~3 semitones.
"""

from __future__ import annotations

import math
import re

import numpy as np

SR = 16000

_RU_STRONG = ("почему", "зачем", "сколько", "кто", "куда", "откуда", "чей", "чья", "чьё", "чьи", "разве",
              "неужели", "какой", "какая", "какое", "какие", "каким", "какую", "каков", "отчего", "доколе")
_RU_WEAK = ("как", "что", "когда", "где", "чем", "чего", "кому", "кого")
_EN_STRONG = ("why", "which", "whose", "whom")
_EN_WEAK = ("what", "how", "when", "where", "who")
_EN_AUX = ("do", "does", "did", "is", "are", "was", "were", "can", "could", "will", "would", "should", "shall",
           "have", "has", "had", "may", "might", "must", "isn't", "aren't", "don't", "doesn't", "didn't", "can't",
           "won't", "wouldn't", "shouldn't", "haven't", "hasn't")
_ES = ("qué", "por qué", "cómo", "cuándo", "dónde", "quién", "quiénes", "cuál", "cuánto", "cuánta")
_DE = ("warum", "wieso", "weshalb", "wie", "wann", "wo", "wer", "was", "welche", "welcher", "wohin", "woher")
_FR = ("pourquoi", "comment", "quand", "où", "qui", "quoi", "quel", "quelle", "combien", "est-ce que")
_TAGS = re.compile(r",\s*(да|правда|верно|нет|так|ведь|right|isn't it|don't you|aren't you|okay|ok|"
                   r"no|yes|correct|¿no|n'est-ce pas|oder|nicht wahr)\s*[.?!…]*$", re.I)
_SENT = re.compile(r"(?<=[.!?…])\s+")


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENT.split(text.strip()) if s.strip()]


def script_lang(text: str) -> str:
    """For ``auto`` lanes: Cyrillic → ru, otherwise en (the cues below are per language)."""
    return "ru" if re.search(r"[а-яё]", text, re.I) else "en"


def text_score(sentence: str, lang: str) -> float:
    s = sentence.strip()
    if not s:
        return 0.0
    lang = (script_lang(s) if lang in ("", "auto") else lang).split("-")[0].lower()
    low = s.lower().lstrip("«\"'(¿¡-— ")
    first = re.split(r"[\s,]+", low, maxsplit=1)[0]
    score = 2.0 if s.rstrip("»\"')").endswith("?") else 0.0
    if _TAGS.search(s):
        score += 2
    if lang in ("ru", "uk", "be"):
        if first in _RU_STRONG:
            score += 2
        elif first in _RU_WEAK:
            score += 1
        # "ли" asks only in the main clause ("Знаешь ли ты…", "Будет ли…"); after a comma it is an
        # indirect question inside a statement ("…непонятно, будет ли у него эффект")
        if "ли" in low.split()[:3] or low.endswith("не так ли") or "не так ли?" in low:
            score += 2
    elif lang == "en":
        if first in _EN_STRONG:
            score += 2
        elif first in _EN_WEAK:
            score += 1
        if first in _EN_AUX and len(low.split()) >= 3:
            score += 2
    elif lang == "es":
        score += 2 if any(low.startswith(w) for w in _ES) or s.startswith("¿") else 0
    elif lang == "de":
        score += 2 if first in _DE else 0
    elif lang == "fr":
        score += 2 if any(low.startswith(w) for w in _FR) else 0
    return score


# ---------------------------------------------------------------- intonation


def pitch_track(pcm: np.ndarray, sr: int = SR, frame: float = 0.04, hop: float = 0.01,
                fmin: float = 70.0, fmax: float = 400.0) -> np.ndarray:
    """F0 per hop (Hz, NaN where unvoiced): normalised autocorrelation, cheap enough for every phrase."""
    n, h = int(frame * sr), int(hop * sr)
    lo, hi = int(sr / fmax), int(sr / fmin)
    if len(pcm) < n + hi:
        return np.zeros(0)
    energy_floor = max(1e-4, float(np.percentile(np.abs(pcm), 60)) * 0.5)
    out = []
    for start in range(0, len(pcm) - n - hi, h):
        x = pcm[start:start + n + hi].astype(np.float64)
        x = x - x.mean()
        if np.sqrt(np.mean(x[:n] ** 2)) < energy_floor:
            out.append(np.nan)
            continue
        ref = x[:n]
        e0 = float(np.dot(ref, ref))
        rs = [float(np.dot(ref, x[k:k + n])) / math.sqrt(e0 * float(np.dot(x[k:k + n], x[k:k + n])) + 1e-12)
              for k in range(lo, hi)]
        best = max(rs)
        # the shortest period that fits almost as well: multiples of the period fit too (octave errors)
        lag = lo + next(i for i, r in enumerate(rs) if r >= 0.9 * best
                        and (i + 1 >= len(rs) or r >= rs[i + 1]) and (i == 0 or r >= rs[i - 1]))
        out.append(sr / lag if best > 0.55 else np.nan)
    return np.array(out)


def final_rise(pcm: np.ndarray, sr: int = SR, tail_sec: float = 0.35) -> float | None:
    """Pitch of the last voiced ``tail_sec`` against the rest of the phrase, in semitones."""
    if len(pcm) > 6 * sr:  # only the end matters; keep it cheap
        pcm = pcm[-6 * sr:]
    f0 = pitch_track(pcm[::2], sr // 2) if sr >= 16000 else pitch_track(pcm, sr)
    voiced = np.flatnonzero(~np.isnan(f0)) if len(f0) else np.zeros(0, dtype=int)
    if len(voiced) < 15:
        return None
    tail_n = max(4, int(tail_sec / 0.01))
    tail = f0[voiced[-tail_n:]]
    body = f0[voiced[:-tail_n]]
    if len(body) < 8:
        return None
    return float(12 * math.log2(np.median(tail) / np.median(body)))


def intonation_score(rise: float | None, sentence: str = "") -> float:
    if rise is None or abs(rise) > 9:
        return 0.0
    short = len(sentence.split()) <= 8 and bool(re.search(r"[.?!…»\"')]$", sentence.strip()))
    if rise >= 4:
        return 2.0 if short else 1.0
    if rise >= 2:
        return 1.0
    if rise <= -2:
        return -1.0
    return 0.0


def is_question(sentence: str, lang: str, rise: float | None = None) -> bool:
    return text_score(sentence, lang) + intonation_score(rise, sentence) >= 2.0


# ---------------------------------------------------------------- punctuation


def as_question(sentence: str) -> str:
    """"…." / "…" → "…?" (keeps closing quotes; Spanish gets its opening "¿")."""
    s = sentence.rstrip()
    m = re.match(r"^(.*?)([.!…]*)([»\"')\]]*)$", s, re.S)
    if not m:
        return s
    body, _end, close = m.groups()
    if body.endswith("?"):
        return s
    return f"{body}?{close}"


def as_statement(sentence: str) -> str:
    """A "?" the recogniser or the translator put on something that is not a question → "."."""
    return re.sub(r"\?([»\"')\]]*)$", r".\1", sentence.rstrip())


class PhraseAudio:
    """The last ``keep_sec`` of a lane's sound, to cut out a finished phrase for its intonation."""

    def __init__(self, keep_sec: float = 30.0) -> None:
        self.keep = int(keep_sec * SR)
        self._buf = np.zeros(0, np.float32)
        self._start = 0  # absolute sample number of _buf[0]
        self.total = 0
        self._marks: dict[int, int] = {}

    def feed(self, pcm: np.ndarray) -> None:
        self._buf = np.concatenate([self._buf, pcm.astype(np.float32, copy=False)])
        self.total += len(pcm)
        if len(self._buf) > self.keep * 1.5:
            cut = len(self._buf) - self.keep
            self._buf = self._buf[cut:]
            self._start += cut

    def begin(self, utt: int, lag_sec: float) -> None:
        self._marks.setdefault(utt, self.total - int((lag_sec + 0.3) * SR))
        if len(self._marks) > 100:
            for k in sorted(self._marks)[:50]:
                del self._marks[k]

    def end(self, utt: int, lag_sec: float) -> np.ndarray | None:
        start = self._marks.pop(utt, None)
        if start is None:
            return None
        stop = self.total - int(lag_sec * SR)
        a, b = max(start, self._start) - self._start, stop - self._start
        return self._buf[a:b].copy() if b - a > SR // 2 else None
