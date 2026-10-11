"""What has to be downloaded before the subtitles can start (DL-90): the first-run experience.

A new user should not meet "ASR model … is not installed: run `callsubs models download`". The panel asks
``missing(cfg)`` and offers one button with the total size; ``download(...)`` reports progress per file.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from callsubs import models
from callsubs.config import Config

PURPOSE = {  # what each kind of model is for, in the user's words (English keys of the locales)
    "vad": "speech detection",
    "asr": "speech recognition",
    "mt": "translation",
    "speaker": "telling voices apart",
    "bin": "translation engine (llama.cpp)",
    "llm": "reply suggestions",
    "tts": "dubbing voice",
    "separation": "voice / background separation",
}


@dataclass(frozen=True, slots=True)
class Need:
    name: str
    size_mb: int
    purpose: str  # English key: translate with the interface's Tr


def missing(cfg: Config) -> list[Need]:
    """Models the current settings need and that are not on this computer yet (smallest first)."""
    want: list[str] = list(models.default_models())
    if cfg.mt.backend in ("local", "auto") and cfg.mt.local.model in models.REGISTRY:
        want.append(cfg.mt.local.model)
        if models.llama_server_bin(cfg.mt.local.server_bin) is None:
            want.append("llama-server")
    if cfg.assist.enabled and cfg.assist.model in models.REGISTRY:
        want.append(cfg.assist.model)
    out: list[Need] = []
    for name in dict.fromkeys(want):
        spec = models.REGISTRY.get(name)
        if spec is None:
            continue
        installed = models.llama_server_bin(cfg.mt.local.server_bin) is not None if spec.kind == "bin" \
            else models.is_installed(name)
        if not installed:
            out.append(Need(name, spec.size_mb, PURPOSE.get(spec.kind, spec.kind)))
    return sorted(out, key=lambda n: n.size_mb)


def total_mb(needs: list[Need]) -> int:
    return sum(n.size_mb for n in needs)


def size_text(mb: int) -> str:
    return f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{mb} MB"


def download(needs: list[Need], progress: Callable[[str, float], None] | None = None) -> None:
    """Download each one in turn; ``progress(name, share 0…1 of everything)``. Raises on the first failure."""
    total = max(1, total_mb(needs))
    done = 0.0
    for n in needs:
        def step(_file: str, got: int, size: int, n: Need = n, before: float = done) -> None:
            if progress is not None and size > 0:
                progress(n.name, min(1.0, (before + n.size_mb * got / size) / total))

        if n.name == "llama-server":
            models.install_llama_server(progress=step)
        else:
            models.download(n.name, progress=step)
        done += n.size_mb
        if progress is not None:
            progress(n.name, min(1.0, done / total))
