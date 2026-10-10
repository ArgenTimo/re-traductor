"""Translator protocol (TRANSLATION §1)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from callsubs.bus import TranslatorTag
from callsubs.config import Lane


@dataclass(frozen=True, slots=True)
class MTRequest:
    lane: Lane
    utt_id: int
    revision: int
    src_lang: str
    dst_lang: str
    text: str
    final: bool
    context: list[tuple[str, str]] = field(default_factory=list)
    glossary: dict[str, str] = field(default_factory=dict)
    draft: str = ""  # careful pass: the fast translation of the same text (editors may use it)


class TranslatorError(RuntimeError):
    """Backend unavailable or failed; the caller shows the source text and may fall back."""


@runtime_checkable
class Translator(Protocol):
    name: TranslatorTag

    async def start(self) -> None: ...

    def translate(self, req: MTRequest) -> AsyncIterator[str]:
        """Yields the FULL translation so far after each received piece; the last value is final.

        Cancelling the consuming task must abort the request (close the HTTP stream / CLI turn).
        """
        ...

    async def close(self) -> None: ...

    def supports(self, src: str, dst: str) -> bool: ...


def max_tokens_for(text: str) -> int:
    """2.5 × source tokens + 16 (TRANSLATION §2.1); ~3.5 chars per token for EN/RU text."""
    return int(2.5 * max(1, len(text) / 3.5)) + 16


def clean_output(text: str) -> str:
    """Strip wrappers small models/LLMs sometimes add around a translation."""
    t = text.strip()
    for tag in ("<utt>", "</utt>"):
        t = t.replace(tag, "")
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'«»“”":
        t = t[1:-1]
    if t.startswith("«") and t.endswith("»"):
        t = t[1:-1]
    return t.strip()
