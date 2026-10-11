"""Glossary of names and terms (TRANSLATION §5).

``~/.config/callsubs/glossary.toml``::

    ["en-de"]
    "Anna" = "Anna"
    "staging" = "<the term as it must read in German>"

    ["de-en"]
    "<the German term>" = "staging"

Only terms that occur in the utterance are sent to the translator.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from callsubs import logs, paths

log = logs.get("glossary")


class Glossary:
    def __init__(self, pairs: dict[str, dict[str, str]] | None = None) -> None:
        self.pairs = {k.lower(): dict(v) for k, v in (pairs or {}).items()}
        self._rx: dict[str, list[tuple[re.Pattern[str], str, str]]] = {}

    @classmethod
    def load(cls, path: Path | None = None) -> Glossary:
        p = path or paths.glossary_file()
        if not p.is_file():
            return cls()
        try:
            with open(p, "rb") as f:
                data = tomllib.load(f)
        except (OSError, tomllib.TOMLDecodeError) as e:
            log.warning("glossary not loaded", path=str(p), error=str(e))
            return cls()
        pairs = {k: {str(a): str(b) for a, b in v.items()} for k, v in data.items() if isinstance(v, dict)}
        return cls(pairs)

    def terms(self, src: str, dst: str, text: str) -> dict[str, str]:
        key = f"{src}-{dst}".lower()
        if key not in self._rx:
            self._rx[key] = [
                (re.compile(rf"(?<!\w){re.escape(a)}(?!\w)", re.IGNORECASE), a, b)
                for a, b in self.pairs.get(key, {}).items()
            ]
        return {a: b for rx, a, b in self._rx[key] if rx.search(text)}
