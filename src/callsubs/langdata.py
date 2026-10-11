"""Language-specific data (question words, sample phrases, native language names …) lives in
``callsubs/data/language_data.json`` so that the code itself stays English; interface strings are in
``callsubs/locales`` (DL-79/86)."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

PATH = Path(__file__).with_name("data") / "language_data.json"


@functools.cache
def data() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(PATH.read_text(encoding="utf-8"))
    return loaded


def phrase(kind: str, lang: str, default: str = "") -> str:
    """A sample sentence of ``kind`` ("voice_sample", "dub_test" …) in ``lang``; English if missing."""
    table: dict[str, str] = data().get(kind, {})
    base = (lang or "").split("-")[0].lower()
    return table.get(base) or table.get("en") or default


def phrases(kind: str, lang: str) -> list[str]:
    table: dict[str, list[str]] = data().get(kind, {})
    return list(table.get((lang or "").split("-")[0].lower()) or table.get("en") or [])


def native_name(code: str, default: str = "") -> str:
    return str(data()["native_names"].get(code, default or code))


def fold(text: str) -> str:
    """Letters that recognisers spell either way (e.g. Russian yo / ye) folded to one form."""
    for a, b in data().get("letter_folding", {}).items():
        text = text.replace(a, b)
    return text
