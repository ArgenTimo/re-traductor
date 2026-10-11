"""Interface languages (DL-79): English keys, one JSON file per language in ``callsubs/locales``.

No Qt here — the core (start-up notices), the overlay (hints) and the control panel share it. A
missing string falls back to English; ``{name}`` placeholders are kept in every translation.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path

from callsubs.langdata import native_name

LOCALES = Path(__file__).with_name("locales")


@dataclass(frozen=True, slots=True)
class UiLanguage:
    code: str
    native: str  # its own name, as shown in the language list (from the language data)
    english: str
    rtl: bool = False


# the 20 most spoken languages (Ethnologue, total speakers; Nigerian Pidgin and Yue left out for Korean
# and Italian — interface localisations are written in the standard languages), plus ru, uk, be, pl
LANGUAGES: tuple[UiLanguage, ...] = tuple(
    UiLanguage(code, native_name(code, english), english, rtl) for code, english, rtl in (
        ("en", "English", False),
        ("zh", "Chinese (Simplified)", False),
        ("hi", "Hindi", False),
        ("es", "Spanish", False),
        ("fr", "French", False),
        ("ar", "Arabic", True),
        ("bn", "Bengali", False),
        ("pt", "Portuguese", False),
        ("ru", "Russian", False),
        ("ur", "Urdu", True),
        ("id", "Indonesian", False),
        ("de", "German", False),
        ("ja", "Japanese", False),
        ("mr", "Marathi", False),
        ("te", "Telugu", False),
        ("tr", "Turkish", False),
        ("ta", "Tamil", False),
        ("vi", "Vietnamese", False),
        ("ko", "Korean", False),
        ("it", "Italian", False),
        ("fa", "Persian", True),
        ("uk", "Ukrainian", False),
        ("be", "Belarusian", False),
        ("pl", "Polish", False),
    ))
CODES = frozenset(lang.code for lang in LANGUAGES)


def language(code: str) -> UiLanguage:
    return next((lang for lang in LANGUAGES if lang.code == code), LANGUAGES[0])


@functools.cache
def strings(code: str) -> dict[str, str]:
    if code == "en" or code not in CODES:
        return {}
    try:
        data = json.loads((LOCALES / f"{code}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in data.items() if v}


class Tr:
    def __init__(self, lang: str = "en") -> None:
        self.lang = lang if lang in CODES else "en"
        self._s = strings(self.lang)

    @property
    def rtl(self) -> bool:
        return language(self.lang).rtl

    def __call__(self, text: str, **kw: object) -> str:
        out = self._s.get(text, text)
        if not kw:
            return out
        try:
            return out.format(**kw)
        except (KeyError, IndexError, ValueError):  # a broken translation must not break the interface
            return text.format(**kw)


def ui_lang(setting: str, mine: str) -> str:
    """``ui.language``: a code, or auto = my language if the interface has it, else English."""
    if setting in CODES:
        return setting
    base = (mine or "").split("-")[0].lower()
    return base if base in CODES else "en"
