"""Control panel strings — kept as the Russian reference dictionary; the translator itself and all
interface languages live in ``callsubs.i18n`` / ``callsubs/locales`` (DL-79)."""

from __future__ import annotations

from callsubs.i18n import LANGUAGES, Tr, strings, ui_lang

__all__ = ["LANGUAGES", "RU", "Tr", "ui_lang"]

RU: dict[str, str] = strings("ru")
