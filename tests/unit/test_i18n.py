"""Interface languages (DL-79): every locale complete and safe to format."""

from __future__ import annotations

import json
import re

import pytest

from callsubs import i18n
from callsubs.config import Config

REF = json.loads((i18n.LOCALES / "ru.json").read_text(encoding="utf-8"))
PH = re.compile(r"\{[^{}]*\}")


@pytest.mark.parametrize("code", sorted(i18n.CODES - {"en"}))
def test_locale_is_complete_and_keeps_placeholders(code: str) -> None:
    data = json.loads((i18n.LOCALES / f"{code}.json").read_text(encoding="utf-8"))
    assert set(data) == set(REF), f"{code}: missing {sorted(set(REF) - set(data))[:5]}"
    for key, value in data.items():
        assert value.strip(), f"{code}: empty {key!r}"
        assert sorted(PH.findall(key)) == sorted(PH.findall(value)), f"{code}: placeholders of {key!r}"
        names = {p.strip("{}").split(":")[0] for p in PH.findall(key)}
        value.format(**{n: 1 for n in names})  # formats without errors


def test_24_languages_with_belarusian_ukrainian_polish_russian() -> None:
    assert len(i18n.LANGUAGES) == 24
    assert {"ru", "uk", "be", "pl", "en", "zh", "hi", "es", "ar"} <= i18n.CODES
    assert {lang.code for lang in i18n.LANGUAGES if lang.rtl} == {"ar", "ur", "fa"}


def test_translator_and_choice_of_language() -> None:
    assert i18n.Tr("be")("Subtitles") != "Subtitles" and i18n.Tr("en")("Subtitles") == "Subtitles"
    assert i18n.Tr("xx").lang == "en"
    assert i18n.ui_lang("auto", "uk") == "uk" and i18n.ui_lang("auto", "pt-BR") == "pt"
    assert i18n.ui_lang("auto", "sw") == "en" and i18n.ui_lang("pl", "ru") == "pl"
    assert Config(ui={"language": "BE"}).ui.language == "be"  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Config(ui={"language": "xx"})  # type: ignore[arg-type]


def test_startup_notice_in_the_interface_language() -> None:
    from callsubs.startup import Startup

    shown: list[str | None] = []
    st = Startup(shown.append, mine="ru", ui_language="be")
    st.begin("asr")
    assert shown[-1] is not None and "Speech recognition" not in shown[-1]
    assert Startup(None, mine="sw").steps["asr"].label == "Speech recognition: loading the model"


def test_every_panel_string_is_translated() -> None:
    import ast
    from pathlib import Path

    pkg = Path(i18n.__file__).parent
    src = "".join(pkg.joinpath(f).read_text()
                  for f in ("gui/panel.py", "gui/calibration_page.py", "gui/providers_page.py", "chat/window.py"))
    used: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        a = node.args
        if name in ("t", "tr_", "_hint") and a and isinstance(a[0], ast.Constant) and isinstance(a[0].value, str):
            used.add(a[0].value)
        if name == "check" and len(a) >= 2 and isinstance(a[1], ast.Constant):
            used.add(str(a[1].value))
    missing = sorted(u for u in used if u and u not in REF and not u.isdigit())
    assert not missing, missing[:10]
