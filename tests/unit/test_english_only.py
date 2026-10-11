"""The code is English only (DL-86): words of other languages live in callsubs/locales (interface),
callsubs/data and tests/data (language data). Symbols (… « » — →) are fine."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOREIGN = re.compile(r"[^\W\d_a-zA-Z]")  # a letter that is not plain Latin: Cyrillic, accented Latin, CJK, Arabic …
SKIP = {"locales", "data", "__pycache__", "fixtures"}


def test_no_other_languages_in_the_code() -> None:
    found = []
    for base in ("src", "tests", "scripts", "packaging"):
        for p in sorted((ROOT / base).rglob("*")):
            if p.is_dir() or SKIP & set(p.relative_to(ROOT).parts) or p.suffix not in (".py", ".sh", ".desktop", ""):
                continue
            try:
                lines = p.read_text(encoding="utf-8").splitlines()
            except (UnicodeDecodeError, OSError):
                continue
            found += [f"{p.relative_to(ROOT)}:{i}: {ln.strip()[:80]}" for i, ln in enumerate(lines, 1)
                      if FOREIGN.search(ln)]
    assert not found, "\n".join(found[:20])
