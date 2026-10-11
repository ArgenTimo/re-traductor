"""Test phrases in languages other than English live in ``tests/data/<module>.json`` (the code — tests
included — is English only, DL-86). ``texts("test_questions")["why_lake"]``."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

DATA = Path(__file__).with_name("data")


@functools.cache
def texts(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
    return loaded
