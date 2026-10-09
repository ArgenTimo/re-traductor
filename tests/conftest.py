from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def isolated_xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Every test gets its own XDG dirs so nothing touches the user's config, models or sockets."""
    for var in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR"):
        d = tmp_path / var.lower()
        d.mkdir()
        monkeypatch.setenv(var, str(d))
    for key in list(__import__("os").environ):
        if key.startswith("CALLSUBS_"):
            monkeypatch.delenv(key)
    yield tmp_path


@pytest.fixture
def real_models_dir() -> Path:
    """Models downloaded by the user (for @pytest.mark.models tests)."""
    return Path.home() / ".local/share/callsubs/models"
