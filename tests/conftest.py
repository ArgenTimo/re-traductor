from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def isolated_xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Iterator[Path]:
    """Every test gets its own XDG dirs so nothing touches the user's config, models or sockets."""
    real_runtime = os.environ.get("XDG_RUNTIME_DIR")
    real_data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local/share")
    if real_runtime:  # keep the real PipeWire / pulse sockets reachable for @pipewire tests
        monkeypatch.setenv("PIPEWIRE_RUNTIME_DIR", os.environ.get("PIPEWIRE_RUNTIME_DIR", real_runtime))
        if Path(real_runtime, "pulse/native").exists():
            monkeypatch.setenv("PULSE_SERVER", os.environ.get("PULSE_SERVER", f"unix:{real_runtime}/pulse/native"))
    for var in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR"):
        d = tmp_path / var.lower()
        d.mkdir()
        monkeypatch.setenv(var, str(d))
    if request.node.get_closest_marker("models"):  # real downloaded models live in the real data dir
        monkeypatch.setenv("XDG_DATA_HOME", real_data_home)
    for key in list(os.environ):
        if key.startswith("CALLSUBS_"):
            monkeypatch.delenv(key)
    yield tmp_path


@pytest.fixture
def real_models_dir() -> Path:
    """Models downloaded by the user (for @pytest.mark.models tests)."""
    return Path.home() / ".local/share/callsubs/models"
