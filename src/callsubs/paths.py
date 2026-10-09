"""XDG locations used by CallSubs (TECH_DECISIONS ADR-8)."""

from __future__ import annotations

import os
from pathlib import Path


def _xdg(var: str, default: str) -> Path:
    value = os.environ.get(var)
    return Path(value) if value else Path.home() / default


def config_dir() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config") / "callsubs"


def config_file() -> Path:
    return config_dir() / "config.toml"


def glossary_file() -> Path:
    return config_dir() / "glossary.toml"


def data_dir() -> Path:
    return _xdg("XDG_DATA_HOME", ".local/share") / "callsubs"


def models_dir() -> Path:
    return data_dir() / "models"


def bin_dir() -> Path:
    return data_dir() / "bin"


def transcripts_dir() -> Path:
    return data_dir() / "transcripts"


def state_dir() -> Path:
    return _xdg("XDG_STATE_HOME", ".local/state") / "callsubs"


def runtime_dir() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/callsubs-{os.getuid()}"
    return Path(base) / "callsubs"


def overlay_socket() -> Path:
    return runtime_dir() / "overlay.sock"


def control_socket() -> Path:
    return runtime_dir() / "control.sock"
