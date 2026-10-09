"""XDG locations used by CallSubs (TECH_DECISIONS ADR-8)."""

from __future__ import annotations

import contextlib
import os
import stat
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


def ensure_runtime_dir() -> Path:
    """Create the socket directory 0700 and refuse one we do not exclusively own.

    Without XDG_RUNTIME_DIR the fallback lives in /tmp under a predictable name, so another
    local user could pre-create it or plant a symlink there.
    """
    d = runtime_dir()
    d.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with contextlib.suppress(FileExistsError):
        d.mkdir(mode=0o700)
    for p in (d.parent, d) if d.parent.name.startswith("callsubs-") else (d,):
        st = os.lstat(p)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise PermissionError(f"{p} is not a real directory")
        if st.st_uid != os.getuid():
            raise PermissionError(f"{p} is owned by uid {st.st_uid}, not by us")
        if st.st_mode & 0o077:
            raise PermissionError(f"{p} is accessible by other users (mode {oct(st.st_mode & 0o777)})")
    return d


def on_battery(supplies: Path = Path("/sys/class/power_supply")) -> bool:
    """True if the machine runs on battery (CPU/GPU are power-limited: everything gets slower)."""
    mains = [p for p in supplies.glob("*") if (p / "type").is_file() and (p / "type").read_text().strip() == "Mains"]
    return bool(mains) and all((p / "online").is_file() and (p / "online").read_text().strip() == "0" for p in mains)


def overlay_socket() -> Path:
    return runtime_dir() / "overlay.sock"


def control_socket() -> Path:
    return runtime_dir() / "control.sock"
