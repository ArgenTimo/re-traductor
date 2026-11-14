"""Where CallSubs keeps its files (TECH_DECISIONS ADR-8).

Linux: the XDG directories. Windows: %APPDATA%\\CallSubs (settings) and %LOCALAPPDATA%\\CallSubs (models,
sessions, state, sockets). macOS: ~/Library/Application Support/CallSubs, sockets in the per-user $TMPDIR.
An XDG_* variable, when set, wins on every system (the tests and portable setups use it).
"""

from __future__ import annotations

import contextlib
import os
import stat
import sys
from pathlib import Path

# flags for private files: never follow a planted symlink (POSIX), never translate line ends (Windows opens
# descriptors in text mode by default, which would corrupt WAV files)
SAFE_OPEN = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)


def _native(kind: str) -> Path | None:
    """The system's own place for ``kind`` (config, data, state) off Linux; None on Linux."""
    if sys.platform == "win32":
        roaming = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(roaming if kind == "config" else local)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support"
    return None


def _app(var: str, default: str, kind: str) -> Path:
    value = os.environ.get(var)
    if value:
        return Path(value) / "callsubs"
    native = _native(kind)
    if native is not None:
        return native / "CallSubs" / "state" if kind == "state" else native / "CallSubs"
    return Path.home() / default / "callsubs"


def config_dir() -> Path:
    return _app("XDG_CONFIG_HOME", ".config", "config")


def config_file() -> Path:
    return config_dir() / "config.toml"


def glossary_file() -> Path:
    return config_dir() / "glossary.toml"


def data_dir() -> Path:
    return _app("XDG_DATA_HOME", ".local/share", "data")


def models_dir() -> Path:
    return data_dir() / "models"


def bin_dir() -> Path:
    return data_dir() / "bin"


def transcripts_dir() -> Path:
    return data_dir() / "transcripts"


def state_dir() -> Path:
    return _app("XDG_STATE_HOME", ".local/state", "state")


def runtime_dir() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR")
    if base:
        return Path(base) / "callsubs"
    if sys.platform == "win32":
        return data_dir() / "run"  # %LOCALAPPDATA%\\CallSubs\\run: the user's own, ACL-protected
    if sys.platform == "darwin":
        return Path(os.environ.get("TMPDIR") or f"/tmp/callsubs-{os.getuid()}") / "callsubs"
    return Path(f"/tmp/callsubs-{os.getuid()}") / "callsubs"


def ensure_runtime_dir() -> Path:
    """Create the socket directory 0700 and refuse one we do not exclusively own.

    Without XDG_RUNTIME_DIR the fallback lives in /tmp under a predictable name, so another
    local user could pre-create it or plant a symlink there.
    """
    d = runtime_dir()
    if sys.platform == "win32":  # no POSIX modes: the per-user profile's ACL protects it
        d.mkdir(parents=True, exist_ok=True)
        return d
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


def chat_socket(role: str = "me") -> Path:
    """The conversation panel's socket; ``their``: the other side's copy in their language (DL-99)."""
    return runtime_dir() / ("chat.sock" if role == "me" else f"chat-{role}.sock")


def control_socket() -> Path:
    return runtime_dir() / "control.sock"
