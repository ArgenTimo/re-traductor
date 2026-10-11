"""What the tests can expect from the system they run on (DL-97: the suite also runs on Windows and macOS)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

WINDOWS = sys.platform == "win32"
posix_only = pytest.mark.skipif(WINDOWS, reason="POSIX permissions, symlinks or unix sockets")
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PipeWire / X11 only")


def mode_ok(path: str | Path, want: int) -> bool:
    """The file mode is ``want`` — on Windows there are no such modes (the profile's ACL protects files)."""
    return WINDOWS or (os.stat(path).st_mode & 0o777) == want
