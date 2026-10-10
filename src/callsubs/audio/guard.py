"""Routing guard (DL-55): a tiny detached process started with an audio interception.

If the core dies without restoring (crash, kill -9, OOM), my sound would stay routed into a
virtual sink — silence. The guard polls the core's pid and the routing state file; when the core
is gone and the state file is still there, it restores the routing and exits. A normal exit
removes the state file first, then the guard just leaves.

    python -m callsubs.audio.guard --pid <core pid> --state <routing.json>
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from pathlib import Path


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--interval", type=float, default=0.5)
    a = ap.parse_args(argv)
    while a.state.exists():
        if not alive(a.pid):
            from callsubs.audio.routing import restore_stale

            asyncio.run(restore_stale(a.state))
            return 0
        time.sleep(a.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
