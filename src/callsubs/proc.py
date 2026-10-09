"""Child process helpers: argv-only exec (no shell) and no orphans.

Children get ``PR_SET_PDEATHSIG(SIGTERM)``, so even if the core is SIGKILLed the kernel
terminates parec / pw-record / llama-server / claude / the overlay process.
"""

from __future__ import annotations

import asyncio
import ctypes
import ctypes.util
import os
import shutil
import signal
from typing import Any

_PR_SET_PDEATHSIG = 1
_libc: Any = None


def _set_pdeathsig() -> None:  # runs in the child between fork and exec
    global _libc
    try:
        if _libc is None:
            _libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        _libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
    except Exception:
        pass


async def spawn(argv: list[str], **kwargs: Any) -> asyncio.subprocess.Process:
    """``asyncio.create_subprocess_exec`` with the binary resolved via PATH and PDEATHSIG set."""
    exe = shutil.which(argv[0]) or argv[0]
    if os.name == "posix":
        kwargs.setdefault("preexec_fn", _set_pdeathsig)
    return await asyncio.create_subprocess_exec(exe, *argv[1:], **kwargs)


async def terminate(proc: asyncio.subprocess.Process | None, grace: float = 2.0) -> None:
    if proc is None or proc.returncode is not None:
        return
    try:
        proc.terminate()
        await asyncio.wait_for(proc.wait(), grace)
    except ProcessLookupError:
        return
    except TimeoutError:
        proc.kill()
        await proc.wait()
