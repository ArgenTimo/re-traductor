"""Child process helpers: argv-only exec (no shell) and no orphans.

Linux: children get ``PR_SET_PDEATHSIG(SIGTERM)``, so even if the core is SIGKILLed the kernel
terminates parec / pw-record / llama-server / claude / the overlay process. Windows: the core puts itself
in a job object that kills every process in it when the last handle closes (``kill_children_with_me``);
children inherit the job, start below normal priority when ``nice`` is asked and never open a console
window. macOS has neither: the core stops its children on exit; Python children also leave by themselves
when their parent is gone (``exit_with_parent``).

``module_argv`` starts one of CallSubs' own modules both from a Python install (``python -m …``) and from
the packaged app, where ``sys.executable`` is the app itself (``CallSubs --module …``, see
``packaging/entry.py``).
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import ctypes.util
import functools
import os
import shutil
import signal
import sys
import threading
import time
from typing import Any

if sys.platform == "win32":  # programs are never looked up in the current folder (planted nvidia-smi.exe …)
    os.environ.setdefault("NoDefaultCurrentDirectoryInExePath", "1")

_PR_SET_PDEATHSIG = 1
_libc: Any = None


def _child_setup(nice: int = 0) -> None:  # runs in the child between fork and exec
    _set_pdeathsig()
    if nice:
        with contextlib.suppress(OSError):
            os.nice(nice)


def _set_pdeathsig() -> None:
    global _libc
    try:
        if _libc is None:
            _libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        _libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
    except Exception:
        pass


def frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def module_argv(module: str, *args: str) -> list[str]:
    """argv that runs ``python -m <module> <args>`` — or the packaged app in module mode."""
    if frozen():
        return [sys.executable, "--module", module, *args]
    return [sys.executable, "-m", module, *args]


def no_console() -> dict[str, Any]:
    """Windows: a child of a windowless app must not open a console window of its own."""
    return {"creationflags": 0x08000000} if sys.platform == "win32" else {}


def popen_flags(nice: int = 0) -> dict[str, Any]:
    """Extra ``subprocess``/``asyncio`` keyword arguments for a child on this system."""
    if sys.platform == "win32":
        import subprocess

        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        if nice:
            flags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
        return {"creationflags": flags}
    if os.name == "posix":
        return {"preexec_fn": functools.partial(_child_setup, nice)}
    return {}


async def spawn(argv: list[str], nice: int = 0, **kwargs: Any) -> asyncio.subprocess.Process:
    """``asyncio.create_subprocess_exec`` with the binary resolved via PATH, no orphans and niceness."""
    exe = shutil.which(argv[0]) or argv[0]
    check_batch_args(exe, argv[1:])
    for k, v in popen_flags(nice).items():
        kwargs.setdefault(k, v)
    return await asyncio.create_subprocess_exec(exe, *argv[1:], **kwargs)


_BATCH_UNSAFE = set('"%^&|<>!\r\n')


def check_batch_args(exe: str, args: list[str]) -> None:
    """Windows runs ``.cmd`` / ``.bat`` through cmd.exe, which re-parses the arguments: a quote, ``%`` or
    ``&`` in one could run something else ("BatBadBut"). Such a launch is refused (DL-96)."""
    if exe.lower().endswith((".cmd", ".bat")) and any(_BATCH_UNSAFE & set(a) for a in args):
        raise RuntimeError(f"refusing to pass special characters to the batch file {exe}")


_job: Any = None


def kill_children_with_me() -> bool:
    """Windows: every process started from now on dies with this one (a kill-on-close job object)."""
    global _job
    if sys.platform != "win32" or _job is not None:
        return False
    try:
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined,unused-ignore]

        class BasicLimits(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class IoCounters(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [("Basic", BasicLimits), ("Io", IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        job = k32.CreateJobObjectW(None, None)
        info = ExtendedLimits()
        info.Basic.LimitFlags = 0x2000 | 0x800  # KILL_ON_JOB_CLOSE | BREAKAWAY_OK (the panel's own launches)
        k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))  # ExtendedLimitInformation
        if not k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):
            return False
        _job = job  # kept open for the life of the process
        return True
    except Exception:
        return False


def exit_with_parent(interval: float = 1.0) -> None:
    """For CallSubs' own child processes where the kernel does not do it (macOS, Windows without a job):
    exit as soon as the parent is gone."""
    if sys.platform == "linux":
        return
    parent = os.getppid()

    def watch() -> None:
        while True:
            time.sleep(interval)
            if not pid_alive(parent) or os.getppid() != parent:
                os._exit(0)

    threading.Thread(target=watch, name="exit-with-parent", daemon=True).start()


def pid_alive(pid: int) -> bool:
    """Is process ``pid`` still running? Never sends it anything (on Windows ``os.kill`` would end it)."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined,unused-ignore]
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ctypes.get_last_error() == 5  # access denied: it exists
        try:
            code = ctypes.c_ulong()
            k32.GetExitCodeProcess(h, ctypes.byref(code))
            return code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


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
