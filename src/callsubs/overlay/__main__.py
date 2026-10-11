"""Overlay process entry point: ``python -m callsubs.overlay [--backend auto|layershell|x11]``.

Backend choice (OVERLAY §2):
- Wayland with zwlr_layer_shell_v1 (wayland-info, or gtk4-layer-shell probe) → ``layershell``;
- Wayland without it (GNOME/Mutter) → ``x11`` through XWayland + a one-time warning;
- X11 → ``x11``.
``layershell`` needs ``LD_PRELOAD=libgtk4-layer-shell.so`` before GTK loads: the process
re-executes itself once with it set.
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

from callsubs import paths

LIB = "libgtk4-layer-shell.so"


def find_layer_shell_lib() -> str | None:
    try:
        out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            if LIB in line and "=>" in line:
                return line.split("=>", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    for pattern in ("/usr/lib*/libgtk4-layer-shell.so*", "/usr/lib/*-linux-gnu/libgtk4-layer-shell.so*",
                    "/usr/local/lib*/libgtk4-layer-shell.so*"):
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[0]
    return None


def compositor_has_layer_shell() -> bool | None:
    """True/False from wayland-info; None if unknown (tool missing)."""
    exe = shutil.which("wayland-info")
    if not exe:
        return None
    try:
        out = subprocess.run([exe], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return "zwlr_layer_shell_v1" in out


def gi_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("gi") is not None


def choose_backend(requested: str = "auto") -> tuple[str, str]:
    """(backend, reason)."""
    if not sys.platform.startswith("linux"):
        return "x11", f"{sys.platform}: Qt windows, left out of screen sharing"  # one Qt backend everywhere
    if requested in ("x11", "layershell"):
        return requested, "configured"
    session = os.environ.get("XDG_SESSION_TYPE", "")
    if session == "wayland" or (os.environ.get("WAYLAND_DISPLAY") and not os.environ.get("DISPLAY")):
        has = compositor_has_layer_shell()
        desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").lower()
        if has is None:
            has = "gnome" not in desktop
        if has and find_layer_shell_lib() and gi_available():
            return "layershell", "compositor supports wlr-layer-shell"
        if has:
            return "x11", "layer-shell supported but gtk4-layer-shell/PyGObject missing — using XWayland"
        return "x11", "compositor has no layer-shell (GNOME): XWayland window"
    return "x11", "X11 session"


def main() -> int:
    ap = argparse.ArgumentParser(prog="callsubs-overlay")
    ap.add_argument("--backend", default="auto", choices=["auto", "layershell", "x11"])
    ap.add_argument("--socket", type=Path, default=None)
    args = ap.parse_args()
    from callsubs.proc import exit_with_parent

    exit_with_parent()  # macOS has no parent-death signal
    sock = args.socket or paths.overlay_socket()
    backend, reason = choose_backend(args.backend)
    print(f"callsubs overlay: backend={backend} ({reason})", file=sys.stderr, flush=True)
    if backend == "layershell":
        lib = find_layer_shell_lib()
        if lib and LIB not in os.environ.get("LD_PRELOAD", ""):
            env = {**os.environ, "LD_PRELOAD": f"{lib} {os.environ.get('LD_PRELOAD', '')}".strip()}
            from callsubs.proc import module_argv

            argv = module_argv("callsubs.overlay", "--backend", "layershell", "--socket", str(sock))
            os.execve(argv[0], argv, env)
        from callsubs.overlay import layershell_gtk

        if not layershell_gtk.supported():
            print("gtk4-layer-shell reports the compositor is unsupported; falling back to x11", file=sys.stderr)
        else:
            return layershell_gtk.run(sock)
    if sys.platform.startswith("linux"):
        os.environ["QT_QPA_PLATFORM"] = os.environ.get("CALLSUBS_QT_PLATFORM", "xcb")
    elif os.environ.get("CALLSUBS_QT_PLATFORM"):
        os.environ["QT_QPA_PLATFORM"] = os.environ["CALLSUBS_QT_PLATFORM"]
    from callsubs.overlay import x11_qt

    return x11_qt.run(sock)


if __name__ == "__main__":
    raise SystemExit(main())
