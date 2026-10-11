"""Window flags of the subtitle windows on Windows and macOS (DL-95).

Both systems can leave a window out of screen sharing and screenshots, which Linux cannot (DESIGN §7):
- Windows 10 2004+: ``SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`` — the window is simply not in the
  picture; older Windows: ``WDA_MONITOR`` (shown black instead of the text);
- macOS: ``NSWindow.sharingType = none``; the windows also join every Space and stay over full-screen
  video (``canJoinAllSpaces | fullScreenAuxiliary``). Since macOS 15 some capture apps ignore the sharing
  type, so the share-mode hotkey stays useful there.

Applied after the window is shown, and again whenever Qt recreates the native window (a flag change).
"""

from __future__ import annotations

import ctypes
import sys
from typing import Any

WDA_MONITOR = 0x01
WDA_EXCLUDEFROMCAPTURE = 0x11


def prepare(win_id: int, exclude: bool = True) -> bool:
    """Returns True when the window is left out of screen capture."""
    try:
        if sys.platform == "win32":
            return _windows(win_id, exclude)
        if sys.platform == "darwin":
            return _macos(win_id, exclude)
    except Exception:  # a missing API must never stop the subtitles
        return False
    return False


def _windows(hwnd: int, exclude: bool) -> bool:
    user32: Any = ctypes.WinDLL("user32", use_last_error=True)  # type: ignore[attr-defined,unused-ignore]
    user32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    if not exclude:
        return bool(user32.SetWindowDisplayAffinity(ctypes.c_void_p(hwnd), 0)) and False
    if user32.SetWindowDisplayAffinity(ctypes.c_void_p(hwnd), WDA_EXCLUDEFROMCAPTURE):
        return True
    return bool(user32.SetWindowDisplayAffinity(ctypes.c_void_p(hwnd), WDA_MONITOR))


def _macos(view: int, exclude: bool) -> bool:
    objc: Any = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    send = objc.objc_msgSend

    def call(obj: int, sel: str, *args: Any, restype: Any = ctypes.c_void_p, argtypes: list[Any] | None = None) -> Any:
        send.restype = restype
        send.argtypes = [ctypes.c_void_p, ctypes.c_void_p, *(argtypes or [])]
        return send(ctypes.c_void_p(obj), ctypes.c_void_p(objc.sel_registerName(sel.encode())), *args)

    window = call(view, "window")  # Qt's winId on macOS is the NSView
    if not window:
        return False
    call(window, "setSharingType:", ctypes.c_ulong(0 if exclude else 1), restype=None, argtypes=[ctypes.c_ulong])
    behaviour = (1 << 0) | (1 << 8) | (1 << 4)  # canJoinAllSpaces | fullScreenAuxiliary | stationary
    call(window, "setCollectionBehavior:", ctypes.c_ulong(behaviour), restype=None, argtypes=[ctypes.c_ulong])
    call(window, "setLevel:", ctypes.c_long(25), restype=None, argtypes=[ctypes.c_long])  # status-bar level
    call(window, "setHidesOnDeactivate:", ctypes.c_bool(False), restype=None, argtypes=[ctypes.c_bool])
    return exclude


def hide_from_dock() -> None:
    """macOS: the overlay and the tray are helper processes of the app — no Dock icon or menu of their own
    (``NSApplicationActivationPolicyAccessory``). Call after the QApplication exists."""
    if sys.platform != "darwin":
        return
    try:
        objc: Any = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        send = objc.objc_msgSend
        send.restype = ctypes.c_void_p
        send.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        app = send(objc.objc_getClass(b"NSApplication"), objc.sel_registerName(b"sharedApplication"))
        send.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
        send(app, objc.sel_registerName(b"setActivationPolicy:"), ctypes.c_long(1))
    except Exception:
        return
