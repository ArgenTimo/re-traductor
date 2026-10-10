"""Top-level X11 windows (for the broadcast source and the panel's window picker), python-xlib only."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class WinInfo:
    wid: int
    wm_class: str
    title: str
    width: int
    height: int


OWN = re.compile(r"^(callsubs-|CallSubs)")


def list_windows() -> list[WinInfo]:
    """Managed windows from _NET_CLIENT_LIST (our own overlays and panel excluded)."""
    if not os.environ.get("DISPLAY"):
        return []
    from Xlib import X, display

    d = display.Display()
    out: list[WinInfo] = []
    try:
        root = d.screen().root
        prop = root.get_full_property(d.intern_atom("_NET_CLIENT_LIST"), X.AnyPropertyType)
        name, utf8 = d.intern_atom("_NET_WM_NAME"), d.intern_atom("UTF8_STRING")
        for wid in prop.value if prop else []:
            try:
                w = d.create_resource_object("window", wid)
                p = w.get_full_property(name, utf8)
                title = p.value.decode(errors="replace") if p else str(w.get_wm_name() or "")
                cls = w.get_wm_class()
                g = w.get_geometry()
            except Exception:  # vanished meanwhile
                continue
            if OWN.match(title):
                continue
            out.append(WinInfo(int(wid), (cls[1] if cls else "") or "", title, int(g.width), int(g.height)))
    finally:
        d.close()
    return out


def pick(windows: list[WinInfo], wm_class: str, title: str) -> WinInfo | None:
    """The largest window of that class whose title contains ``title`` (case-insensitive)."""
    c, t = wm_class.lower(), title.lower()
    cands = [w for w in windows if (not c or w.wm_class.lower() == c) and (not t or t in w.title.lower())]
    return max(cands, key=lambda w: w.width * w.height, default=None) if (c or t) else None


def resolve_source(windows: list[WinInfo], window_id: int, wm_class: str, title: str) -> WinInfo | None:
    """The broadcast source. A window chosen in the panel (``window_id``) is used only while it exists
    and still has that class: never another window instead — that could put private content (mail,
    another tab) into the share. Without an id: the class/title match, once, when the broadcast starts."""
    if window_id:
        return next((w for w in windows if w.wid == window_id
                     and (not wm_class or w.wm_class.lower() == wm_class.lower())), None)
    return pick(windows, wm_class, title)
