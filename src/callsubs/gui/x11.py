"""X11 window hints for the control panel (taskbar / dock visibility)."""

from __future__ import annotations

import contextlib


def set_skip_taskbar(wid: int, skip: bool) -> None:
    """_NET_WM_STATE_SKIP_TASKBAR / SKIP_PAGER on a mapped window (the Ubuntu dock honours it)."""
    with contextlib.suppress(Exception):
        from Xlib import X, display
        from Xlib.protocol import event

        d = display.Display()
        root = d.screen().root
        w = d.create_resource_object("window", wid)
        state = d.intern_atom("_NET_WM_STATE")
        for name in ("_NET_WM_STATE_SKIP_TASKBAR", "_NET_WM_STATE_SKIP_PAGER"):
            ev = event.ClientMessage(window=w, client_type=state,
                                     data=(32, [1 if skip else 0, d.intern_atom(name), 0, 1, 0]))
            root.send_event(ev, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
        d.flush()
        d.close()
