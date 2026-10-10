"""Global hotkeys (OVERLAY §5, ADR-7, DL-11).

1. XDG Desktop Portal ``org.freedesktop.portal.GlobalShortcuts`` via dbus-fast (KDE, Hyprland,
   newer GNOME): CreateSession → BindShortcuts → ``Activated`` signal; the user confirms the
   bindings in a system dialog on first run.
2. X11 session without the portal: ``XGrabKey`` on the root window (python-xlib, own thread).
3. Otherwise: nothing here; ``callsubs doctor`` prints ``callsubs ctl …`` commands to bind.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import secrets
import select
import threading
from collections.abc import Callable
from typing import Any

from callsubs import logs
from callsubs.config import HotkeysConfig

log = logs.get("hotkeys")

ACTIONS = ("toggle_incoming", "toggle_outgoing", "share_mode", "pause", "quit", "hide_all", "scope", "assist",
           "move")
DESCRIPTIONS = {
    "toggle_incoming": "CallSubs: show/hide incoming subtitles",
    "toggle_outgoing": "CallSubs: show/hide outgoing subtitles",
    "share_mode": "CallSubs: screen-sharing preset",
    "pause": "CallSubs: pause/resume",
    "quit": "CallSubs: quit",
    "hide_all": "CallSubs: hide/show everything (screen sharing, screenshots)",
    "scope": "CallSubs: next display mode (line … everything)",
    "assist": "CallSubs: reply suggestions on/off",
    "move": "CallSubs: move subtitles with the mouse on/off",
}
CTL_COMMANDS = {
    "toggle_incoming": "callsubs ctl toggle incoming",
    "toggle_outgoing": "callsubs ctl toggle outgoing",
    "share_mode": "callsubs ctl share-mode toggle",
    "pause": "callsubs ctl pause",
    "quit": "callsubs ctl quit",
    "hide_all": "callsubs ctl hide-all",
    "scope": "callsubs ctl scope next",
    "assist": "callsubs ctl assist",
    "move": "callsubs ctl move-mode",
}

OnAction = Callable[[str], None]


def parse_accel(accel: str) -> tuple[set[str], str]:
    """``"<Ctrl><Alt>s"`` → ({"ctrl", "alt"}, "s")."""
    mods: set[str] = set()
    rest = accel.strip()
    while rest.startswith("<"):
        end = rest.index(">")
        mods.add(rest[1:end].lower().replace("control", "ctrl").replace("primary", "ctrl").replace("meta", "super"))
        rest = rest[end + 1:]
    if not rest:
        raise ValueError(f"no key in accelerator {accel!r}")
    return mods, rest


def portal_trigger(accel: str) -> str:
    """XDG shortcuts spec trigger string: ``CTRL+ALT+s``."""
    mods, key = parse_accel(accel)
    order = [m for m in ("ctrl", "alt", "shift", "super") if m in mods]
    return "+".join([*(m.upper() for m in order), key])


class HotkeyManager:
    def __init__(self, cfg: HotkeysConfig, on_action: OnAction) -> None:
        self.cfg = cfg
        self.on_action = on_action
        self.method = "none"
        self._loop: asyncio.AbstractEventLoop | None = None
        self._x11: _X11Grabber | None = None
        self._bus: Any = None

    def bindings(self) -> dict[str, str]:
        return {a: getattr(self.cfg, a) for a in ACTIONS}

    async def start(self) -> str:
        self._loop = asyncio.get_running_loop()
        try:
            if await self._start_portal():
                self.method = "portal"
                return self.method
        except Exception as e:
            log.info("GlobalShortcuts portal unavailable", error=str(e))
        if os.environ.get("DISPLAY") and os.environ.get("XDG_SESSION_TYPE", "x11") != "wayland":
            try:
                self._x11 = _X11Grabber(self.bindings(), self._fire)
                failed = self._x11.start()
                for a in failed:
                    log.warning("hotkey already taken by another program", action=a, accel=getattr(self.cfg, a))
                self.method = "x11"
                return self.method
            except Exception as e:
                log.warning("XGrabKey failed", error=str(e))
        log.info("no global hotkeys; bind these commands in your desktop settings",
                 **{a: CTL_COMMANDS[a] for a in ACTIONS})
        return self.method

    def _fire(self, action: str) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self.on_action, action)

    async def stop(self) -> None:
        if self._x11 is not None:
            self._x11.stop()
        if self._bus is not None:
            with contextlib.suppress(Exception):
                self._bus.disconnect()

    # ------------------------------------------------------------------ portal

    async def _start_portal(self) -> bool:
        from dbus_fast import Message as DMessage
        from dbus_fast import MessageType, Variant
        from dbus_fast.aio import MessageBus

        bus = await MessageBus().connect()
        intro = await bus.introspect("org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop")
        if not any(i.name == "org.freedesktop.portal.GlobalShortcuts" for i in intro.interfaces):
            bus.disconnect()
            return False
        self._bus = bus
        sender = (bus.unique_name or "").lstrip(":").replace(".", "_")

        async def request(method: str, signature: str, body: list[Any]) -> dict[str, Any]:
            token = "callsubs_" + secrets.token_hex(4)
            path = f"/org/freedesktop/portal/desktop/request/{sender}/{token}"
            fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()

            def handler(msg: Any) -> bool:
                if msg.message_type == MessageType.SIGNAL and msg.path == path and msg.member == "Response":
                    code, results = msg.body
                    if not fut.done():
                        if code == 0:
                            fut.set_result(results)
                        else:
                            fut.set_exception(RuntimeError(f"{method} refused (code {code})"))
                return False

            bus.add_message_handler(handler)
            options = body[-1]
            options["handle_token"] = Variant("s", token)
            reply = await bus.call(DMessage(
                destination="org.freedesktop.portal.Desktop", path="/org/freedesktop/portal/desktop",
                interface="org.freedesktop.portal.GlobalShortcuts", member=method, signature=signature, body=body))
            if reply is None or reply.message_type == MessageType.ERROR:
                raise RuntimeError(f"{method} failed: {reply.body if reply else 'no reply'}")
            try:
                return await asyncio.wait_for(fut, 120)
            finally:
                bus.remove_message_handler(handler)

        res = await request("CreateSession", "a{sv}", [{"session_handle_token": Variant("s", "callsubs")}])
        session = res["session_handle"].value
        shortcuts = [
            [a, {"description": Variant("s", DESCRIPTIONS[a]),
                 "preferred_trigger": Variant("s", portal_trigger(getattr(self.cfg, a)))}]
            for a in ACTIONS
        ]
        await request("BindShortcuts", "oa(sa{sv})sa{sv}", [session, shortcuts, "", {}])

        def activated(msg: Any) -> bool:
            if msg.message_type == MessageType.SIGNAL and msg.member == "Activated" and msg.body \
                    and msg.body[0] == session:
                self.on_action(str(msg.body[1]))
            return False

        bus.add_message_handler(activated)
        await bus.call(DMessage(destination="org.freedesktop.DBus", path="/org/freedesktop/DBus",
                                interface="org.freedesktop.DBus", member="AddMatch", signature="s",
                                body=["type='signal',interface='org.freedesktop.portal.GlobalShortcuts',"
                                      "member='Activated'"]))
        return True


def x11_conflicts(bindings: dict[str, str]) -> list[str]:
    """Actions whose key combination another program already grabbed (X11 only)."""
    g = _X11Grabber(bindings, lambda a: None)
    try:
        return g.start(listen=False)
    finally:
        g.release()


class _X11Grabber:
    def __init__(self, bindings: dict[str, str], fire: Callable[[str], None]) -> None:
        from Xlib import XK, X, display

        self.X = X
        self.d = display.Display()
        self.d.set_error_handler(lambda *_a: None)  # BadAccess for taken keys is reported per action
        self.root = self.d.screen().root
        self.fire = fire
        self.map: dict[tuple[int, int], str] = {}
        self._stop = threading.Event()
        mod_bits = {"ctrl": X.ControlMask, "alt": X.Mod1Mask, "shift": X.ShiftMask, "super": X.Mod4Mask}
        for action, accel in bindings.items():
            mods, key = parse_accel(accel)
            sym = XK.string_to_keysym(key) or XK.string_to_keysym(key.lower())
            code = self.d.keysym_to_keycode(sym)
            if not code:
                continue
            mask = 0
            for m in mods:
                mask |= mod_bits.get(m, 0)
            self.map[(code, mask)] = action
        self.thread = threading.Thread(target=self._run, name="hotkeys-x11", daemon=True)

    def release(self) -> None:
        X = self.X
        with contextlib.suppress(Exception):
            for (code, _mask), _a in self.map.items():
                self.root.ungrab_key(code, X.AnyModifier)
            self.d.sync()
            self.d.close()

    def start(self, listen: bool = True) -> list[str]:
        X = self.X
        failed: list[str] = []
        ignored = (0, X.LockMask, X.Mod2Mask, X.LockMask | X.Mod2Mask)  # CapsLock / NumLock
        for (code, mask), action in self.map.items():
            errors: list[Any] = []

            def on_error(err: Any, *_a: Any, sink: list[Any] = errors) -> None:
                sink.append(err)

            for extra in ignored:
                self.root.grab_key(code, mask | extra, True, X.GrabModeAsync, X.GrabModeAsync, onerror=on_error)
            self.d.sync()
            if errors:
                failed.append(action)
        if listen:
            self.root.change_attributes(event_mask=X.KeyPressMask)
            self.thread.start()
        return failed

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        X = self.X
        relevant = X.ControlMask | X.Mod1Mask | X.ShiftMask | X.Mod4Mask
        fd = self.d.fileno()
        while not self._stop.is_set():
            r, _, _ = select.select([fd], [], [], 0.2)
            if not r and not self.d.pending_events():
                continue
            while self.d.pending_events():
                ev = self.d.next_event()
                if ev.type == X.KeyPress:
                    action = self.map.get((ev.detail, ev.state & relevant))
                    if action:
                        self.fire(action)
        with contextlib.suppress(Exception):
            for (code, _mask), _a in self.map.items():
                self.root.ungrab_key(code, X.AnyModifier)
            self.d.close()
