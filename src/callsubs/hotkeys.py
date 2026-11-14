"""Global hotkeys (OVERLAY §5, ADR-7, DL-11).

1. XDG Desktop Portal ``org.freedesktop.portal.GlobalShortcuts`` via dbus-fast (KDE, Hyprland,
   newer GNOME): CreateSession → BindShortcuts → ``Activated`` signal; the user confirms the
   bindings in a system dialog on first run.
2. X11 session without the portal: ``XGrabKey`` on the root window (python-xlib, own thread).
3. Windows (DL-95): ``RegisterHotKey`` in its own thread with a message loop.
4. macOS (DL-95): Carbon ``RegisterEventHotKey`` (no Accessibility permission needed). It needs the
   application's event loop, which the core has not, so the overlay process (a Qt app) registers the
   keys it gets in ``hello`` and sends ``{"t": "hotkey", "action": …}`` back.
5. Otherwise: nothing here; ``callsubs doctor`` prints ``callsubs ctl …`` commands to bind.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import secrets
import select
import sys
import threading
from collections.abc import Callable
from typing import Any

from callsubs import logs
from callsubs.config import HotkeysConfig

log = logs.get("hotkeys")

ACTIONS = ("toggle_incoming", "toggle_outgoing", "share_mode", "pause", "quit", "hide_all", "scope", "assist",
           "move", "chat")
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
    "chat": "CallSubs: conversation panel on/off",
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
    "chat": "callsubs ctl chat",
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
        self._win: _WinHotkeys | None = None
        self._bus: Any = None

    def bindings(self) -> dict[str, str]:
        return {a: getattr(self.cfg, a) for a in ACTIONS}

    async def start(self) -> str:
        self._loop = asyncio.get_running_loop()
        if sys.platform == "win32":
            try:
                self._win = _WinHotkeys(self.bindings(), self._fire)
                for a in self._win.start():
                    log.warning("hotkey already taken by another program", action=a, accel=getattr(self.cfg, a))
                self.method = "windows"
            except Exception as e:
                log.warning("RegisterHotKey failed", error=str(e))
            return self.method
        if sys.platform == "darwin":
            self.method = "overlay"  # registered by the overlay process (see the module docstring)
            return self.method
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
        if self._win is not None:
            self._win.stop()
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


# ---------------------------------------------------------------- Windows


_WIN_NAMED = {"space": 0x20, "tab": 0x09, "return": 0x0D, "enter": 0x0D, "escape": 0x1B, "home": 0x24,
              "end": 0x23, "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28, "insert": 0x2D, "delete": 0x2E,
              "page_up": 0x21, "page_down": 0x22, "minus": 0xBD, "equal": 0xBB, "comma": 0xBC, "period": 0xBE,
              "slash": 0xBF, "semicolon": 0xBA, "apostrophe": 0xDE, "bracketleft": 0xDB, "bracketright": 0xDD,
              "backslash": 0xDC, "grave": 0xC0}
_WIN_MODS = {"alt": 0x1, "ctrl": 0x2, "shift": 0x4, "super": 0x8}


def win_vk(key: str) -> int | None:
    """A Windows virtual-key code for an accelerator key (``s``, ``1``, ``F5``, ``space`` …)."""
    k = key.strip()
    if len(k) == 1 and k.isalnum():
        return ord(k.upper())
    low = k.lower()
    if low.startswith("f") and low[1:].isdigit() and 1 <= int(low[1:]) <= 24:
        return 0x6F + int(low[1:])
    return _WIN_NAMED.get(low)


class _WinHotkeys:
    def __init__(self, bindings: dict[str, str], fire: Callable[[str], None]) -> None:
        self.fire = fire
        self.keys: list[tuple[int, int, str]] = []  # (modifiers, vk, action)
        for action, accel in bindings.items():
            mods, key = parse_accel(accel)
            vk = win_vk(key)
            if vk is None:
                log.warning("hotkey key not supported on Windows", action=action, accel=accel)
                continue
            m = 0x4000  # MOD_NOREPEAT
            for x in mods:
                m |= _WIN_MODS.get(x, 0)
            self.keys.append((m, vk, action))
        self._tid = 0
        self._failed: list[str] = []
        self._ready = threading.Event()
        self.thread = threading.Thread(target=self._run, name="hotkeys-win", daemon=True)

    def start(self) -> list[str]:
        self.thread.start()
        self._ready.wait(2)
        return self._failed

    def _run(self) -> None:
        import ctypes
        from ctypes import wintypes

        user32: Any = ctypes.WinDLL("user32", use_last_error=True)  # type: ignore[attr-defined,unused-ignore]
        k32: Any = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined,unused-ignore]
        self._tid = int(k32.GetCurrentThreadId())
        for i, (mods, vk, action) in enumerate(self.keys, start=1):  # registered by the thread that reads them
            if not user32.RegisterHotKey(None, i, mods, vk):
                self._failed.append(action)
        self._ready.set()
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == 0x0312 and 1 <= msg.wParam <= len(self.keys):  # WM_HOTKEY
                self.fire(self.keys[msg.wParam - 1][2])
        for i in range(1, len(self.keys) + 1):
            user32.UnregisterHotKey(None, i)

    def stop(self) -> None:
        if self._tid:
            import ctypes

            user32: Any = ctypes.WinDLL("user32")  # type: ignore[attr-defined,unused-ignore]
            user32.PostThreadMessageW(self._tid, 0x0012, 0, 0)  # WM_QUIT


# ---------------------------------------------------------------- macOS (in the overlay process)


_MAC_KEYS = {**dict(zip("asdfhgzxcv", (0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09), strict=True)),
             "b": 0x0B, "q": 0x0C, "w": 0x0D, "e": 0x0E, "r": 0x0F, "y": 0x10, "t": 0x11, "1": 0x12, "2": 0x13,
             "3": 0x14, "4": 0x15, "6": 0x16, "5": 0x17, "equal": 0x18, "9": 0x19, "7": 0x1A, "minus": 0x1B,
             "8": 0x1C, "0": 0x1D, "bracketright": 0x1E, "o": 0x1F, "u": 0x20, "bracketleft": 0x21, "i": 0x22,
             "p": 0x23, "l": 0x25, "j": 0x26, "apostrophe": 0x27, "k": 0x28, "semicolon": 0x29,
             "backslash": 0x2A, "comma": 0x2B, "slash": 0x2C, "n": 0x2D, "m": 0x2E, "period": 0x2F,
             "space": 0x31, "grave": 0x32, "f1": 0x7A, "f2": 0x78, "f3": 0x63, "f4": 0x76, "f5": 0x60,
             "f6": 0x61, "f7": 0x62, "f8": 0x64, "f9": 0x65, "f10": 0x6D, "f11": 0x67, "f12": 0x6F}
_MAC_MODS = {"super": 0x100, "shift": 0x200, "alt": 0x800, "ctrl": 0x1000}  # cmdKey, shiftKey, optionKey, controlKey


def mac_keycode(key: str) -> int | None:
    return _MAC_KEYS.get(key.strip().lower())


class MacHotkeys:
    """Carbon hot keys; must be created in a process whose main thread runs the Cocoa event loop (Qt)."""

    def __init__(self, bindings: dict[str, str], fire: Callable[[str], None]) -> None:
        import ctypes

        c = ctypes
        self.c = c
        self.fire = fire
        self.carbon: Any = c.cdll.LoadLibrary("/System/Library/Frameworks/Carbon.framework/Carbon")

        class HotKeyID(c.Structure):
            _fields_ = (("signature", c.c_uint32), ("id", c.c_uint32))

        class TypeSpec(c.Structure):
            _fields_ = (("eventClass", c.c_uint32), ("eventKind", c.c_uint32))

        self.HotKeyID = HotKeyID
        self.actions: dict[int, str] = {}
        self.refs: list[Any] = []
        self.failed: list[str] = []
        cb_type = c.CFUNCTYPE(c.c_int32, c.c_void_p, c.c_void_p, c.c_void_p)
        target = self.carbon.GetApplicationEventTarget
        target.restype = c.c_void_p
        self.carbon.GetEventParameter.argtypes = [c.c_void_p, c.c_uint32, c.c_uint32, c.c_void_p, c.c_ulong,
                                                  c.c_void_p, c.c_void_p]
        self.carbon.InstallEventHandler.argtypes = [c.c_void_p, c.c_void_p, c.c_ulong, c.c_void_p, c.c_void_p,
                                                    c.c_void_p]
        self.carbon.RegisterEventHotKey.argtypes = [c.c_uint32, c.c_uint32, HotKeyID, c.c_void_p, c.c_uint32,
                                                    c.c_void_p]

        def code(s: str) -> int:
            return int.from_bytes(s.encode(), "big")

        def on_event(_call: Any, event: Any, _data: Any) -> int:
            hk = HotKeyID()
            self.carbon.GetEventParameter(event, code("----"), code("hkid"), None, c.sizeof(hk), None, c.byref(hk))
            action = self.actions.get(int(hk.id))
            if action:
                self.fire(action)
            return 0

        self._cb = cb_type(on_event)  # kept alive: Carbon holds only the pointer
        spec = TypeSpec(code("keyb"), 5)  # kEventClassKeyboard, kEventHotKeyPressed
        handler = c.c_void_p()
        self.carbon.InstallEventHandler(target(), self._cb, 1, c.byref(spec), None, c.byref(handler))
        self.handler = handler
        for i, (action, accel) in enumerate(bindings.items(), start=1):
            mods, key = parse_accel(accel)
            kc = mac_keycode(key)
            if kc is None:
                self.failed.append(action)
                continue
            m = 0
            for x in mods:
                m |= _MAC_MODS.get(x, 0)
            ref = c.c_void_p()
            if self.carbon.RegisterEventHotKey(kc, m, HotKeyID(code("CSub"), i), target(), 0, c.byref(ref)):
                self.failed.append(action)
                continue
            self.actions[i] = action
            self.refs.append(ref)

    def close(self) -> None:
        for ref in self.refs:
            with contextlib.suppress(Exception):
                self.carbon.UnregisterEventHotKey(ref)
        self.refs.clear()
        if self.handler:  # before the callback object is freed
            with contextlib.suppress(Exception):
                self.carbon.RemoveEventHandler(self.handler)
            self.handler = self.c.c_void_p()
