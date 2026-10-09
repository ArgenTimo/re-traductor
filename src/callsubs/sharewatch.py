"""Automatic screen-sharing detection (``[share_mode] auto_detect``).

Call apps and browsers show an indicator window while the screen is shared (Chrome:
"meet.google.com is sharing your screen.", Firefox: "Sharing Indicator", Zoom: its share
toolbar). The watcher polls X11 window titles once a second; on Wayland it also looks for a
PipeWire screencast node. When sharing starts it applies the share preset (or hide-all); when
it stops it restores — only if it was the watcher that switched it on.

Window titles are private: nothing but the fact of a match is kept or logged.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from collections.abc import Callable, Iterable

from callsubs import logs

log = logs.get("sharewatch")

DEFAULT_PATTERNS: tuple[str, ...] = (
    r"is sharing (your screen|your entire screen|a window|this tab|an application)",  # Chromium family (EN)
    r"(показывает|демонстрирует|транслирует|открыт доступ к)\s+(ваш\w*\s+|весь\s+)?(экран|окно|вкладк)",  # RU UI
    r"sharing indicator|индикатор (совместного|общего) доступа",  # Firefox
    r"^zoom_share|^as_toolbar$|screen share toolbar|zoom share",  # Zoom
    r"you are (screen )?sharing|you're presenting|вы (показываете|демонстрируете) (свой )?экран",
)


def compile_patterns(extra: Iterable[str] = ()) -> list[re.Pattern[str]]:
    return [re.compile(p, re.IGNORECASE) for p in (*DEFAULT_PATTERNS, *extra)]


def x11_titles() -> list[str]:
    """Titles of managed top-level windows (empty if there is no X display)."""
    if not os.environ.get("DISPLAY"):
        return []
    from Xlib import X, display

    d = display.Display()
    try:
        root = d.screen().root
        prop = root.get_full_property(d.intern_atom("_NET_CLIENT_LIST"), X.AnyPropertyType)
        name, utf8 = d.intern_atom("_NET_WM_NAME"), d.intern_atom("UTF8_STRING")
        out: list[str] = []
        for wid in prop.value if prop else []:
            try:
                w = d.create_resource_object("window", wid)
                p = w.get_full_property(name, utf8)
                title = p.value.decode(errors="replace") if p else (w.get_wm_name() or "")
                out.append(str(title))
            except Exception:  # window vanished between listing and reading
                continue
        return out
    finally:
        d.close()


def pipewire_screencast() -> bool:
    """Wayland: a portal/compositor screencast stream exists in the PipeWire graph."""
    exe = shutil.which("pw-dump")
    if exe is None:
        return False
    import subprocess

    try:
        raw = subprocess.run([exe], capture_output=True, text=True, timeout=5).stdout
        objs = json.loads(raw or "[]")
    except (OSError, subprocess.SubprocessError, ValueError):
        return False
    for o in objs if isinstance(objs, list) else []:
        props = (o.get("info") or {}).get("props") or {}
        if str(props.get("media.class", "")).startswith("Video/Source"):
            name = f"{props.get('node.name', '')} {props.get('media.name', '')}".lower()
            if any(k in name for k in ("screencast", "screen-cast", "gnome-shell", "xdg-desktop-portal")):
                return True
    return False


def detect(patterns: list[re.Pattern[str]], titles: list[str], wayland_cast: bool = False) -> bool:
    return wayland_cast or any(p.search(t) for t in titles for p in patterns)


class ShareWatcher:
    def __init__(self, on_change: Callable[[bool], None], extra_patterns: Iterable[str] = (),
                 interval: float = 1.0) -> None:
        self.on_change = on_change
        self.patterns = compile_patterns(extra_patterns)
        self.interval = interval
        self.sharing = False
        self._off_count = 0
        self._wayland = os.environ.get("XDG_SESSION_TYPE") == "wayland"
        self._tick = 0

    def _poll(self) -> bool:
        cast = False
        if self._wayland and self._tick % 3 == 0:
            cast = pipewire_screencast()
        self._tick += 1
        return detect(self.patterns, x11_titles(), cast)

    async def run(self) -> None:
        while True:
            try:
                now = await asyncio.to_thread(self._poll)
            except Exception as e:
                # fail closed: a failed poll never ends a detected share (that would reveal the
                # overlays mid-presentation); it just keeps the current state
                log.warning("share detection failed", error=str(e))
                await asyncio.sleep(self.interval)
                continue
            if now and not self.sharing:
                self.sharing = True
                self._off_count = 0
                log.info("screen sharing detected")
                self.on_change(True)
            elif not now and self.sharing:
                self._off_count += 1
                if self._off_count >= 2:  # indicator windows can blink while being re-created
                    self.sharing = False
                    log.info("screen sharing ended")
                    self.on_change(False)
            else:
                self._off_count = 0
            await asyncio.sleep(self.interval)
