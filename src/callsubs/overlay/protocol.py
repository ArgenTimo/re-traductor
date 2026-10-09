"""Core ↔ overlay protocol (ARCHITECTURE §4), JSON Lines over a unix socket.

core → overlay::

    {"t":"hello","v":1,"lanes":{"incoming":{...style...},"outgoing":{...}},"font_family":"..."}
    {"t":"sub","lane":"incoming","id":42,"rev":7,"text":"...","src":"...","final":false,
     "unstable_from":18,"prev":"previous final or null","untranslated":false,"label":"EN ⟵ RU"}
    {"t":"clear","lane":"incoming"}
    {"t":"visibility","lane":"incoming","visible":false}
    {"t":"placement","lane":"incoming","monitor":"DP-2","anchor":"bottom","margin_pct":8}
    {"t":"style","lane":"outgoing","style":{...}}
    {"t":"status","state":"ok|degraded|error","msg":"..."}
    {"t":"quit"}

overlay → core::

    {"t":"ready","backend":"x11","monitors":[{"name":"DP-1","w":2560,"h":1440,"scale":1.0,"primary":true}]}
    {"t":"error","msg":"..."}

``prev`` and ``untranslated`` extend the v1 example in ARCHITECTURE §4 (documented there).
This module has no GUI imports: the overlay client runs a reader thread and hands decoded
messages to a callback that the backend marshals into its own main loop.
"""

from __future__ import annotations

import contextlib
import json
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

VERSION = 1
Message = dict[str, Any]


def encode(msg: Message) -> bytes:
    return (json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def decode(line: bytes | str) -> Message | None:
    try:
        obj = json.loads(line)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) and isinstance(obj.get("t"), str) else None


class OverlayClient:
    """Connects to the core's overlay socket with exponential reconnect (≤ 2 s)."""

    def __init__(self, path: Path, on_message: Callable[[Message], None],
                 on_connected: Callable[[], Message] | None = None) -> None:
        self.path = path
        self.on_message = on_message
        self.on_connected = on_connected
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, name="overlay-client", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            if self._sock is not None:
                with contextlib.suppress(OSError):
                    self._sock.shutdown(socket.SHUT_RDWR)

    def send(self, msg: Message) -> None:
        with self._lock:
            if self._sock is None:
                return
            with contextlib.suppress(OSError):
                self._sock.sendall(encode(msg))

    def _run(self) -> None:
        delay = 0.05
        while not self._stop.is_set():
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(str(self.path))
            except OSError:
                s.close()
                time.sleep(delay)
                delay = min(delay * 2, 2.0)
                continue
            delay = 0.05
            with self._lock:
                self._sock = s
            if self.on_connected is not None:
                self.send(self.on_connected())
            buf = b""
            try:
                while not self._stop.is_set():
                    chunk = s.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        msg = decode(line)
                        if msg is not None:
                            self.on_message(msg)
            except OSError:
                pass
            finally:
                with self._lock:
                    self._sock = None
                s.close()
            if not self._stop.is_set():
                self.on_message({"t": "disconnected"})
