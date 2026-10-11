"""Overlay and control sockets (ARCHITECTURE §4; unix sockets, on Windows local TCP — ``localsock``), JSON Lines.

- ``OverlayServer`` — core is the server; on connect it sends ``hello`` and a state snapshot,
  then broadcasts updates; overlay replies ``ready`` (with monitors) / ``error``.
- ``ControlServer`` — ``{"cmd": "toggle", "lane": "incoming"}`` → ``{"ok": true, ...}``.
- ``control_request`` — tiny synchronous client used by ``callsubs ctl``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from callsubs import localsock, logs, paths
from callsubs.overlay.protocol import Message, decode, encode

log = logs.get("ipc")


class ControlError(RuntimeError):
    pass


def _prepare(path: Path) -> None:
    paths.ensure_runtime_dir()
    if localsock.alive(path):
        raise ControlError(f"another callsubs session is already running ({path})")
    path.unlink(missing_ok=True)  # a stale socket or endpoint file


class OverlayServer:
    def __init__(self, path: Path | None = None,
                 snapshot: Callable[[], list[Message]] | None = None,
                 on_message: Callable[[Message], None] | None = None) -> None:
        self.path = path or paths.overlay_socket()
        self.snapshot = snapshot or (lambda: [])
        self.on_message = on_message or (lambda m: None)
        self._clients: set[asyncio.StreamWriter] = set()
        self._server: localsock.Server | None = None

    @property
    def connected(self) -> int:
        return len(self._clients)

    async def start(self) -> None:
        _prepare(self.path)
        self._server = await localsock.serve(self._handle, self.path)

    async def close(self) -> None:
        for w in list(self._clients):
            with contextlib.suppress(Exception):
                w.write(encode({"t": "quit"}))
                await w.drain()
            w.close()
        if self._server is not None:
            await self._server.close()

    def broadcast(self, msg: Message) -> None:
        data = encode(msg)
        for w in list(self._clients):
            if w.is_closing():
                self._clients.discard(w)
                continue
            w.write(data)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._clients.add(writer)
        try:
            for m in self.snapshot():
                writer.write(encode(m))
            await writer.drain()
            while line := await reader.readline():
                msg = decode(line)
                if msg is not None:
                    self.on_message(msg)
        except (ConnectionError, OSError):
            pass
        finally:
            self._clients.discard(writer)
            writer.close()
            self.on_message({"t": "disconnected"})


Handler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class ControlServer:
    def __init__(self, handler: Handler, path: Path | None = None) -> None:
        self.path = path or paths.control_socket()
        self.handler = handler
        self._server: localsock.Server | None = None

    async def start(self) -> None:
        _prepare(self.path)
        self._server = await localsock.serve(self._handle, self.path)

    async def close(self) -> None:
        if self._server is not None:
            await self._server.close()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while line := await reader.readline():
                try:
                    req = json.loads(line)
                    if not isinstance(req, dict) or not isinstance(req.get("cmd"), str):
                        raise ValueError("expected {\"cmd\": ...}")
                    reply = await self.handler(req)
                except Exception as e:
                    reply = {"ok": False, "error": str(e)}
                writer.write((json.dumps(reply, ensure_ascii=False) + "\n").encode())
                await writer.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            writer.close()


def control_request(msg: dict[str, Any], timeout: float = 2.0, path: Path | None = None) -> dict[str, Any]:
    p = path or paths.control_socket()
    try:
        s = localsock.connect(p, timeout)
    except OSError as e:
        raise ControlError(f"no running callsubs session ({p}): {e.strerror or e}") from e
    try:
        s.sendall((json.dumps(msg) + "\n").encode())
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
    except OSError as e:
        raise ControlError(f"control socket error: {e}") from e
    finally:
        s.close()
    try:
        reply = json.loads(buf.split(b"\n", 1)[0])
    except ValueError as e:
        raise ControlError("bad reply from callsubs") from e
    if not isinstance(reply, dict):
        raise ControlError("bad reply from callsubs")
    return reply
