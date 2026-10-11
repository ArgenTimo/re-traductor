"""Local stream sockets between the core and its own processes (overlay, panel, tray, ``callsubs ctl``).

Linux and macOS: unix domain sockets in the private runtime directory (0700, the socket file 0600).
Windows has no ``asyncio`` unix server, so there the "socket path" is an endpoint file instead: the
server listens on 127.0.0.1 on a free port and writes ``{"port": …, "token": …}`` to that path (in the
per-user, ACL-protected local app data). A client must send the token as its first line; a connection
without it is closed before anything is read or sent. ``CALLSUBS_IPC=tcp`` selects this mode anywhere
(the tests use it on Linux).
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import os
import secrets
import socket
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

Handler = Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]]


def mode() -> str:
    forced = os.environ.get("CALLSUBS_IPC", "")
    if forced in ("unix", "tcp"):
        return forced
    return "tcp" if sys.platform == "win32" else "unix"


def _endpoint(path: Path) -> tuple[int, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return int(data["port"]), str(data["token"])


def _write_private(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def connect(path: Path, timeout: float | None = None) -> socket.socket:
    """A connected blocking socket to the server at ``path``; raises OSError when nobody answers."""
    if mode() == "unix":
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # type: ignore[attr-defined,unused-ignore]
        s.settimeout(timeout)
        try:
            s.connect(str(path))
        except OSError:
            s.close()
            raise
        return s
    try:
        port, token = _endpoint(path)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ConnectionRefusedError(f"no endpoint at {path}") from e
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        s.sendall(token.encode() + b"\n")
    except OSError:
        s.close()
        raise
    return s


def alive(path: Path) -> bool:
    """Something answers at ``path`` (a running session); a stale file is not."""
    if not (path.exists() or path.is_symlink()):
        return False
    try:
        connect(path, 0.3).close()
    except OSError:
        return False
    return True


@dataclass
class Server:
    server: asyncio.AbstractServer
    path: Path
    ident: tuple[int, str]  # (inode, token): remove the path only while it is still ours

    async def close(self) -> None:
        self.server.close()
        with contextlib.suppress(Exception):
            await self.server.wait_closed()
        with contextlib.suppress(OSError):
            if mode() == "unix":
                if os.stat(self.path).st_ino == self.ident[0]:
                    os.unlink(self.path)
            elif _endpoint(self.path)[1] == self.ident[1]:
                os.unlink(self.path)


async def serve(handle: Handler, path: Path) -> Server:
    """Listen at ``path``. The caller has removed a stale file (``alive`` was false)."""
    if mode() == "unix":
        srv = await asyncio.start_unix_server(handle, path=str(path))  # type: ignore[attr-defined,unused-ignore]
        os.chmod(path, 0o600)
        return Server(srv, path, (os.stat(path).st_ino, ""))
    token = secrets.token_urlsafe(32)

    async def guarded(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = await asyncio.wait_for(reader.readline(), 3.0)
        except (TimeoutError, ConnectionError, OSError, ValueError):
            line = b""
        if not hmac.compare_digest(line.strip(), token.encode()):
            writer.close()
            return
        await handle(reader, writer)

    srv = await asyncio.start_server(guarded, host="127.0.0.1", port=0)
    port = srv.sockets[0].getsockname()[1]
    _write_private(path, json.dumps({"port": port, "token": token, "pid": os.getpid()}))
    return Server(srv, path, (0, token))
