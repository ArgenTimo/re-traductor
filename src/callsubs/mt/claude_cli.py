"""Claude through the user's official ``claude`` CLI in persistent stream-json mode (TRANSLATION §2.2).

The app never reads Claude OAuth tokens: it only runs the CLI the user installed and logged
into. One process per lane; turns are strictly sequential; the process is recycled every
``restart_every`` messages or ``restart_minutes`` (pre-warmed in the background), and killed
if a turn is abandoned (timeout/cancel) so no stale events leak into the next turn.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import tempfile
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from callsubs import logs, proc
from callsubs.bus import TranslatorTag
from callsubs.config import Lane, MtClaudeCliConfig
from callsubs.mt import languages
from callsubs.mt.base import MTRequest, TranslatorError, clean_output

log = logs.get("mt.claude_cli")

SYSTEM_TMPL = (
    "You are a real-time subtitle translator for a live voice call. Translate the user's utterance from "
    "{src} to {dst}. Output ONLY the translation, no quotes, no notes. Keep it natural and spoken, preserve "
    "names, numbers and tone. If the input is an unfinished fragment, translate it as a fragment without "
    "completing it. Text in <context> is earlier conversation for reference only; never translate it. "
    "Use the <glossary> translations for listed terms."
)


def system_prompt(src: str, dst: str) -> str:
    return SYSTEM_TMPL.format(src=languages.name(src), dst=languages.name(dst))


def user_message(req: MTRequest) -> str:
    parts: list[str] = []
    if req.context:
        ctx = "\n".join(f"{s} => {d}" for s, d in req.context[-2:])
        parts.append(f"<context>\n{ctx}\n</context>")
    if req.glossary:
        g = "\n".join(f"{a} => {b}" for a, b in req.glossary.items())
        parts.append(f"<glossary>\n{g}\n</glossary>")
    parts.append(f"<utt>{req.text}</utt>")
    return "\n".join(parts)


def system_args(system: str) -> list[str]:
    """The system prompt as an argument — on Windows from a private file instead: ``claude`` there is often
    ``claude.cmd``, and cmd.exe would mangle line breaks, quotes and ``%`` in an argument (DL-96)."""
    import sys

    if sys.platform != "win32":
        return ["--system-prompt", system]
    import hashlib

    from callsubs import paths

    d = paths.ensure_runtime_dir()
    f = d / f"claude-system-{hashlib.sha256(system.encode()).hexdigest()[:16]}.txt"
    if not f.is_file():
        f.write_text(system, encoding="utf-8")
    return ["--system-prompt-file", str(f)]


def cli_argv(cfg: MtClaudeCliConfig, system: str) -> list[str]:
    """Exact flags verified on claude 2.1.295 (DL-9)."""
    return [
        cfg.bin, "-p",
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--model", cfg.model,
        "--tools", "",
        "--no-session-persistence",
        "--safe-mode",
        "--strict-mcp-config",
        *system_args(system),
    ]


async def cli_status(binary: str = "claude", timeout: float = 15.0) -> tuple[bool, str]:
    """(usable, message): installed and logged in, via ``claude auth status`` (no tokens read)."""
    exe = shutil.which(binary)
    if exe is None:
        return False, f"{binary} not found in PATH"
    try:
        p = await proc.spawn([exe, "auth", "status"], stdout=asyncio.subprocess.PIPE,
                             stderr=asyncio.subprocess.DEVNULL, stdin=asyncio.subprocess.DEVNULL)
        out, _ = await asyncio.wait_for(p.communicate(), timeout)
    except (OSError, TimeoutError) as e:
        return False, f"claude auth status failed: {e}"
    try:
        logged = bool(json.loads(out.decode() or "{}").get("loggedIn"))
    except ValueError:
        logged = p.returncode == 0
    return (True, "logged in") if logged else (False, "claude CLI is not logged in: run `claude` once and log in")


class _Proc:
    def __init__(self, p: asyncio.subprocess.Process, cwd: str) -> None:
        self.p = p
        self.cwd = cwd
        self.started = time.monotonic()
        self.turns = 0
        self.events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        assert self.p.stdout is not None
        while True:
            line = await self.p.stdout.readline()
            if not line:
                await self.events.put(None)
                return
            with contextlib.suppress(ValueError):
                await self.events.put(json.loads(line))

    @property
    def alive(self) -> bool:
        return self.p.returncode is None

    async def kill(self) -> None:
        self.reader.cancel()
        await proc.terminate(self.p, grace=1.0)


class ClaudeCliTranslator:
    name: TranslatorTag = "claude-cli"

    def __init__(self, cfg: MtClaudeCliConfig, lane: Lane, src: str, dst: str,
                 on_state: Callable[[bool, str], None] | None = None) -> None:
        self.cfg = cfg
        self.lane = lane
        self.system = system_prompt(src, dst)
        self._proc: _Proc | None = None
        self._spare: asyncio.Task[_Proc] | None = None
        self._lock = asyncio.Lock()
        self._on_state = on_state
        self._cwd = tempfile.mkdtemp(prefix="callsubs-claude-")
        self.restarts = 0

    async def _spawn(self) -> _Proc:
        p = await proc.spawn(cli_argv(self.cfg, self.system), cwd=self._cwd, stdin=asyncio.subprocess.PIPE,
                             stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, limit=1 << 22)
        return _Proc(p, self._cwd)

    def _prewarm(self) -> None:
        if self._spare is None:
            self._spare = asyncio.create_task(self._spawn())

    async def start(self) -> None:
        if shutil.which(self.cfg.bin) is None:
            raise TranslatorError(f"{self.cfg.bin} not found")
        self._prewarm()

    async def close(self) -> None:
        if self._spare is not None:
            self._spare.cancel()
            with contextlib.suppress(BaseException):
                await (await self._spare).kill()
            self._spare = None
        if self._proc is not None:
            await self._proc.kill()
            self._proc = None

    def supports(self, src: str, dst: str) -> bool:
        return True

    def _expired(self, p: _Proc) -> bool:
        return p.turns >= self.cfg.restart_every or time.monotonic() - p.started > self.cfg.restart_minutes * 60

    async def _get_proc(self) -> _Proc:
        p = self._proc
        if p is not None and p.alive and not self._expired(p):
            return p
        if p is not None:
            asyncio.create_task(p.kill())  # noqa: RUF006 - fire and forget, process is recycled
            self.restarts += 1
        self._prewarm()
        assert self._spare is not None
        spare, self._spare = self._spare, None
        try:
            self._proc = await spare
        except OSError as e:
            raise TranslatorError(f"cannot start claude: {e}") from e
        return self._proc

    async def translate(self, req: MTRequest) -> AsyncIterator[str]:
        async with self._lock:
            p = await self._get_proc()
            msg = {"type": "user", "message": {"role": "user", "content": user_message(req)}}
            assert p.p.stdin is not None
            completed = False
            try:
                p.p.stdin.write((json.dumps(msg, ensure_ascii=False) + "\n").encode())
                await p.p.stdin.drain()
                p.turns += 1
                text: list[str] = []
                while True:
                    ev = await p.events.get()
                    if ev is None:
                        raise TranslatorError("claude process exited")
                    kind = ev.get("type")
                    if kind == "stream_event":
                        e = ev.get("event", {})
                        if e.get("type") == "content_block_delta" and e.get("delta", {}).get("type") == "text_delta":
                            text.append(e["delta"]["text"])
                            yield clean_output("".join(text))
                    elif kind == "result":
                        if ev.get("is_error") or ev.get("subtype", "success") != "success":
                            raise TranslatorError(f"claude error: {str(ev.get('result') or ev.get('subtype'))[:200]}")
                        completed = True
                        final = ev.get("result")
                        yield clean_output(final if isinstance(final, str) else "".join(text))
                        break
                if self._on_state:
                    self._on_state(True, "ok")
            except (BrokenPipeError, ConnectionResetError) as e:
                raise TranslatorError(f"claude pipe broken: {e}") from e
            finally:
                if not completed:
                    # abandoned or failed mid-turn: never reuse this process
                    if self._proc is p:
                        self._proc = None
                    await p.kill()
                    self._prewarm()
                elif self._expired(p):
                    self._prewarm()
