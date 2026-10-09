"""structlog setup.

Speech text never goes to INFO (NFR-3): modules log text only through :func:`speech`, which
returns a redacted placeholder unless ``[logging].log_text = true`` and the level is DEBUG.
"""

from __future__ import annotations

import contextlib
import logging
import sys
from typing import Any

import structlog

_log_text = False


class _StderrLogger:
    """Writes to the *current* sys.stderr (tests and CLI runners swap it)."""

    def msg(self, message: str) -> None:
        with contextlib.suppress(ValueError):  # stderr closed during interpreter/test teardown
            print(message, file=sys.stderr, flush=True)

    log = debug = info = warn = warning = error = critical = exception = fatal = msg


def _factory(*_args: Any) -> _StderrLogger:
    return _StderrLogger()


def setup(level: str = "INFO", log_text: bool = False, json: bool = False) -> None:
    global _log_text
    _log_text = log_text and level == "DEBUG"
    lvl = getattr(logging, level)
    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="%H:%M:%S.%f", utc=False),
    ]
    renderer: Any = (
        structlog.processors.JSONRenderer() if json else structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())
    )
    structlog.configure(
        processors=[*processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(lvl),
        logger_factory=_factory,
        cache_logger_on_first_use=False,
    )


def get(name: str) -> Any:
    return structlog.get_logger(name)


def speech(text: str) -> str:
    """Speech text for logs: verbatim only with log_text at DEBUG, else just its length."""
    return text if _log_text else f"<{len(text)} chars>"
