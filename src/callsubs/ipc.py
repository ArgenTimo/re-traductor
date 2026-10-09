"""Overlay/control sockets (Phase 5)."""

from __future__ import annotations

from typing import Any


class ControlError(RuntimeError):
    pass


def control_request(msg: dict[str, Any], timeout: float = 2.0) -> dict[str, Any]:
    raise ControlError("no running callsubs session (control socket not implemented yet)")
