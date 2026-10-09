"""Environment checks (Phase 6)."""

from __future__ import annotations

from callsubs.config import Config


def run_doctor(cfg: Config, setup_echo_cancel: bool = False, as_json: bool = False) -> int:
    raise NotImplementedError("doctor is implemented in phase 6")
