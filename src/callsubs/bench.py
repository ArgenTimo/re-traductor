"""Benchmarks (Phases 3, 4, 7)."""

from __future__ import annotations

from callsubs.config import Config


def bench_asr(cfg: Config, lang: str | None = None, realtime: bool = False) -> int:
    raise NotImplementedError


def bench_mt(cfg: Config, lang: str | None = None, n: int = 200) -> int:
    raise NotImplementedError


def bench_e2e(cfg: Config, lang: str | None = None, realtime: bool = False) -> int:
    raise NotImplementedError
