"""Translator modes and ``auto`` (TRANSLATION §2.4).

- ``local``: Hy-MT2 for partials and finals;
- ``claude-cli`` / ``claude-api``: Claude for everything (debounce 900 ms), local as fallback if present;
- ``hybrid``: local partials + local final shown at once, Claude refines the final quietly;
- ``auto``: hybrid if the claude CLI is installed and logged in AND the local model is present;
  else local if the model is present; else claude-cli; else an error.
- their == mine: no translation, transcripts only.

One ``LlamaCppTranslator`` (one llama-server) is shared by both lanes; Claude CLI processes are
per lane (each has its own system prompt and conversation).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass

from callsubs import models
from callsubs.config import Config, Lane
from callsubs.mt.base import Translator
from callsubs.mt.claude_api import ClaudeApiTranslator, api_key
from callsubs.mt.claude_cli import ClaudeCliTranslator, cli_status
from callsubs.mt.llamacpp import LlamaCppTranslator
from callsubs.mt.scheduler import TranslatorSet

StateCb = Callable[[str, bool, str], None]


@dataclass(frozen=True, slots=True)
class MtPlan:
    mode: str  # resolved: local | claude-cli | claude-api | hybrid | none
    reason: str


def local_available(cfg: Config) -> bool:
    name = cfg.mt.local.model
    if name in models.REGISTRY and not models.is_installed(name):
        return False
    return not cfg.mt.local.manage_server or models.llama_server_bin(cfg.mt.local.server_bin) is not None


async def resolve_mode(cfg: Config) -> MtPlan:
    s = cfg.session
    if s.their == s.mine:
        return MtPlan("none", "same language on both sides: live transcripts")
    mode = cfg.mt.backend
    if mode != "auto":
        return MtPlan(mode, "configured")
    loc = local_available(cfg)
    claude_ok, why = await cli_status(cfg.mt.claude_cli.bin)
    if claude_ok and loc:
        return MtPlan("hybrid", "claude CLI logged in and local model present")
    if loc:
        return MtPlan("local", f"local model present; Claude unavailable ({why})")
    if claude_ok:
        return MtPlan("claude-cli", "local model missing, claude CLI available")
    if api_key(cfg.mt.claude_api):
        return MtPlan("claude-api", "local model missing, API key present")
    raise RuntimeError(
        f"no translator available: run `callsubs models download` (local) or log in to `claude` ({why})"
    )


class TranslatorFactory:
    """Creates translators for a plan; shares the local server between lanes."""

    def __init__(self, cfg: Config, on_state: StateCb | None = None) -> None:
        self.cfg = cfg
        self.on_state = on_state or (lambda comp, ok, msg: None)
        self._local: LlamaCppTranslator | None = None
        self.created: list[Translator] = []

    def local(self) -> LlamaCppTranslator:
        if self._local is None:
            self._local = LlamaCppTranslator(self.cfg.mt.local, lambda ok, msg: self.on_state("local", ok, msg))
            self.created.append(self._local)
        return self._local

    def claude(self, kind: str, lane: Lane) -> Translator:
        src, dst = self.cfg.lane_langs(lane)
        t: Translator
        if kind == "claude-api":
            t = ClaudeApiTranslator(self.cfg.mt.claude_api, lane, src, dst,
                                    lambda ok, msg: self.on_state("claude-api", ok, msg))
        else:
            t = ClaudeCliTranslator(self.cfg.mt.claude_cli, lane, src, dst,
                                    lambda ok, msg: self.on_state("claude-cli", ok, msg))
        self.created.append(t)
        return t

    def local_debounce(self) -> int:
        """Translation on a GPU takes ~0.15 s: update partial translations more often (DL-29)."""
        from callsubs.mt.llamacpp import resolve_gpu_layers

        binary = models.llama_server_bin(self.cfg.mt.local.server_bin)
        on_gpu = resolve_gpu_layers(self.cfg.mt.local, binary) > 0
        return self.cfg.mt.debounce_ms_local_gpu if on_gpu else self.cfg.mt.debounce_ms_local

    def lane_set(self, plan: MtPlan, lane: Lane) -> TranslatorSet:
        m = self.cfg.mt
        if plan.mode == "none":
            return TranslatorSet(None, None, passthrough=True)
        if plan.mode == "local":
            loc = self.local()
            return TranslatorSet(loc, loc, debounce_ms=self.local_debounce())
        if plan.mode in ("claude-cli", "claude-api"):
            c = self.claude(plan.mode, lane)
            fb = self.local() if local_available(self.cfg) else None
            return TranslatorSet(c, c, fallback=fb, debounce_ms=m.debounce_ms_claude)
        if plan.mode == "hybrid":
            loc = self.local()
            refine = None if m.hybrid.final == "local" else self.claude(m.hybrid.final, lane)
            return TranslatorSet(loc, loc, refine=refine, fallback=refine, debounce_ms=self.local_debounce())
        raise ValueError(f"unknown translator mode {plan.mode!r}")

    async def start_all(self) -> None:
        for t in self.created:
            await t.start()

    async def close_all(self) -> None:
        for t in self.created:
            with contextlib.suppress(Exception):  # best effort on shutdown
                await t.close()
