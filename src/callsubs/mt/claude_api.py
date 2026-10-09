"""Claude via the Anthropic API with the user's own key (TRANSLATION §2.3).

Model ``mt.claude_api.model`` (default ``claude-haiku-5-5``). For subtitle latency the request
disables thinking with low effort (Haiku 5.5 accepts ``{"type": "disabled"}`` at effort high or
below) and sends no sampling parameters (non-default values are rejected on Haiku 5.5).
The system prompt carries ``cache_control``; below the model's minimum cacheable length it
simply is not cached.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from callsubs import logs
from callsubs.bus import TranslatorTag
from callsubs.config import Lane, MtClaudeApiConfig
from callsubs.mt.base import MTRequest, TranslatorError, clean_output, max_tokens_for
from callsubs.mt.claude_cli import system_prompt, user_message

log = logs.get("mt.claude_api")


def api_key(cfg: MtClaudeApiConfig) -> str | None:
    if cfg.key_file:
        p = Path(cfg.key_file).expanduser()
        if p.is_file():
            key = p.read_text().strip()
            return key or None
    return os.environ.get(cfg.key_env) or None


class ClaudeApiTranslator:
    name: TranslatorTag = "claude-api"

    def __init__(self, cfg: MtClaudeApiConfig, lane: Lane, src: str, dst: str,
                 on_state: Callable[[bool, str], None] | None = None) -> None:
        self.cfg = cfg
        self.lane = lane
        self.system = system_prompt(src, dst)
        self._client: Any = None
        self._on_state = on_state
        self._thinking_off = True

    async def start(self) -> None:
        import anthropic

        key = api_key(self.cfg)
        if not key:
            raise TranslatorError(f"no API key: set {self.cfg.key_env} or mt.claude_api.key_file")
        self._client = anthropic.AsyncAnthropic(api_key=key, max_retries=1, timeout=20.0)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()

    def supports(self, src: str, dst: str) -> bool:
        return True

    async def translate(self, req: MTRequest) -> AsyncIterator[str]:
        import anthropic

        if self._client is None:
            raise TranslatorError("translator not started")
        kwargs: dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": max_tokens_for(req.text) + 64,
            "system": [{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": user_message(req)}],
            "output_config": {"effort": "low"},
        }
        if self._thinking_off:
            kwargs["thinking"] = {"type": "disabled"}
        parts: list[str] = []
        try:
            async with self._client.messages.stream(**kwargs) as stream:
                async for text in stream.text_stream:
                    parts.append(text)
                    yield clean_output("".join(parts))
                msg = await stream.get_final_message()
            if msg.stop_reason == "refusal":
                raise TranslatorError("Claude declined to translate this utterance")
            if self._on_state:
                self._on_state(True, "ok")
        except anthropic.BadRequestError as e:
            if self._thinking_off and "thinking" in str(e.message).lower():
                # model does not accept disabled thinking: retry without it from now on
                self._thinking_off = False
                log.info("thinking cannot be disabled for this model; using default")
                async for t in self.translate(req):
                    yield t
                return
            raise TranslatorError(f"Claude API bad request: {e.message}") from e
        except anthropic.AuthenticationError as e:
            raise TranslatorError("Claude API: invalid API key") from e
        except anthropic.RateLimitError as e:
            raise TranslatorError("Claude API: rate limited") from e
        except anthropic.APIStatusError as e:
            raise TranslatorError(f"Claude API error {e.status_code}") from e
        except anthropic.APIConnectionError as e:
            raise TranslatorError("Claude API: connection error") from e
        if not parts:
            yield ""
