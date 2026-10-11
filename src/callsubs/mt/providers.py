"""Third-party services for any stage (``provider:<name>``, DL-49).

- ``openai-chat`` — any OpenAI-compatible chat API (OpenAI, OpenRouter, DeepSeek, Gemini's
  OpenAI endpoint, local Ollama / LM Studio / vLLM / llama-server …) as a fast or careful translator;
- ``deepl`` — DeepL API as a translator (no streaming: one result per request);
- ``openai-asr`` — any OpenAI-compatible ``/audio/transcriptions`` endpoint (OpenAI, Groq,
  faster-whisper-server/speaches, whisper.cpp server) as speech recognition, see ``asr/http_api.py``.

Keys come from ``key_env`` or a key file (``key_file`` or ``~/.config/callsubs/keys/<name>``, 0600);
config.toml never holds them. Sending speech or text to such a service is the user's explicit
choice for that lane and stage.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import httpx

from callsubs import logs, paths
from callsubs.bus import TranslatorTag
from callsubs.config import ProviderConfig
from callsubs.mt import languages
from callsubs.mt.base import MTRequest, TranslatorError, clean_output, max_tokens_for

log = logs.get("mt.providers")

FAST_SYSTEM = (
    "You translate live speech for subtitles. Translate the user's message into {lang}. Keep it short and "
    "natural, keep names. Output only the translation, nothing else."
)
CAREFUL_SYSTEM = (
    "You are a careful professional interpreter. The text is an automatic transcript of live speech: "
    "recognition errors, missing punctuation and sentences split in odd places are common. Translate it "
    "into {lang} so that it reads naturally and faithfully, fixing obvious recognition mistakes from "
    "context. Do not add, summarise or explain anything. Output only the translation."
)


def key_path(name: str, prov: ProviderConfig) -> Path:
    return Path(prov.key_file).expanduser() if prov.key_file else paths.config_dir() / "keys" / name


def provider_key(name: str, prov: ProviderConfig) -> str | None:
    if prov.key_env and os.environ.get(prov.key_env):
        return os.environ[prov.key_env]
    p = key_path(name, prov)
    try:
        return p.read_text().strip() or None
    except OSError:
        return None


def save_key(name: str, prov: ProviderConfig, key: str) -> Path:
    """Write the key file 0600 in a 0700 directory (the control panel's "API key" field)."""
    p = key_path(name, prov)
    p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | paths.SAFE_OPEN, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(key.strip() + "\n")
    p.chmod(0o600)
    return p


def chat_messages(req: MTRequest, careful: bool, prompt: str = "") -> list[dict[str, str]]:
    lang = languages.name(req.dst_lang)
    system = (prompt or (CAREFUL_SYSTEM if careful else FAST_SYSTEM)).replace("{lang}", lang)
    msgs = [{"role": "system", "content": system}]
    if req.context:
        ctx = "\n".join(f"{s}\n→ {t}" for s, t in req.context)
        msgs.append({"role": "user", "content": f"Earlier in the conversation (already translated):\n{ctx}"})
        msgs.append({"role": "assistant", "content": "Understood."})
    user = req.text
    if careful and req.draft:
        user = (f"Source:\n{req.text}\n\nQuick draft translation (may contain mistakes):\n{req.draft}\n\n"
                f"Write the corrected {lang} translation of the source.")
    msgs.append({"role": "user", "content": user})
    return msgs


class OpenAIChatTranslator:
    """Streaming chat completions; ``base`` may be a callable (a server that starts later)."""

    name: TranslatorTag = "api"

    def __init__(self, base: str | Callable[[], str | None], model: str = "", key: str | None = None,
                 careful: bool = False, temperature: float = 0.2, timeout_sec: float = 20.0, prompt: str = "",
                 on_state: Callable[[bool, str], None] | None = None,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.transport = transport
        self._base = base
        self.model = model
        self.key = key
        self.careful = careful
        self.temperature = temperature
        self.timeout = timeout_sec
        self.prompt = prompt
        self.on_state = on_state or (lambda ok, msg: None)
        self._client: httpx.AsyncClient | None = None

    @classmethod
    def from_provider(cls, name: str, prov: ProviderConfig, careful: bool,
                      on_state: Callable[[bool, str], None] | None = None) -> OpenAIChatTranslator:
        return cls(prov.base_url.rstrip("/"), prov.model, provider_key(name, prov), careful, prov.temperature,
                   prov.timeout_sec, prov.prompt, on_state)

    def base(self) -> str | None:
        b = self._base() if callable(self._base) else self._base
        return b.rstrip("/") if b else None

    async def start(self) -> None:
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, connect=3.0), transport=self.transport)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    def supports(self, src: str, dst: str) -> bool:
        return True

    async def translate(self, req: MTRequest) -> AsyncIterator[str]:
        base = self.base()
        if self._client is None or not base:
            raise TranslatorError("translator is not ready")
        body: dict[str, object] = {"messages": chat_messages(req, self.careful, self.prompt), "stream": True,
                                   "temperature": self.temperature,
                                   "max_tokens": max_tokens_for(req.text) + (40 if self.careful else 0)}
        if self.model:
            body["model"] = self.model
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        parts: list[str] = []
        try:
            # base_url as in the OpenAI SDK: ".../v1" (OpenRouter: ".../api/v1")
            async with self._client.stream("POST", f"{base}/chat/completions", json=body, headers=headers) as r:
                if r.status_code != 200:
                    detail = (await r.aread()).decode(errors="replace")[:200]
                    raise TranslatorError(f"HTTP {r.status_code}: {detail}")
                async for line in r.aiter_lines():
                    if not line.startswith("data: ") or line[6:].strip() == "[DONE]":
                        continue
                    try:
                        choices = json.loads(line[6:]).get("choices") or [{}]
                    except ValueError:
                        continue
                    delta = (choices[0].get("delta") or {}).get("content")
                    if delta:
                        parts.append(delta)
                        yield clean_output("".join(parts))
        except httpx.HTTPError as e:
            self.on_state(False, str(e)[:120])
            raise TranslatorError(f"request failed: {e}") from e
        self.on_state(True, "ok")
        if not parts:
            yield ""


# DeepL target codes that need a variant
_DEEPL_TARGET = {"en": "EN-US", "pt": "PT-BR", "zh": "ZH-HANS", "zh-hant": "ZH-HANT"}


def deepl_lang(code: str, target: bool) -> str:
    c = code.lower()
    if target and c in _DEEPL_TARGET:
        return _DEEPL_TARGET[c]
    return c.split("-")[0].upper()


class DeepLTranslator:
    name: TranslatorTag = "api"

    def __init__(self, name: str, prov: ProviderConfig, on_state: Callable[[bool, str], None] | None = None,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.transport = transport
        key = provider_key(name, prov)
        default = "https://api-free.deepl.com/v2" if key and key.endswith(":fx") else "https://api.deepl.com/v2"
        self.base = (prov.base_url or default).rstrip("/")
        self.key = key
        self.timeout = prov.timeout_sec
        self.on_state = on_state or (lambda ok, msg: None)
        self._client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, connect=3.0), transport=self.transport)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    def supports(self, src: str, dst: str) -> bool:
        return True

    async def translate(self, req: MTRequest) -> AsyncIterator[str]:
        if self._client is None or not self.key:
            raise TranslatorError("DeepL: no API key")
        body: dict[str, object] = {"text": [req.text], "target_lang": deepl_lang(req.dst_lang, True)}
        if req.src_lang != "auto":
            body["source_lang"] = deepl_lang(req.src_lang, False)
        if req.context:
            body["context"] = " ".join(s for s, _ in req.context[-3:])
        try:
            r = await self._client.post(f"{self.base}/translate", json=body,
                                        headers={"Authorization": f"DeepL-Auth-Key {self.key}"})
        except httpx.HTTPError as e:
            self.on_state(False, str(e)[:120])
            raise TranslatorError(f"DeepL request failed: {e}") from e
        if r.status_code != 200:
            self.on_state(False, f"HTTP {r.status_code}")
            raise TranslatorError(f"DeepL HTTP {r.status_code}: {r.text[:200]}")
        self.on_state(True, "ok")
        yield clean_output(str(r.json()["translations"][0]["text"]))


def make_translator(name: str, prov: ProviderConfig, careful: bool,
                    on_state: Callable[[bool, str], None] | None = None) -> OpenAIChatTranslator | DeepLTranslator:
    if prov.kind == "deepl":
        return DeepLTranslator(name, prov, on_state)
    if prov.kind == "openai-chat":
        return OpenAIChatTranslator.from_provider(name, prov, careful, on_state)
    raise ValueError(f"provider {name!r} ({prov.kind}) cannot translate")


async def probe(name: str, prov: ProviderConfig) -> tuple[bool, str]:
    """"Check" button in the panel: one tiny request, (ok, message with latency or error)."""
    if prov.kind == "openai-asr":
        import asyncio

        import numpy as np

        from callsubs.asr.http_api import HttpTranscriber

        t0 = time.monotonic()
        try:
            await asyncio.to_thread(HttpTranscriber(name, prov).transcribe, np.zeros(8000, np.float32))
        except Exception as e:
            return False, str(e)[:200]
        return True, f"{(time.monotonic() - t0) * 1000:.0f} ms"
    tr = make_translator(name, prov, careful=False)
    await tr.start()
    t0 = time.monotonic()
    out = ""
    try:
        async for piece in tr.translate(MTRequest("incoming", 0, 0, "en", "ru", "Hello, how are you?", True)):
            out = piece
    except TranslatorError as e:
        return False, str(e)[:200]
    finally:
        await tr.close()
    return bool(out), f"{(time.monotonic() - t0) * 1000:.0f} ms: {out[:60]}"
