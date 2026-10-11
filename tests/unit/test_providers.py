"""Per-lane languages/engines and third-party providers (DL-49), with mocked HTTP."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
import numpy as np
import pytest

from callsubs import paths
from callsubs.config import Config, ProviderConfig
from callsubs.mt import hybrid
from callsubs.mt.base import MTRequest
from callsubs.mt.providers import (
    DeepLTranslator,
    OpenAIChatTranslator,
    deepl_lang,
    provider_key,
    save_key,
)
from tests.osutil import mode_ok


def test_lanes_have_their_own_languages_and_engines() -> None:
    cfg = Config(session={"their": "en", "mine": "ru"},  # type: ignore[arg-type]
                 lanes={"outgoing": {"src": "en", "dst": "es", "careful": "off"}},  # type: ignore[arg-type]
                 providers={"or": {"kind": "openai-chat", "base_url": "https://x/v1"}})  # type: ignore[arg-type]
    assert cfg.lane_langs("incoming") == ("en", "ru")
    assert cfg.lane_langs("outgoing") == ("en", "es")  # I speak English, they read Spanish
    cfg.lanes.incoming.fast = "provider:or"
    assert cfg.lane_engine("incoming", "fast") == "provider:or"
    assert cfg.lane_engine("outgoing", "fast") == "local"  # default → [mt] backend
    assert cfg.lane_engine("outgoing", "careful") == "off"


def test_provider_references_are_validated() -> None:
    with pytest.raises(ValueError, match="not defined"):
        Config(lanes={"incoming": {"fast": "provider:nope"}})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="needs openai-asr"):
        Config(lanes={"incoming": {"asr": "provider:or"}},  # type: ignore[arg-type]
               providers={"or": {"kind": "openai-chat"}})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="engine must be"):
        Config(lanes={"incoming": {"fast": "magic"}})  # type: ignore[arg-type]


async def test_plans_per_lane() -> None:
    cfg = Config(session={"their": "en", "mine": "ru"},  # type: ignore[arg-type]
                 lanes={"outgoing": {"src": "ru", "dst": "ru"},  # type: ignore[arg-type]
                        "incoming": {"fast": "provider:or"}},
                 providers={"or": {"kind": "openai-chat"}})  # type: ignore[arg-type]
    plans = await hybrid.resolve_lanes(cfg)
    assert plans["incoming"].mode == "provider:or" and plans["outgoing"].mode == "none"
    ts = hybrid.TranslatorFactory(cfg).lane_set(plans["incoming"], "incoming")
    assert isinstance(ts.partial, OpenAIChatTranslator)


def test_keys_come_from_env_or_a_private_file(monkeypatch: pytest.MonkeyPatch) -> None:
    prov = ProviderConfig(kind="openai-chat", key_env="MY_KEY")
    assert provider_key("x", prov) is None
    p = save_key("x", prov, "sk-123 ")
    assert p == paths.config_dir() / "keys" / "x" and mode_ok(p, 0o600)
    assert provider_key("x", prov) == "sk-123"
    monkeypatch.setenv("MY_KEY", "env-key")
    assert provider_key("x", prov) == "env-key"


def _sse(chunks: list[str]) -> bytes:
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': c}}]})}\n\n" for c in chunks]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


async def test_openai_chat_streams_and_sends_draft_for_careful_pass() -> None:
    seen: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        seen["auth"] = req.headers.get("authorization")
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, content=_sse(["Hello", ", how", " are you?"]))

    t = OpenAIChatTranslator("https://api.example/v1", "gpt-x", "k", careful=True,
                             transport=httpx.MockTransport(handler))
    await t.start()
    outs = [x async for x in t.translate(MTRequest("incoming", 1, 0, "en", "ru", "Hi, how are you?", True,
                                                   context=[("Hello.", "Good day.")], draft="Hello how you"))]
    await t.close()
    assert outs[-1] == "Hello, how are you?" and len(outs) == 3
    assert seen["url"] == "https://api.example/v1/chat/completions" and seen["auth"] == "Bearer k"
    body = seen["body"]
    assert body["model"] == "gpt-x" and body["stream"] is True
    user = body["messages"][-1]["content"]
    assert "Hi, how are you?" in user and "Hello how you" in user and "Russian" in user
    assert "Hello." in body["messages"][1]["content"]


async def test_deepl() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert req.headers["authorization"] == "DeepL-Auth-Key abc:fx"
        assert body["target_lang"] == "EN-US" and body["source_lang"] == "RU"
        return httpx.Response(200, json={"translations": [{"text": "Hello"}]})

    os.environ["DEEPL_TEST_KEY"] = "abc:fx"
    try:
        t = DeepLTranslator("d", ProviderConfig(kind="deepl", key_env="DEEPL_TEST_KEY"),
                            transport=httpx.MockTransport(handler))
    finally:
        del os.environ["DEEPL_TEST_KEY"]
    assert t.base == "https://api-free.deepl.com/v2"
    await t.start()
    outs = [x async for x in t.translate(MTRequest("incoming", 1, 0, "ru", "en", "Hello there", True))]
    await t.close()
    assert outs == ["Hello"] and deepl_lang("pt", True) == "PT-BR"


def test_http_asr_streams_by_re_sending_the_phrase() -> None:
    from callsubs.asr.http_api import HttpApiASR, HttpTranscriber

    calls: list[int] = []
    words = ["hello", "hello how", "hello how are you"]

    def handler(req: httpx.Request) -> httpx.Response:
        assert b'name="language"' in req.content and b"\r\n\r\nru\r\n" in req.content
        calls.append(len(req.content))
        return httpx.Response(200, json={"text": words[min(len(calls), 3) - 1]})

    prov = ProviderConfig(kind="openai-asr", base_url="https://asr.example/v1", partial_step_sec=0.5)
    asr = HttpApiASR("a", prov, "ru", HttpTranscriber("a", prov, transport=httpx.MockTransport(handler)))
    upd = None
    for _ in range(4):
        asr.accept(np.zeros(4000, np.float32))
        upd = asr.poll() or upd
    assert upd is not None and upd.text.startswith("hello") and len(calls) == 2
    assert asr.finalize() == "hello how are you"
