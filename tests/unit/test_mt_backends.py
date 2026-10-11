from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from pathlib import Path

import httpx
import pytest

from callsubs.config import Config, MtClaudeCliConfig, MtLocalConfig
from callsubs.mt import hybrid
from callsubs.mt.base import MTRequest, TranslatorError, clean_output, max_tokens_for
from callsubs.mt.claude_cli import ClaudeCliTranslator, cli_argv, user_message
from callsubs.mt.llamacpp import LlamaCppTranslator, build_prompt
from tests.textdata import texts

T = texts("test_mt_backends")

REQ = MTRequest("incoming", 1, 0, "en", "ru", "Hi, how are you?", False)

FAKE_CLAUDE = r'''#!{py}
import json, sys, os, time
if sys.argv[1:3] == ["auth", "status"]:
    print(json.dumps({{"loggedIn": os.environ.get("FAKE_LOGGED", "1") == "1"}}))
    sys.exit(0)
log = os.environ.get("FAKE_CLAUDE_LOG")
if log:
    with open(log, "a") as f:
        f.write("start\n")
for line in sys.stdin:
    msg = json.loads(line)
    text = msg["message"]["content"]
    utt = text.split("<utt>")[1].split("</utt>")[0]
    if utt == "FAIL":
        err = {{"type": "result", "subtype": "error_during_execution", "is_error": True, "result": "x"}}
        print(json.dumps(err), flush=True)
        continue
    if utt == "SLOW":
        time.sleep(5)
    out = "RU(" + utt + ")"
    for i in range(0, len(out), 4):
        ev = {{"type": "stream_event", "event": {{"type": "content_block_delta", "index": 0,
              "delta": {{"type": "text_delta", "text": out[i:i+4]}}}}}}
        print(json.dumps(ev), flush=True)
    print(json.dumps({{"type": "result", "subtype": "success", "is_error": False, "result": out}}), flush=True)
'''


@pytest.fixture
def fake_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    if sys.platform == "win32":
        pytest.skip("a script with a shebang stands in for the claude CLI")
    p = tmp_path / "claude"
    p.write_text(FAKE_CLAUDE.format(py=sys.executable))
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "starts.log"))
    return p


async def collect(tr: object, req: MTRequest) -> list[str]:
    return [x async for x in tr.translate(req)]  # type: ignore[attr-defined]


def test_prompts_follow_model_card() -> None:
    p = build_prompt(REQ, use_context=False)
    assert p.startswith("Translate the following text into Russian.")
    assert p.endswith("\n\nHi, how are you?")
    g = MTRequest("incoming", 1, 0, "en", "ru", "ask Anna", True, glossary={"Anna": "Anne"})
    assert build_prompt(g, True).startswith("Reference the following translations:\nAnna translates to Anne")
    c = MTRequest("incoming", 1, 0, "en", "ru", "yes", True, context=[("Shall we go?", "Let's go?")])
    assert "[Background Information]\nShall we go?" in build_prompt(c, True)
    assert "[Background" not in build_prompt(c, False)


def test_helpers() -> None:
    assert clean_output('"Hello"') == "Hello"
    assert clean_output("«Hello»") == "Hello"
    assert clean_output("<utt>x</utt>") == "x"
    assert max_tokens_for("a" * 35) == 41
    assert "<context>" in user_message(MTRequest("incoming", 1, 0, "en", "ru", "x", True, context=[("a", "b")]))


def test_claude_argv_has_verified_flags() -> None:
    argv = cli_argv(MtClaudeCliConfig(), "SYS")
    for flag in ("--input-format", "--output-format", "--include-partial-messages", "--no-session-persistence",
                 "--safe-mode", "--strict-mcp-config", "--system-prompt"):
        assert flag in argv
    assert argv[argv.index("--tools") + 1] == ""
    assert "--bare" not in argv  # would forbid the subscription login


async def test_llamacpp_streams_via_openai_api() -> None:
    chunks = ["Hel", "lo", "!"]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] and "system" not in [m["role"] for m in body["messages"]]
        assert body["temperature"] == 0.2
        lines = [f'data: {json.dumps({"choices": [{"delta": {"content": c}}]})}\n\n' for c in chunks]
        return httpx.Response(200, text="".join(lines) + "data: [DONE]\n\n")

    tr = LlamaCppTranslator(MtLocalConfig(manage_server=False, url="http://x:1"))
    await tr.start()
    assert tr._client is not None
    await tr._client.aclose()
    tr._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert await collect(tr, REQ) == ["Hel", "Hello", "Hello!"]

    tr._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    with pytest.raises(TranslatorError):
        await collect(tr, REQ)
    await tr.close()


async def test_claude_cli_persistent_process(fake_claude: Path, tmp_path: Path) -> None:
    cfg = MtClaudeCliConfig(bin=str(fake_claude), restart_every=3)
    tr = ClaudeCliTranslator(cfg, "incoming", "en", "ru")
    await tr.start()
    outs = await collect(tr, REQ)
    assert outs[-1] == "RU(Hi, how are you?)" and len(outs) > 2
    for i in range(3):
        await collect(tr, MTRequest("incoming", 2 + i, 0, "en", "ru", f"n{i}", True))
    await asyncio.sleep(0.2)
    starts = (tmp_path / "starts.log").read_text().count("start")
    assert starts >= 2  # recycled after restart_every=3 turns (pre-warmed spare)
    with pytest.raises(TranslatorError):
        await collect(tr, MTRequest("incoming", 9, 0, "en", "ru", "FAIL", True))
    # a turn abandoned mid-way (timeout) must not poison the next turn
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(collect(tr, MTRequest("incoming", 10, 0, "en", "ru", "SLOW", True)), 0.5)
    assert (await collect(tr, MTRequest("incoming", 11, 0, "en", "ru", "after", True)))[-1] == "RU(after)"
    await tr.close()


async def test_auto_mode_resolution(fake_claude: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Config(mt={"backend": "auto", "claude_cli": {"bin": str(fake_claude)}})  # type: ignore[arg-type]
    monkeypatch.setattr(hybrid, "local_available", lambda c: True)
    assert (await hybrid.resolve_mode(cfg)).mode == "hybrid"
    monkeypatch.setenv("FAKE_LOGGED", "0")
    assert (await hybrid.resolve_mode(cfg)).mode == "local"
    monkeypatch.setattr(hybrid, "local_available", lambda c: False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="no translator"):
        await hybrid.resolve_mode(cfg)
    monkeypatch.setenv("FAKE_LOGGED", "1")
    assert (await hybrid.resolve_mode(cfg)).mode == "claude-cli"
    same = Config(session={"their": "ru", "mine": "ru"})  # type: ignore[arg-type]
    assert (await hybrid.resolve_mode(same)).mode == "none"


def test_factory_shares_local_server_between_lanes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hybrid, "local_available", lambda c: True)
    f = hybrid.TranslatorFactory(Config())
    a = f.lane_set(hybrid.MtPlan("hybrid", ""), "incoming")
    b = f.lane_set(hybrid.MtPlan("hybrid", ""), "outgoing")
    assert a.partial is b.partial and a.refine is not b.refine
    assert a.refine is not None and a.refine.name == "claude-cli"


@pytest.mark.models
async def test_real_llama_server_translates() -> None:
    from callsubs import models

    if not models.is_installed("hy-mt2-1.8b-q4") or models.llama_server_bin() is None:
        pytest.skip("local MT not installed")
    tr = LlamaCppTranslator(MtLocalConfig(url="http://127.0.0.1:18799"))
    await tr.start()
    try:
        assert await tr.wait_ready(90)
        out = (await collect(tr, MTRequest("incoming", 1, 0, "en", "ru", "Good morning, my friend.", True)))[-1]
        assert any(w in out.lower() for w in T["good_morning_words"]), out
        # crash → supervised restart
        assert tr.server is not None and tr.server.proc is not None
        tr.server.proc.kill()
        await asyncio.sleep(0.5)
        assert await tr.wait_ready(90)
        assert tr.server.restarts == 1
    finally:
        await tr.close()


@pytest.mark.claude
async def test_real_claude_cli_translates() -> None:
    if os.environ.get("CI"):
        pytest.skip("no Claude in CI")
    tr = ClaudeCliTranslator(MtClaudeCliConfig(), "incoming", "en", "ru")
    await tr.start()
    try:
        out = (await collect(tr, MTRequest("incoming", 1, 0, "en", "ru", "Good morning, my friend.", True)))[-1]
        assert T["morning_stem"] in out.lower()
    finally:
        await tr.close()


def test_pick_device_prefers_discrete() -> None:
    from callsubs.mt.llamacpp import pick_device

    devs = [("Vulkan0", "AMD Radeon Graphics (RADV RENOIR) (16228 MiB)"),
            ("Vulkan1", "NVIDIA GeForce RTX 3070 Laptop GPU (8192 MiB)")]
    assert pick_device("auto", devs) == "Vulkan1"
    assert pick_device("auto", devs[:1]) == "Vulkan0"
    assert pick_device("auto", [("Vulkan0", "llvmpipe")]) is None
    assert pick_device("Vulkan0", devs) == "Vulkan0"
