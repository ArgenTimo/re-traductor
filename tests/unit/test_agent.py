"""Claude console (DL-89): Claude's plan is checked against the settings schema before anything changes."""

from __future__ import annotations

import json

import pytest

from callsubs import agent
from callsubs.config import Config


def test_reference_lists_settings_with_their_choices() -> None:
    ref = "\n".join(agent.reference())
    assert "session.save_transcript: bool" in ref
    assert 'speakers.style: "tag" | "text"' in ref and "threshold: float ge=0.3 le=0.95" in ref
    assert "# speakers: Who is speaking" in ref


def test_plan_is_parsed_from_the_answer() -> None:
    p = agent.parse_plan('Sure.\n```json\n{"reply": "Done", "set": {"mt.backend": "local"}, '
                         '"actions": ["preview", {"name": "dub_test", "args": {"lane": "incoming"}}]}\n```')
    assert p.reply == "Done" and p.set == {"mt.backend": "local"}
    assert p.actions == [{"name": "preview", "args": {}}, {"name": "dub_test", "args": {"lane": "incoming"}}]
    with pytest.raises(agent.AgentError):
        agent.parse_plan('{"reply": "x", "actions": [{"name": "rm -rf"}]}')  # only the listed actions
    with pytest.raises(agent.AgentError):
        agent.parse_plan("no plan here")


def test_plan_is_validated_and_sensitive_changes_are_flagged() -> None:
    cfg = Config()
    new, changes = agent.apply_plan(cfg, agent.Plan(set={"speakers.threshold": 0.7, "dub.outgoing.enabled": True,
                                                         "session.save_audio": True}))
    assert new.speakers.threshold == 0.7 and cfg.speakers.threshold == 0.8  # the original is untouched
    assert ("speakers.threshold", 0.8, 0.7) in changes
    flags = agent.sensitive(changes, [{"name": "download_model", "args": {"name": "x"}}])
    assert any("dubbing" in f for f in flags) and any("save_audio" in f for f in flags)
    assert any("download" in f for f in flags)
    with pytest.raises(agent.AgentError, match="unknown setting"):
        agent.apply_plan(cfg, agent.Plan(set={"speakers.nonsense": 1}))
    with pytest.raises(agent.AgentError, match=r"speakers\.style"):
        agent.apply_plan(cfg, agent.Plan(set={"speakers.style": "rainbow"}))
    new, _ = agent.apply_plan(cfg, agent.Plan(set={"providers.home.kind": "openai-chat",
                                                   "providers.home.base_url": "http://127.0.0.1:8080/v1"}))
    assert new.providers["home"].kind == "openai-chat"  # a new service can be added


async def test_a_rejected_plan_goes_back_once_with_the_error() -> None:
    sent: list[str] = []
    answers = iter(['{"reply": "x", "set": {"speakers.style": "rainbow"}}',
                    '{"reply": "Set.", "set": {"speakers.style": "text"}, "actions": ["preview"]}'])

    async def fake(system: str, message: str) -> str:
        sent.append(message)
        return next(answers)

    res = await agent.ask("colour the whole text of each speaker", Config(), runner=fake)
    assert res.config.speakers.style == "text" and res.plan.actions[0]["name"] == "preview" and not res.sensitive
    assert "<your_previous_plan_was_rejected>" in sent[1] and "speakers.style" in sent[1]
    assert json.loads(sent[0].split("<current_settings>\n")[1].split("\n</current_settings>")[0])["speakers"]
    assert "<request>colour the whole text of each speaker</request>" in sent[0]

    async def bad(system: str, message: str) -> str:
        return "I cannot"

    with pytest.raises(agent.AgentError):
        await agent.ask("x", Config(), runner=bad)


def test_cli_argv_has_no_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    seen: list[list[str]] = []

    class P:
        returncode = 0

        async def communicate(self, data: bytes) -> tuple[bytes, bytes]:
            return json.dumps({"result": '{"reply": "ok"}'}).encode(), b""

    async def spawn(argv: list[str], **kw: object) -> P:
        seen.append(argv)
        return P()

    monkeypatch.setattr(agent.proc, "spawn", spawn)
    monkeypatch.setattr(agent.shutil, "which", lambda b: "/usr/bin/claude")
    out = asyncio.run(agent.run_cli(Config(), "sys", "msg"))
    assert out == '{"reply": "ok"}'
    argv = seen[0]
    assert argv[argv.index("--tools") + 1] == "" and "--safe-mode" in argv and "--no-session-persistence" in argv
