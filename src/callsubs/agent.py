"""Claude console (DL-89): say what you want in your own words; Claude turns it into settings and actions.

Claude only ever answers with a JSON plan — settings to change, actions from a fixed list, a short reply.
The app checks every setting against the config schema (an invalid plan goes back to Claude once with the
error), applies it and runs the actions itself; Claude gets no tools. What goes to Claude: the request, the
current settings and a reference of all settings and actions — never speech, keys or files.

Claude runs only through the user's official ``claude`` CLI (``claude -p``, no tools) or the Anthropic API
with the user's own key (CLAUDE.md); OAuth tokens are never read.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import shutil
import typing
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from callsubs import logs, proc
from callsubs.config import Config

log = logs.get("agent")

ACTIONS: dict[str, str] = {
    "subtitles_on": "switch the subtitles on (starts recognition and translation with the current settings)",
    "subtitles_off": "switch the subtitles off",
    "broadcast_on": "open the broadcast window (a copy of the screen with the viewers' subtitles, to share)",
    "broadcast_off": "close the broadcast window",
    "share_mode_on": "screen-sharing mode on (my own subtitles hidden from the shared screen)",
    "share_mode_off": "screen-sharing mode off",
    "move_mode_on": "let the user drag the subtitles with the mouse",
    "move_mode_off": "end the drag mode",
    "chat_on": "conversation panel on: a side window with everyone's speech in my language (my own speech "
               "translated back for a self-check); the subtitles at the bottom hide meanwhile",
    "chat_off": "conversation panel off: the subtitles at the bottom come back",
    "preview": "show example subtitles for a few seconds (to judge the look)",
    "dub_test": "speak a test phrase with the dubbing voice; args: {\"lane\": \"incoming\"|\"outgoing\"}",
    "apply_recommended": "apply the recommended performance settings for this computer's hardware",
    "download_model": "download a model; args: {\"name\": model name} (can be gigabytes: the user confirms)",
    "open_page": "show the user a section of the control panel; args: {\"page\": one of home, text, look, "
                 "visibility, broadcast, lanes, asr, mic, translation, assist, dub, calibration, providers, share, "
                 "log, system}",
}

SYSTEM = """You are the settings assistant inside CallSubs, a Linux app with live translated subtitles for calls \
and videos (lane "incoming" = what I hear, translated into my language; lane "outgoing" = my microphone, or a \
second language of the same sound for a viewer). The user tells you what they want; you change the app's \
settings and run actions for them.

Answer with ONE JSON object and nothing else:
{"reply": "<short answer to the user, in the user's language>",
 "set": {"<dotted.setting.path>": <new value>, ...},
 "actions": [{"name": "<action>", "args": {...}}, ...]}

Rules:
- Use only setting paths from <settings_reference> and values of the right type / allowed values; change only \
what the request needs (fewer changes are better) and leave everything else as it is.
- Programs, plugins, service addresses and API keys are not yours to change (they are not in the reference): \
if the request needs a new service, tell the user to add it on the Services (API) page.
- "actions" only from <actions>, in the order they must run (settings are applied before the actions).
- Do not switch on, unless the user clearly asks for it: saving speech to disk (session.save_transcript, \
session.save_audio), dubbing (it intercepts the computer's sound), cloud translation or recognition \
(claude-*, provider:*), large downloads. If the request needs one of these, do it and say so in "reply".
- If the user asks why something does not work, look at <status> (the running session) and <system_check> \
(problems found on this computer); fix it with settings and actions if you can, otherwise say exactly what to \
do (a command to run, a page of the panel) in "reply".
- If the request is unclear or impossible, change nothing and ask or explain in "reply".
- "reply": one to three sentences, plain text, no markdown, no emoji; say what you changed."""

# Settings the console never changes (security review of DL-89): what runs a program (binaries, commands,
# plugins) and what decides where keys and speech are sent (service addresses, key sources). A plan from the
# model is untrusted output: with these it could make the app run code or send a key or a file to a foreign
# server. The user changes them by hand (Services page, config file).
PROTECTED = re.compile(r"^(providers(\..*)?|ui\.assistant_\w+|dub\.(incoming|outgoing)\.(command|options)(\..*)?|"
                       r".*\.(bin|server_bin|url|base_url|key_file|key_env))$")


def protected(path: str, value: Any) -> str:
    """Why the console may not make this change ('' = allowed)."""
    if PROTECTED.match(path):
        return f"{path} can only be changed by the user (it runs programs or decides where data is sent)"
    if isinstance(value, str) and (value.startswith("plugin:") or value == "command"):
        return f"{path} = {value!r}: plugins and external commands can only be set by the user"
    return ""


Engine = Literal["auto", "claude-cli", "claude-api"]
Runner = Callable[[str, str], Awaitable[str]]  # (system, user message) → model text


@dataclass
class Plan:
    reply: str = ""
    set: dict[str, Any] = field(default_factory=dict)
    actions: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Result:
    plan: Plan
    config: Config  # the settings with the plan applied (validated)
    changes: list[tuple[str, Any, Any]]  # (path, old, new)
    sensitive: list[str]  # what needs the user's confirmation, in plain words


class AgentError(Exception):
    pass


# ---------------------------------------------------------------- settings reference


def _comments(cls: type) -> dict[str, str]:
    """Field → its end-of-line comment in config.py (the reference stays in sync with the code)."""
    out: dict[str, str] = {}
    try:
        src = inspect.getsource(cls)
    except (OSError, TypeError):
        return out
    pending: list[str] = []
    for line in src.splitlines():
        s = line.strip()
        if s.startswith("#"):
            pending.append(s.lstrip("# ").strip())
            continue
        m = re.match(r"(\w+)\s*:\s*[^=]+=.*?(?:#\s*(.*))?$", s)
        if m:
            note = " ".join([*pending, m.group(2) or ""]).strip()
            if note:
                out[m.group(1)] = note
        pending = []
    return out


def _type_text(tp: Any) -> str:
    origin = typing.get_origin(tp)
    if origin is Literal:
        return " | ".join(json.dumps(a) for a in typing.get_args(tp))
    if origin is not None:
        args = ", ".join(_type_text(a) for a in typing.get_args(tp))
        return f"{getattr(origin, '__name__', str(origin))}[{args}]"
    return getattr(tp, "__name__", str(tp))


def reference(model: type[BaseModel] = Config, prefix: str = "") -> list[str]:
    """One line per setting: path, type / allowed values, limits, what it does."""
    lines: list[str] = []
    notes = _comments(model)
    for name, f in model.model_fields.items():
        if name.startswith("_"):
            continue
        tp = f.annotation
        path = f"{prefix}{name}"
        if PROTECTED.match(path):
            continue  # not offered to the model at all
        sub = tp if isinstance(tp, type) and issubclass(tp, BaseModel) else None
        if sub is not None:
            doc = (sub.__doc__ or "").strip().split("\n\n")[0].replace("\n", " ")
            if doc and not doc.startswith(("Usage docs", "!!!")):
                lines.append(f"# {path}: {doc}")
            lines += reference(sub, path + ".")
            continue
        limits = " ".join(f"{k}={getattr(m, k)}" for m in f.metadata for k in ("ge", "gt", "le", "lt")
                          if getattr(m, k, None) is not None)
        note = notes.get(name, "")
        lines.append(f"{path}: {_type_text(tp)}{' ' + limits if limits else ''}{' — ' + note if note else ''}")
    return lines


def current(cfg: Config) -> dict[str, Any]:
    data: dict[str, Any] = cfg.model_dump(mode="json")
    return data


def diagnostics(cfg: Config, status: dict[str, Any] | None = None, stats: dict[str, Any] | None = None,
                checks: list[Any] | None = None) -> dict[str, Any]:
    """What is going on, without speech: the session's state and errors, and the system check's problems."""
    out: dict[str, Any] = {}
    if status:
        keep = ("translator", "translators", "langs", "uptime_sec", "overlay_clients", "sharing_detected",
                "startup", "refine", "dub", "routing", "levels", "speaking", "lanes", "share_mode", "paused",
                "broadcast", "broadcast_lost", "move_mode", "hidden_all", "scope")
        out["session"] = {k: status[k] for k in keep if k in status}
    else:
        out["session"] = "not running"
    if stats:
        out["errors"] = {k: str(v)[:160] for k, v in (stats.get("errors") or {}).items()}
        out["health"] = stats.get("state")
    if checks is not None:
        out["system_check"] = [{"area": c.area, "name": c.name, "status": c.status, "detail": c.detail[:200],
                                "fix": c.fix} for c in checks if c.status != "ok"]
    return out


def system_check(cfg: Config) -> list[Any]:
    """The doctor's checks without its 2 s capture test or the Claude probe (quick, nothing recorded)."""
    from callsubs.doctor import Doctor

    try:
        return Doctor(cfg, quick_capture=False, probe_claude=False).run_all()
    except Exception as e:  # diagnostics must never break the console
        log.debug("system check failed", error=str(e))
        return []


def build_message(request: str, cfg: Config, history: list[tuple[str, str]] | None = None,
                  error: str = "", diag: dict[str, Any] | None = None) -> str:
    parts = ["<settings_reference>", *reference(), "</settings_reference>",
             "<actions>", *(f"{k}: {v}" for k, v in ACTIONS.items()), "</actions>",
             "<current_settings>", json.dumps(current(cfg), ensure_ascii=False), "</current_settings>"]
    if diag:
        checks = diag.get("system_check")
        rest = {k: v for k, v in diag.items() if k != "system_check"}
        parts += ["<status>", json.dumps(rest, ensure_ascii=False), "</status>"]
        if checks is not None:
            parts += ["<system_check>", json.dumps(checks, ensure_ascii=False), "</system_check>"]
    if history:
        parts += ["<earlier>", *(f"{who}: {text}" for who, text in history[-6:]), "</earlier>"]
    if error:
        parts += [f"<your_previous_plan_was_rejected>{error}</your_previous_plan_was_rejected>"]
    parts += [f"<request>{request}</request>"]
    return "\n".join(parts)


# ---------------------------------------------------------------- the model's answer


def parse_plan(text: str) -> Plan:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise AgentError("no JSON plan in the answer")
    try:
        data = json.loads(m.group(0))
    except ValueError as e:
        raise AgentError(f"the plan is not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise AgentError("the plan is not a JSON object")
    sets = data.get("set") or {}
    acts = data.get("actions") or []
    if not isinstance(sets, dict) or not isinstance(acts, list):
        raise AgentError("\"set\" must be an object and \"actions\" a list")
    actions = []
    for a in acts:
        a = {"name": a} if isinstance(a, str) else a
        if not isinstance(a, dict) or a.get("name") not in ACTIONS:
            raise AgentError(f"unknown action {a!r}: use only {', '.join(ACTIONS)}")
        actions.append({"name": a["name"], "args": a.get("args") or {}})
    return Plan(str(data.get("reply") or ""), {str(k): v for k, v in sets.items()}, actions)


def _flat(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict) and v:
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def apply_plan(cfg: Config, plan: Plan) -> tuple[Config, list[tuple[str, Any, Any]]]:
    """The settings with the plan applied, validated by the config schema; raises AgentError."""
    data = current(cfg)
    refused = [why for path, value in plan.set.items() if (why := protected(path, value))]
    if refused:
        raise AgentError("; ".join(refused))
    for path, value in plan.set.items():
        parts = path.split(".")
        cur: Any = data
        for p in parts[:-1]:
            if isinstance(cur, dict) and p in cur:
                cur = cur[p]
            else:
                raise AgentError(f"unknown setting {path!r}")
        if not isinstance(cur, dict) or parts[-1] not in cur:
            raise AgentError(f"unknown setting {path!r}")
        if isinstance(cur[parts[-1]], dict) or isinstance(value, dict):
            # only single settings, never a whole section at once: a section would carry fields that the
            # path check above does not see (security review)
            raise AgentError(f"{path!r} is a group of settings: set its fields one by one")
        cur[parts[-1]] = value
    try:
        new = Config.model_validate(data)
    except ValidationError as e:
        raise AgentError("; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())[:600]) from e
    before, after = _flat(current(cfg)), _flat(current(new))
    changes = [(k, before.get(k), after.get(k)) for k in sorted(set(before) | set(after))
               if before.get(k) != after.get(k)]
    # the authoritative check: on what actually changed after validation, whatever the plan looked like
    refused = [why for k, _old, new_value in changes if (why := protected(k, new_value))]
    if refused:
        raise AgentError("; ".join(refused))
    return new, changes


def sensitive(changes: list[tuple[str, Any, Any]], actions: list[dict[str, Any]]) -> list[str]:
    """What the user must confirm: sound interception, saving speech, the cloud, big downloads."""
    out: list[str] = []
    for path, _old, new in changes:
        if re.fullmatch(r"dub\.(incoming|outgoing)\.enabled", path) and new is True:
            out.append(f"dubbing ({path.split('.')[1]}): the computer's sound is intercepted")
        elif path in ("session.save_transcript", "session.save_audio") and new is True:
            out.append(f"{path}: speech is saved on this computer")
        elif isinstance(new, str) and (new.startswith(("claude", "provider:"))) and \
                (path == "mt.backend" or path.startswith(("lanes.", "mt.refine.", "asr.", "dub."))):
            out.append(f"{path} = {new}: speech goes to a cloud service")
    out += [f"download the model {a['args'].get('name')}" for a in actions if a["name"] == "download_model"]
    return out


# ---------------------------------------------------------------- Claude


def engine_for(cfg: Config) -> str:
    """claude-cli if the official CLI is installed, else claude-api if a key is configured."""
    choice = cfg.ui.assistant_engine
    if choice != "auto":
        return choice
    if shutil.which(cfg.mt.claude_cli.bin):
        return "claude-cli"
    from callsubs.mt.claude_api import api_key

    if api_key(cfg.mt.claude_api):
        return "claude-api"
    raise AgentError("Claude is not available: install and log in to the official claude CLI, or set an "
                     f"Anthropic API key ({cfg.mt.claude_api.key_env})")


async def run_cli(cfg: Config, system: str, message: str, timeout: float = 120.0) -> str:
    from callsubs.mt.claude_cli import system_args

    exe = shutil.which(cfg.mt.claude_cli.bin)
    if exe is None:
        raise AgentError(f"{cfg.mt.claude_cli.bin} not found")
    argv = [exe, "-p", "--output-format", "json", "--model", cfg.ui.assistant_model_cli, "--tools", "",
            "--no-session-persistence", "--safe-mode", "--strict-mcp-config", *system_args(system)]
    p = await proc.spawn(argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                         stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(p.communicate(message.encode()), timeout)
    except TimeoutError as e:
        await proc.terminate(p)
        raise AgentError("Claude did not answer in time") from e
    if p.returncode != 0:
        raise AgentError(f"claude exited with {p.returncode}: {err.decode(errors='replace')[:300]}")
    try:
        data = json.loads(out)
    except ValueError:
        return out.decode(errors="replace")
    if isinstance(data, dict) and data.get("is_error"):
        raise AgentError(str(data.get("result") or "claude reported an error")[:300])
    return str(data.get("result") or "") if isinstance(data, dict) else out.decode(errors="replace")


async def run_api(cfg: Config, system: str, message: str) -> str:
    import anthropic

    from callsubs.mt.claude_api import api_key

    key = api_key(cfg.mt.claude_api)
    if not key:
        raise AgentError(f"no Anthropic API key ({cfg.mt.claude_api.key_env})")
    client = anthropic.AsyncAnthropic(api_key=key, max_retries=1, timeout=90.0)
    try:
        r = await client.messages.create(model=cfg.ui.assistant_model_api, max_tokens=2000, system=system,
                                         messages=[{"role": "user", "content": message}])
    except anthropic.APIError as e:
        raise AgentError(f"Anthropic API: {e}") from e
    finally:
        await client.close()
    return "".join(getattr(b, "text", "") for b in r.content)


async def ask(request: str, cfg: Config, history: list[tuple[str, str]] | None = None,
              runner: Runner | None = None, diag: dict[str, Any] | None = None) -> Result:
    """Claude's plan for ``request``, applied to a copy of ``cfg`` and validated (one retry with the error)."""
    if runner is None:
        engine = engine_for(cfg)

        async def runner(system: str, message: str) -> str:
            return await (run_cli(cfg, system, message) if engine == "claude-cli" else run_api(cfg, system, message))

    error = ""
    for attempt in (1, 2):
        text = await runner(SYSTEM, build_message(request, cfg, history, error, diag))
        try:
            plan = parse_plan(text)
            new, changes = apply_plan(cfg, plan)
            return Result(plan, new, changes, sensitive(changes, plan.actions))
        except AgentError as e:
            if attempt == 2:
                raise
            error = str(e)
            log.info("plan rejected, asking again", error=error)
    raise AgentError("unreachable")


def describe(changes: list[tuple[str, Any, Any]]) -> list[str]:
    return [f"{p}: {json.dumps(o, ensure_ascii=False)} → {json.dumps(n, ensure_ascii=False)}" for p, o, n in changes]


def config_path_hint() -> Path:
    from callsubs import paths

    return paths.config_file()
