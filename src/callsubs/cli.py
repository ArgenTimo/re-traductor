"""Command line interface (docs/CONFIG.md §1)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

from callsubs import logs
from callsubs.config import Config, load_config, nest

app = typer.Typer(add_completion=False, no_args_is_help=True, help="CallSubs — live translated subtitles for calls")
ctl_app = typer.Typer(no_args_is_help=True, help="Control a running session")
models_app = typer.Typer(no_args_is_help=True, help="Manage models")
bench_app = typer.Typer(no_args_is_help=True, help="Benchmarks")
app.add_typer(ctl_app, name="ctl")
app.add_typer(models_app, name="models")
app.add_typer(bench_app, name="bench")
sessions_app = typer.Typer(no_args_is_help=True, help="Saved sessions (session.save_transcript): list, export")
app.add_typer(sessions_app, name="sessions")

ConfigOpt = Annotated[Path | None, typer.Option("--config", help="config.toml path", dir_okay=False)]
VerboseOpt = Annotated[bool, typer.Option("-v", "--verbose", help="DEBUG logging")]


def _load(config: Path | None, overrides: dict[str, Any] | None = None, verbose: bool = False) -> Config:
    try:
        cfg = load_config(config, nest(overrides or {}))
    except Exception as e:  # pydantic ValidationError, TOML errors, missing file
        typer.echo(f"config error: {e}", err=True)
        raise typer.Exit(2) from e
    if verbose:
        cfg.logging.level = "DEBUG"
    logs.setup(cfg.logging.level, cfg.logging.log_text)
    return cfg


@app.command()
def start(
    their: Annotated[str | None, typer.Option(help="their language (incoming source)")] = None,
    mine: Annotated[str | None, typer.Option(help="my language")] = None,
    no_outgoing: Annotated[bool, typer.Option("--no-outgoing", help="do not capture the microphone")] = False,
    no_incoming: Annotated[bool, typer.Option("--no-incoming", help="do not capture the speakers")] = False,
    translator: Annotated[str | None, typer.Option(help="auto|local|claude-cli|claude-api|hybrid|none")] = None,
    scope: Annotated[str | None, typer.Option(help="line|sentence|utterance|turn|all")] = None,
    no_assist: Annotated[bool, typer.Option("--no-assist", help="no reply suggestions")] = False,
    asr: Annotated[str | None, typer.Option(help="auto|sherpa-nemotron|nemo-gpu|whisper-chunked")] = None,
    incoming_source: Annotated[str | None, typer.Option(help="default|app:<name>|<node>")] = None,
    mic: Annotated[str | None, typer.Option(help="default|<node>")] = None,
    overlay: Annotated[str | None, typer.Option(help="auto|layershell|x11")] = None,
    no_tray: Annotated[bool, typer.Option("--no-tray", help="no tray icon (the control panel has its own)")] = False,
    chat_panel: Annotated[bool, typer.Option(
        "--chat-panel", help="conversation panel instead of the subtitles at the bottom")] = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Start capturing, recognising, translating and showing subtitles."""
    overrides: dict[str, Any] = {
        "session.their": their,
        "session.mine": mine,
        "session.outgoing_enabled": False if no_outgoing else None,
        "session.incoming_enabled": False if no_incoming else None,
        "mt.backend": translator,
        "asr.backend": asr,
        "audio.incoming_source": incoming_source,
        "audio.mic": mic,
        "overlay.backend": overlay,
        "overlay.incoming.scope": scope,
        "assist.enabled": False if no_assist else None,
        "chat.enabled": True if chat_panel else None,
    }
    cfg = _load(config, overrides, verbose)
    from callsubs.app import run

    raise typer.Exit(run(cfg, config, tray=not no_tray))


@app.command()
def gui(config: ConfigOpt = None, verbose: VerboseOpt = False) -> None:
    """Control panel: on/off switch, start-up progress, session text and all settings."""
    _load(config, None, verbose)
    from callsubs.gui.panel import run_panel

    raise typer.Exit(run_panel(config))


def _ctl_quiet(msg: dict[str, Any]) -> dict[str, Any] | None:
    """The running session's answer, or None if there is none (no error output)."""
    from callsubs.ipc import ControlError, control_request

    try:
        reply = control_request(msg)
    except ControlError:
        return None
    return reply if reply.get("ok", False) else None


def _ctl(msg: dict[str, Any]) -> None:
    from callsubs.ipc import ControlError, control_request

    try:
        reply = control_request(msg)
    except ControlError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    if not reply.get("ok", False):
        typer.echo(reply.get("error", "error"), err=True)
        raise typer.Exit(1)
    data = {k: v for k, v in reply.items() if k != "ok"}
    if data:
        typer.echo(json.dumps(data, ensure_ascii=False, indent=1))


LaneArg = Annotated[str, typer.Argument(help="incoming|outgoing")]


def _lane(lane: str) -> str:
    if lane not in ("incoming", "outgoing"):
        typer.echo("lane must be incoming or outgoing", err=True)
        raise typer.Exit(2)
    return lane


@ctl_app.command("toggle")
def ctl_toggle(lane: LaneArg) -> None:
    """Show/hide a lane."""
    _ctl({"cmd": "toggle", "lane": _lane(lane)})


@ctl_app.command("show")
def ctl_show(lane: LaneArg) -> None:
    _ctl({"cmd": "show", "lane": _lane(lane)})


@ctl_app.command("hide")
def ctl_hide(lane: LaneArg) -> None:
    _ctl({"cmd": "hide", "lane": _lane(lane)})


@ctl_app.command("share-mode")
def ctl_share_mode(state: Annotated[str, typer.Argument(help="on|off|toggle")] = "toggle") -> None:
    """Screen-sharing preset (OVERLAY §4)."""
    if state not in ("on", "off", "toggle"):
        typer.echo("state must be on, off or toggle", err=True)
        raise typer.Exit(2)
    _ctl({"cmd": "share_mode", "arg": state})


@ctl_app.command("hide-all")
def ctl_hide_all(state: Annotated[str, typer.Argument(help="on|off|toggle")] = "toggle") -> None:
    """Hide every overlay (screen sharing, screenshots, recordings); again to restore."""
    _ctl({"cmd": "hide_all", "arg": state})


@ctl_app.command("scope")
def ctl_scope(
    scope: Annotated[str, typer.Argument(help="line|sentence|utterance|turn|all|next")] = "next",
    lane: Annotated[str | None, typer.Option(help="incoming|outgoing (default: both)")] = None,
) -> None:
    """How much text a lane shows: last sentence, since the last pause, or the whole turn."""
    _ctl({"cmd": "scope", "arg": scope, **({"lane": _lane(lane)} if lane else {})})


@ctl_app.command("broadcast")
def ctl_broadcast(state: Annotated[str, typer.Argument(help="on|off|toggle")] = "toggle") -> None:
    """The broadcast window: a copy of the film window with the viewers' subtitles (share it)."""
    _ctl({"cmd": "broadcast", "arg": state})


@ctl_app.command("chat")
def ctl_chat(state: Annotated[str, typer.Argument(help="on|off|toggle")] = "toggle") -> None:
    """Conversation panel: everyone's speech in my language in a side window (the bottom subtitles hide)."""
    _ctl({"cmd": "chat", "arg": state})


@ctl_app.command("chat-share-out")
def ctl_chat_share_out(state: Annotated[str, typer.Argument(help="on|off|toggle")] = "toggle") -> None:
    """Conversation panel: show my translated speech to the other side (broadcast window / shared screen)."""
    _ctl({"cmd": "chat_share_out", "arg": state})


@ctl_app.command("chat-share")
def ctl_chat_share(mode: Annotated[str, typer.Argument(help="off|subtitles|mirror|theirs")] = "off") -> None:
    """Conversation panel: what the other side sees — nothing, my speech as subtitles, this window, or a
    copy of it in their language (for this session)."""
    _ctl({"cmd": "chat_share", "arg": mode})


@ctl_app.command("move-mode")
def ctl_move_mode(state: Annotated[str, typer.Argument(help="on|off|toggle")] = "toggle") -> None:
    """Drag the subtitles with the mouse (positions are remembered)."""
    _ctl({"cmd": "move_mode", "arg": state})


@ctl_app.command("speaker-name")
def ctl_speaker_name(speaker: Annotated[int, typer.Argument(help="voice number (1, 2, …)")],
                     name: Annotated[str, typer.Argument(help="empty: back to the number")] = "",
                     lane: Annotated[str, typer.Option(help="incoming|outgoing")] = "incoming") -> None:
    """Name a speaker for this session ("Voice 2" → "Anna")."""
    _ctl({"cmd": "speaker_name", "lane": lane, "speaker": speaker, "name": name})


@ctl_app.command("assist")
def ctl_assist(state: Annotated[str, typer.Argument(help="on|off|toggle")] = "toggle") -> None:
    """Reply suggestions (local LLM, shown only to you)."""
    _ctl({"cmd": "assist", "arg": state})


@ctl_app.command("pause")
def ctl_pause() -> None:
    _ctl({"cmd": "pause"})


@ctl_app.command("resume")
def ctl_resume() -> None:
    _ctl({"cmd": "resume"})


@ctl_app.command("quit")
def ctl_quit() -> None:
    _ctl({"cmd": "quit"})


@ctl_app.command("status")
def ctl_status() -> None:
    _ctl({"cmd": "status"})


@ctl_app.command("stats")
def ctl_stats() -> None:
    """p50/p95 latencies per stage."""
    _ctl({"cmd": "stats"})


@app.command()
def doctor(
    setup_echo_cancel: Annotated[
        bool, typer.Option("--setup-echo-cancel", help="write PipeWire echo-cancel drop-in (asks first)")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="machine-readable output")] = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Check the environment and print concrete fixes."""
    cfg = _load(config, None, verbose)
    from callsubs.doctor import run_doctor

    raise typer.Exit(run_doctor(cfg, setup_echo_cancel=setup_echo_cancel, as_json=as_json))


@models_app.command("list")
def models_list() -> None:
    """Registry and install state."""
    from callsubs import models

    for name, spec in models.REGISTRY.items():
        state = "installed" if models.is_installed(name) else "-"
        mark = "*" if spec.default else " "
        typer.echo(f"{mark} {name:<26} {spec.kind:<4} {spec.size_mb:>6} MB  {state:<9}  {spec.description}")
    typer.echo("\n* = part of the default CPU set")


def _progress(name: str, done: int, total: int) -> None:
    if total and sys.stderr.isatty():
        sys.stderr.write(f"\r  {name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB")
        if done >= total:
            sys.stderr.write("\n")
        sys.stderr.flush()


@models_app.command("download")
def models_download(
    names: Annotated[
        list[str] | None, typer.Argument(help="models (default: default set + llama-server if missing)")
    ] = None,
    force: Annotated[bool, typer.Option(help="re-download even if present")] = False,
) -> None:
    """Download models with resume and sha256 verification."""
    from callsubs import models

    logs.setup("INFO")
    todo = list(names or models.default_models())
    if not names and models.llama_server_bin() is None:
        todo.append("llama-server")
    unknown = [n for n in todo if n not in models.REGISTRY]
    if unknown:
        typer.echo(f"unknown model(s): {', '.join(unknown)}; see `callsubs models list`", err=True)
        raise typer.Exit(2)
    failed = 0
    for name in todo:
        typer.echo(f"→ {name}")
        try:
            models.download(name, progress=_progress, force=force)
        except Exception as e:
            failed += 1
            typer.echo(f"  failed: {e}", err=True)
    raise typer.Exit(1 if failed else 0)


@models_app.command("verify")
def models_verify(names: Annotated[list[str] | None, typer.Argument()] = None) -> None:
    """Re-hash installed files against models.lock.json."""
    from callsubs import models

    bad = 0
    for name in names or [n for n in models.REGISTRY if models.is_installed(n)]:
        res = models.verify(name)
        bad += sum(v in ("missing", "mismatch") for v in res.values())
        typer.echo(f"{name}: " + ", ".join(f"{f}={v}" for f, v in res.items()))
    raise typer.Exit(1 if bad else 0)


@models_app.command("path")
def models_path(name: Annotated[str | None, typer.Argument()] = None) -> None:
    """Print the models directory (or one model's directory)."""
    from callsubs import models, paths

    typer.echo(str(models.model_dir(name) if name else paths.models_dir()))


@bench_app.command("asr")
def bench_asr(
    lang: Annotated[str | None, typer.Option(help="only this fixture language")] = None,
    realtime: Annotated[bool, typer.Option(help="feed audio at 1x speed")] = False,
    config: ConfigOpt = None,
) -> None:
    """WER, RTF and latency of the ASR backend on tests/fixtures (single and dual lane)."""
    cfg = _load(config)
    from callsubs.bench import bench_asr as run

    raise typer.Exit(run(cfg, lang=lang, realtime=realtime))


@bench_app.command("mt")
def bench_mt(
    lang: Annotated[str | None, typer.Option(help="source language of phrases (en|ru)")] = None,
    n: Annotated[int, typer.Option(help="phrases per direction")] = 200,
    config: ConfigOpt = None,
) -> None:
    """Translation latency (first/last token) per backend and local-vs-Claude difference."""
    cfg = _load(config)
    from callsubs.bench import bench_mt as run

    raise typer.Exit(run(cfg, lang=lang, n=n))


@bench_app.command("e2e")
def bench_e2e(
    lang: Annotated[str | None, typer.Option(help="incoming fixture language")] = None,
    realtime: Annotated[bool, typer.Option(help="play fixtures into a null sink in real time")] = False,
    config: ConfigOpt = None,
) -> None:
    """Whole pipeline: speech onset → first translated text, speech end → final."""
    cfg = _load(config)
    from callsubs.bench import bench_e2e as run

    raise typer.Exit(run(cfg, lang=lang, realtime=realtime))


@app.command("share-detect")
def share_detect(
    titles: Annotated[bool, typer.Option("--titles", help="print all window titles (to write a pattern)")] = False,
    config: ConfigOpt = None,
) -> None:
    """Is screen sharing detected right now? (the indicator window of Chrome/Firefox/Zoom)"""
    cfg = _load(config)
    from callsubs import sharewatch

    pats = sharewatch.compile_patterns(cfg.share_mode.detect_patterns)
    all_titles = sharewatch.x11_titles()
    hits = [t for t in all_titles if any(p.search(t) for p in pats)]
    cast = sharewatch.pipewire_screencast()
    typer.echo(f"sharing detected: {bool(hits) or cast}" + ("  (PipeWire screencast)" if cast else ""))
    for t in hits:
        typer.echo(f"  matched window: {t}")
    if titles:
        typer.echo("window titles:")
        for t in all_titles:
            typer.echo(f"  {t}")


@app.command()
def transcribe(
    file: Annotated[Path, typer.Argument(help="a WAV file")],
    lang: Annotated[str, typer.Option(help="language spoken in it, or auto")] = "auto",
    config: ConfigOpt = None,
) -> None:
    """Print what is said in a WAV file (CPU recognition; used by voice calibration)."""
    cfg = _load(config, nest({"session.their": lang, "asr.device": "cpu", "session.outgoing_enabled": False}))
    from callsubs.asr import create, select
    from callsubs.tts.base import resample
    from callsubs.voice_profiles import read_wav

    pcm, rate = read_wav(file)
    pcm = resample(pcm, rate, 16000)
    choice = select(cfg, "incoming")
    asr = create(cfg, "incoming", choice, 2)
    for i in range(0, len(pcm), 3200):
        asr.accept(pcm[i:i + 3200])
        asr.poll()
    asr.accept(np.zeros(16000, dtype=np.float32))
    asr.poll()
    typer.echo(asr.finalize().strip())
    os._exit(0)  # no teardown of native runtimes (DL-26)


@app.command()
def devices(as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    """Output/input devices and applications currently playing audio."""
    from callsubs.audio.devices import list_devices_sync

    devs = list_devices_sync()
    if as_json:
        typer.echo(json.dumps(devs.as_dict(), ensure_ascii=False, indent=1))
        return
    typer.echo(f"default sink:   {devs.default_sink}\ndefault source: {devs.default_source}\n")
    typer.echo("Outputs (sinks):")
    for d in devs.sinks:
        typer.echo(f"  {d.name}  — {d.description}")
    typer.echo("Inputs (sources):")
    for d in devs.sources:
        typer.echo(f"  {d.name}  — {d.description}")
    typer.echo("Playing applications (use --incoming-source app:<name>):")
    for a in devs.apps:
        typer.echo(f"  {a.app_name}  — {a.media_name}  [serial {a.serial}]")


def main() -> None:
    code = 0
    try:
        app()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    from callsubs.asr import sherpa_nemotron

    if sherpa_nemotron.used_cuda:
        # onnxruntime-CUDA aborts ("double free or corruption") when the GC destroys its session
        # after the CUDA libraries were unloaded at interpreter exit: leave without finalisation
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    raise SystemExit(code)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- saved sessions (DL-87)


def _session_path(session: str) -> Path:
    from callsubs.export import sessions
    from callsubs.sessionlog import sessions_dir

    found = sessions()
    if session in ("latest", "last", ""):
        if not found:
            raise typer.BadParameter("no saved sessions (turn on session.save_transcript)")
        return found[0]
    p = sessions_dir() / session
    if "/" in session or not (p / "transcript.jsonl").is_file():
        raise typer.BadParameter(f"no such session: {session} (see: callsubs sessions list)")
    return p


@sessions_app.command("list")
def sessions_list() -> None:
    """Saved sessions, newest first: id, phrases, languages."""
    from callsubs.export import load, sessions

    for p in sessions():
        start, entries = load(p, ("incoming", "outgoing"))
        print(f"{p.name}  {len(entries):4d} phrases  {start.get('their', '?')} -> {start.get('mine', '?')}")


@sessions_app.command("export")
def sessions_export(
    session: Annotated[str, typer.Argument(help="session id or 'latest'")] = "latest",
    fmt: Annotated[str, typer.Option("--format", "-f", help="srt | vtt | txt | md")] = "srt",
    lane: Annotated[str, typer.Option(help="incoming | outgoing | all")] = "incoming",
    text: Annotated[str, typer.Option(help="translation | original | both (default: srt/vtt translation, "
                                           "txt/md both)")] = "",
    no_speakers: Annotated[bool, typer.Option("--no-speakers", help="no [Voice N] in subtitles")] = False,
    out: Annotated[Path | None, typer.Option("--out", "-o", help="file to write (default: stdout)")] = None,
) -> None:
    """Export a session as subtitles (srt, vtt) or a transcript with times, speakers and questions (txt, md)."""
    from callsubs.export import FORMATS, export

    if fmt not in FORMATS:
        raise typer.BadParameter(f"format: {', '.join(FORMATS)}")
    lanes = ("incoming", "outgoing") if lane == "all" else (lane,)
    if lanes[0] not in ("incoming", "outgoing") or text not in ("", "translation", "original", "both"):
        raise typer.BadParameter("lane: incoming | outgoing | all; text: translation | original | both")
    body = export(_session_path(session), fmt, lanes, text or None, not no_speakers)  # type: ignore[arg-type]
    if out is None:
        sys.stdout.write(body)
    else:
        out.write_text(body, encoding="utf-8")
        print(f"→ {out}")


@app.command()
def ask(
    request: Annotated[str, typer.Argument(help="what you want, in your own words")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="apply without asking (also sound interception, "
                                                          "saving speech, cloud services)")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="only show what would change")] = False,
    config: Annotated[Path | None, typer.Option(help="config file")] = None,
) -> None:
    """Claude console: say what you want; Claude changes the settings (and a running session) for you."""
    import asyncio

    from callsubs import agent
    from callsubs.config import save_config

    cfg = load_config(config)
    status = _ctl_quiet({"cmd": "status"})
    diag = agent.diagnostics(cfg, status, _ctl_quiet({"cmd": "stats"}) if status else None, agent.system_check(cfg))
    try:
        res = asyncio.run(agent.ask(request, cfg, diag=diag))
    except agent.AgentError as e:
        print(f"Claude console: {e}", file=sys.stderr)
        raise typer.Exit(1) from e
    print(res.plan.reply)
    for line in agent.describe(res.changes):
        print("  " + line)
    for a in res.plan.actions:
        print(f"  action: {a['name']} {json.dumps(a['args']) if a['args'] else ''}".rstrip())
    if dry_run or (not res.changes and not res.plan.actions):
        return
    if res.sensitive and not yes:
        print("Needs your confirmation:\n  " + "\n  ".join(res.sensitive))
        if not typer.confirm("Apply?", default=False):
            raise typer.Exit(1)
    if res.changes:
        print(f"→ {save_config(res.config, config)}")
        _ctl_quiet({"cmd": "reload"})
    for a in res.plan.actions:
        _run_action(a)


def _run_action(a: dict[str, Any]) -> None:
    """Actions of the Claude console from the terminal: through the running session's control socket."""
    name, args = a["name"], a.get("args") or {}
    msg = {"subtitles_on": {"cmd": "resume"}, "subtitles_off": {"cmd": "pause"},
           "broadcast_on": {"cmd": "broadcast", "arg": "on"}, "broadcast_off": {"cmd": "broadcast", "arg": "off"},
           "share_mode_on": {"cmd": "share_mode", "arg": "on"}, "share_mode_off": {"cmd": "share_mode", "arg": "off"},
           "move_mode_on": {"cmd": "move_mode", "arg": "on"}, "move_mode_off": {"cmd": "move_mode", "arg": "off"},
           "chat_on": {"cmd": "chat", "arg": "on"}, "chat_off": {"cmd": "chat", "arg": "off"},
           "preview": {"cmd": "preview"}, "dub_test": {"cmd": "dub_test", "lane": args.get("lane", "incoming")},
           }.get(name)
    if msg is not None:
        if name == "subtitles_on" and _ctl_quiet({"cmd": "status"}) is None:
            print("  subtitles_on: start them with `callsubs start` or the switch in the panel")
            return
        _ctl_quiet(msg)
    elif name == "download_model":
        from callsubs import models

        models.download(str(args.get("name")))
    elif name == "apply_recommended":
        print("  apply_recommended: in the panel → System → Apply the recommended settings")

