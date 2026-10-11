"""``callsubs doctor`` — environment checks with concrete fixes (FR-4, AUDIO §7).

Every check yields ok / warn / fail and, when not ok, the command(s) to fix it for the
detected distribution family (Debian/Ubuntu, Fedora, Arch). ``--setup-echo-cancel`` writes a
PipeWire drop-in only after an explicit confirmation and never restarts PipeWire itself.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from callsubs import models, paths
from callsubs.config import Config
from callsubs.proc import no_console

DISTRO_PKGS: dict[str, dict[str, str]] = {
    "debian": {
        "pipewire": "sudo apt install pipewire-pulse pipewire-bin pulseaudio-utils",
        "layershell": "sudo apt install libgtk4-layer-shell0 gir1.2-gtk4layershell-1.0 gir1.2-gtk-4.0 "
                      "libgirepository-2.0-dev libcairo2-dev && uv sync --extra layershell   "
                      "(Ubuntu < 24.10: build gtk4-layer-shell from source, see scripts/install-system-deps.sh)",
        "vulkan": "sudo apt install vulkan-tools mesa-vulkan-drivers",
        "qt": "sudo apt install libxcb-cursor0",
        "llama": "callsubs models download llama-server",
    },
    "fedora": {
        "pipewire": "sudo dnf install pipewire-pulseaudio pipewire-utils pulseaudio-utils",
        "layershell": "sudo dnf install gtk4-layer-shell gobject-introspection-devel cairo-gobject-devel "
                      "&& uv sync --extra layershell",
        "vulkan": "sudo dnf install vulkan-tools mesa-vulkan-drivers",
        "qt": "sudo dnf install xcb-util-cursor",
        "llama": "sudo dnf install llama-cpp   # or: callsubs models download llama-server",
    },
    "windows": {
        "pipewire": "",
        "layershell": "",
        "vulkan": "install the latest graphics driver from your GPU vendor (it brings Vulkan)",
        "qt": "",
        "llama": "callsubs models download llama-server",
        "cable": "install the free VB-Audio Virtual Cable: https://vb-audio.com/Cable/ (then restart Windows)",
    },
    "macos": {
        "pipewire": "",
        "layershell": "",
        "vulkan": "",
        "qt": "",
        "llama": "callsubs models download llama-server",
        "cable": "install the free BlackHole 2ch: https://existential.audio/blackhole/  or  "
                 "brew install --cask blackhole-2ch",
    },
    "arch": {
        "pipewire": "sudo pacman -S pipewire pipewire-pulse libpulse",
        "layershell": "sudo pacman -S gtk4-layer-shell python-gobject && uv sync --extra layershell",
        "vulkan": "sudo pacman -S vulkan-tools vulkan-radeon   # or vulkan-intel / nvidia-utils",
        "qt": "sudo pacman -S xcb-util-cursor",
        "llama": "callsubs models download llama-server   # or AUR: llama.cpp-vulkan",
    },
}

ECHO_CANCEL_CONF = """# Written by `callsubs doctor --setup-echo-cancel`. Delete this file to undo.
# Creates "Echo-Cancel Source": pick it as the microphone in CallSubs (--mic echo-cancel-source)
# and, ideally, in the call application too.
context.modules = [
  { name = libpipewire-module-echo-cancel
    args = {
      library.name  = aec/libspa-aec-webrtc
      monitor.mode  = true
      capture.props = { node.name = "callsubs_ec_capture" node.passive = true }
      source.props  = { node.name = "echo-cancel-source" node.description = "Echo-Cancel Source" }
      sink.props    = { node.name = "echo-cancel-sink" node.description = "Echo-Cancel Sink" }
      playback.props = { node.passive = true }
    }
  }
]
"""


@dataclass
class Check:
    area: str
    name: str
    status: str  # ok | warn | fail
    detail: str = ""
    fix: list[str] = field(default_factory=list)


def distro_family() -> str:
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    try:
        text = Path("/etc/os-release").read_text().lower()
    except OSError:
        return "debian"
    ids = " ".join(ln.split("=", 1)[1].strip('"') for ln in text.splitlines()
                   if ln.startswith(("id=", "id_like=")))
    for fam, keys in (("fedora", ("fedora", "rhel")), ("arch", ("arch", "manjaro", "endeavouros")),
                      ("debian", ("debian", "ubuntu"))):
        if any(k in ids for k in keys):
            return fam
    return "debian"


def _run(cmd: list[str], timeout: float = 5.0) -> tuple[int, str]:
    exe = shutil.which(cmd[0])
    if exe is None:
        return 127, ""
    try:
        p = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=timeout, **no_console())
    except (OSError, subprocess.SubprocessError) as e:
        return 1, str(e)
    return p.returncode, p.stdout + p.stderr


def capture_level(device: str, seconds: float = 2.0, kind: str = "") -> float | None:
    """dBFS of ``seconds`` read from a pulse device with parec — or, on Windows / macOS, from the PortAudio
    worker (``kind`` sink or source, DL-94). None if it failed."""

    if kind:
        from callsubs.proc import module_argv, no_console

        argv = module_argv("callsubs.audio.portio", "capture", "--kind", kind, "--device", device)
        extra = no_console()
    else:
        exe = shutil.which("parec")
        if exe is None:
            return None
        argv = [exe, f"--device={device}", "--format=s16le", "--rate=16000", "--channels=1", "--raw",
                "--latency-msec=20"]
        extra = {}
    try:
        p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **extra)
    except OSError:
        return None
    import threading

    stopper = threading.Timer(seconds, p.terminate)  # read while recording: a Windows pipe holds only ~0.1 s
    stopper.start()
    try:
        data, _ = p.communicate(timeout=seconds + 5)
    except subprocess.TimeoutExpired:
        p.kill()
        data, _ = p.communicate()
    finally:
        stopper.cancel()
    if len(data) < 3200:
        return None
    a = np.frombuffer(data[: len(data) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768
    rms = float(np.sqrt(np.mean(a**2)))
    return 20 * math.log10(rms) if rms > 0 else -120.0


def output_is_headphones(sink: str) -> bool | None:
    """From ``pactl list sinks`` (text output is safe with non-ASCII, unlike -f json)."""
    _code, out = _run(["pactl", "list", "sinks"])
    block = ""
    for chunk in out.split("Sink #"):
        if f"Name: {sink}" in chunk:
            block = chunk.lower()
    if not block:
        return None
    if any(f'form_factor = "{k}"' in block for k in ("headphone", "headset", "hands-free")):
        return True
    for line in block.splitlines():
        if line.strip().startswith("active port:"):
            return "headphone" in line or "headset" in line
    return False


class Doctor:
    def __init__(self, cfg: Config, quick_capture: bool = True, probe_claude: bool = True) -> None:
        self.cfg = cfg
        self.fam = distro_family()
        self.pk = DISTRO_PKGS[self.fam]
        self.checks: list[Check] = []
        self.quick_capture = quick_capture
        self.probe_claude = probe_claude

    def add(self, area: str, name: str, status: str, detail: str = "", fix: list[str] | None = None) -> None:
        self.checks.append(Check(area, name, status, detail, fix or []))

    # ---------------------------------------------------------------- session / overlay

    def session(self) -> None:
        if not sys.platform.startswith("linux"):
            self.add("overlay", "screen sharing", "ok", "the subtitle windows are left out of screen sharing and "
                     "screenshots by the system (DL-95): share the whole screen if you like")
            return
        from callsubs.overlay.__main__ import choose_backend, find_layer_shell_lib, gi_available

        st = os.environ.get("XDG_SESSION_TYPE", "?")
        de = os.environ.get("XDG_CURRENT_DESKTOP", "?")
        backend, why = choose_backend(self.cfg.overlay.backend)
        self.add("overlay", "session", "ok", f"{st} / {de} → overlay backend {backend} ({why})")
        if st == "wayland" and "gnome" not in de.lower() and backend == "x11":
            fix = []
            if not find_layer_shell_lib():
                fix.append(self.pk["layershell"])
            elif not gi_available():
                fix.append("uv sync --extra layershell")
            self.add("overlay", "layer-shell", "warn", "compositor supports layer-shell but the GTK backend is "
                     "not available; the XWayland window may not stay above fullscreen apps", fix)
        if st == "wayland" and "gnome" in de.lower():
            self.add("overlay", "gnome-wayland", "warn", "GNOME Wayland has no layer-shell: subtitles use an XWayland "
                     "window (may hide behind fullscreen windows). v1.1 adds a GNOME Shell extension.")
        try:
            import PySide6  # noqa: F401
        except ImportError:
            self.add("overlay", "qt", "fail", "PySide6 is not importable", ["uv sync"])
        if backend == "x11" and os.environ.get("DISPLAY"):
            code, out = _run(["ldconfig", "-p"])
            if code == 0 and "libxcb-cursor.so" not in out:
                self.add("overlay", "xcb-cursor", "fail", "Qt xcb needs libxcb-cursor", [self.pk["qt"]])
        if "gnome" in de.lower():
            code, out = _run(["gnome-extensions", "list", "--enabled"])
            if code == 0 and "appindicator" not in out.lower():
                self.add("overlay", "tray", "warn", "GNOME shows tray icons only with the AppIndicator extension",
                         ["sudo apt install gnome-shell-extension-appindicator && "
                          "gnome-extensions enable ubuntu-appindicators@ubuntu.com"
                          if self.fam == "debian" else "install the 'AppIndicator and KStatusNotifierItem Support' "
                          "extension from extensions.gnome.org"])
        self.add("overlay", "screen sharing", "ok", "share the call app WINDOW (not the screen) to keep subtitles out "
                 "of the stream; with two monitors `ctl share-mode` moves incoming to the other one (DESIGN §7)")

    def hotkeys(self) -> None:
        from callsubs.hotkeys import ACTIONS, CTL_COMMANDS

        if sys.platform == "win32":
            self.add("hotkeys", "global shortcuts", "ok", "Windows RegisterHotKey: " + ", ".join(
                getattr(self.cfg.hotkeys, a) for a in ACTIONS))
            return
        if sys.platform == "darwin":
            self.add("hotkeys", "global shortcuts", "ok", "macOS hot keys (registered by the subtitle windows; "
                     "Ctrl is the Control key, Alt is Option, Super is Command)")
            return

        code, out = _run(["busctl", "--user", "introspect", "org.freedesktop.portal.Desktop",
                          "/org/freedesktop/portal/desktop"])
        portal = code == 0 and "org.freedesktop.portal.GlobalShortcuts" in out
        x11 = os.environ.get("XDG_SESSION_TYPE") == "x11" and bool(os.environ.get("DISPLAY"))
        if portal:
            self.add("hotkeys", "global shortcuts", "ok",
                     "XDG GlobalShortcuts portal (confirm the dialog on first start)")
        elif x11:
            from callsubs.hotkeys import x11_conflicts

            bindings = {a: getattr(self.cfg.hotkeys, a) for a in ACTIONS}
            taken = x11_conflicts(bindings)
            free = [f"{bindings[a]}" for a in ACTIONS if a not in taken]
            self.add("hotkeys", "global shortcuts", "ok", "X11: XGrabKey " + ", ".join(free))
            for a in taken:
                self.add("hotkeys", a, "warn", f"{bindings[a]} is already taken by another program",
                         [f"[hotkeys] {a} = \"<Ctrl><Alt><Shift>{bindings[a].split('>')[-1]}\"  # in config.toml, "
                          f"or use: {CTL_COMMANDS[a]}"])
        else:
            fix = [f"bind '{CTL_COMMANDS[a]}' to {getattr(self.cfg.hotkeys, a)} in your desktop's keyboard settings"
                   for a in ACTIONS]
            if "gnome" in os.environ.get("XDG_CURRENT_DESKTOP", "").lower():
                fix.append("GNOME: Settings → Keyboard → View and Customize Shortcuts → Custom Shortcuts")
            self.add("hotkeys", "global shortcuts", "warn", "no GlobalShortcuts portal and not X11", fix)

    # ---------------------------------------------------------------- audio

    def audio_port(self) -> None:
        """Windows / macOS (DL-94): PortAudio devices and the virtual cable."""
        from callsubs.audio import portio

        try:
            b = portio.backend()
            devs = b.devices()
        except Exception as e:
            self.add("audio", "sound library", "fail", f"cannot open the sound system: {e}",
                     ["reinstall CallSubs"])
            return
        out, mic = b.default_output(), b.default_input()
        b.close()
        self.add("audio", "output", "ok" if out else "fail", out.name if out else "no output device")
        self.add("audio", "microphone", "ok" if mic else "warn", mic.name if mic else "no microphone")
        cable = portio.virtual_pair(devs)
        dub = any(self.cfg.dub.lane(ln).enabled for ln in ("incoming", "outgoing"))
        if sys.platform == "darwin":
            self.add("audio", "computer sound", "ok" if cable else "fail",
                     f"through {cable[0].name}" if cable else "macOS cannot record what the speakers play without "
                     "a virtual device: subtitles of videos and calls need BlackHole",
                     [] if cable else [self.pk["cable"]])
        else:
            self.add("audio", "computer sound", "ok", "WASAPI loopback (no driver needed for subtitles)")
            self.add("audio", "virtual cable", "ok" if cable else ("warn" if dub else "ok"),
                     cable[0].name if cable else "not installed: needed only for dubbing",
                     [] if cable else [self.pk["cable"]])
        if self.quick_capture and mic is not None:
            lvl = capture_level("default", kind="source")
            if lvl is None:
                self.add("audio", "microphone level", "fail", "cannot record the microphone",
                         ["Windows: Settings → Privacy → Microphone; macOS: System Settings → Privacy & Security "
                          "→ Microphone — allow CallSubs"])
            else:
                self.add("audio", "microphone level", "ok" if lvl > -70 else "warn", f"{lvl:.0f} dBFS")

    def audio(self) -> None:
        if not sys.platform.startswith("linux"):
            self.audio_port()
            return
        code, out = _run(["pactl", "info"])
        if code == 127:
            self.add("audio", "pactl", "fail", "pactl not found", [self.pk["pipewire"]])
            return
        if "PipeWire" in out:
            ver = next((ln.split("on PipeWire")[1].strip(" )") for ln in out.splitlines() if "on PipeWire" in ln), "?")
            self.add("audio", "server", "ok", f"PipeWire {ver}")
        else:
            self.add("audio", "server", "warn", "PulseAudio without PipeWire: capturing a single application "
                     "(app:<name>) is unavailable", [self.pk["pipewire"]])
        tools = [t for t in ("parec", "pw-record") if shutil.which(t)]
        if not tools:
            self.add("audio", "capture tools", "fail", "neither parec nor pw-record", [self.pk["pipewire"]])
            return
        self.add("audio", "capture tools", "ok", ", ".join(tools))
        sink = _run(["pactl", "get-default-sink"])[1].strip()
        source = _run(["pactl", "get-default-source"])[1].strip()
        from callsubs.audio.routing import parse_sinks, pick_real_sink

        devices = parse_sinks(_run(["pactl", "list", "sinks"])[1])
        real = pick_real_sink(sink, devices) if devices else sink
        if real and real != sink:
            self.add("audio", "default output", "warn",
                     f"'{sink}' is a virtual output (another app's?), not a device: subtitles still work; dubbing "
                     f"plays into '{real}'. If you hear nothing, choose your headphones as the output in the "
                     "sound settings", ["pactl set-default-sink " + real])
        if self.quick_capture and "parec" in tools:
            for label, dev, what in (("output monitor", "@DEFAULT_MONITOR@", sink), ("microphone", "@DEFAULT_SOURCE@",
                                                                                     source)):
                lvl = capture_level(dev)
                if lvl is None:
                    self.add("audio", label, "fail", f"cannot read {dev} ({what})", ["callsubs devices"])
                elif lvl < -70:
                    self.add("audio", label, "warn", f"{what}: silence ({lvl:.0f} dBFS) during the 2 s test — fine if "
                             "nothing is playing / nobody is talking")
                else:
                    self.add("audio", label, "ok", f"{what}: {lvl:.0f} dBFS")
        mods = _run(["pactl", "list", "short", "modules"])[1] + _run(["pactl", "list", "short", "sources"])[1]
        has_ec = "echo-cancel" in mods
        headphones = bool(output_is_headphones(sink))
        if has_ec:
            self.add("audio", "echo cancel", "ok", "echo-cancel source present (use --mic echo-cancel-source)")
        else:
            self.add("audio", "echo cancel", "warn" if not headphones else "ok",
                     "output goes to headphones" if headphones else
                     f"output '{sink}' is a speaker: your microphone will hear the other side — use headphones "
                     "(the bleed filter hides most of it) or set up echo cancellation",
                     [] if headphones else ["callsubs doctor --setup-echo-cancel"])

    # ---------------------------------------------------------------- models / GPU

    def models_and_gpu(self) -> None:
        for name in models.default_models():
            if models.is_installed(name):
                self.add("models", name, "ok", str(models.model_dir(name)))
            else:
                self.add("models", name, "fail", "not downloaded", [f"callsubs models download {name}"])
        binary = models.llama_server_bin(self.cfg.mt.local.server_bin)
        if binary is None:
            self.add("models", "llama-server", "fail", "not found", [self.pk["llama"]])
        else:
            gpu = models.llama_server_has_gpu_backend(binary)
            self.add("models", "llama-server", "ok", f"{binary} ({'GPU build' if gpu else 'CPU build'})")
        code, out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
        if code == 0:
            self.add("gpu", "nvidia", "ok", out.strip())
        elif code != 127:
            msg = out.strip().splitlines()[-1] if out.strip() else "nvidia-smi failed"
            fix = ["reboot (kernel module and userland driver versions differ)"] if "mismatch" in out else []
            self.add("gpu", "nvidia", "warn", msg, fix)
        devs = models.vulkan_devices()
        if not devs and shutil.which("vulkaninfo") is None:
            self.add("gpu", "vulkan", "warn", "vulkaninfo missing: GPU translation not detected", [self.pk["vulkan"]])
        elif devs:
            real = [d for d in devs if "llvmpipe" not in d.lower()]
            if real:
                self.add("gpu", "vulkan", "ok", ", ".join(real))
            else:
                _c, o = _run(["vulkaninfo", "--summary"])
                hint = ["log in on the local seat (GPU access is granted only to the active session)"] \
                    if "Permission denied" in o else [self.pk["vulkan"]]
                self.add("gpu", "vulkan", "warn",
                         "only the software renderer is available: translation runs on CPU", hint)

    def asr(self) -> None:
        from callsubs.asr import select

        try:
            v = importlib.metadata.version("sherpa-onnx")
            import re

            nums = tuple(int(x) for x in re.findall(r"\d+", v.split("+")[0])[:3])
            ok = nums >= (1, 13, 4)
            self.add("asr", "sherpa-onnx", "ok" if ok else "fail", v,
                     [] if ok else ["uv sync --upgrade-package sherpa-onnx"])
        except importlib.metadata.PackageNotFoundError:
            self.add("asr", "sherpa-onnx", "fail", "not installed", ["uv sync"])
        for ln in ("incoming", "outgoing"):
            if not self.cfg.lane_enabled(ln):
                continue
            try:
                ch = select(self.cfg, ln)
                self.add("asr", ln, "ok", f"{ch.backend} on {ch.device} {ch.model or ''} ({ch.reason}), language "
                         f"{self.cfg.lane_langs(ln)[0]}")
            except RuntimeError as e:
                self.add("asr", ln, "fail", str(e), ["callsubs models download"])

    def mt(self) -> None:
        from callsubs.mt import hybrid, languages
        from callsubs.mt.claude_api import api_key
        from callsubs.mt.claude_cli import cli_status

        if self.cfg.mt.backend in ("local", "claude-api"):
            self.add("translation", "claude CLI", "ok", f"not used (translator = {self.cfg.mt.backend})")
            try:
                plan = asyncio.run(hybrid.resolve_mode(self.cfg))
                self.add("translation", "mode", "ok", f"{plan.mode}: {plan.reason}")
            except RuntimeError as e:
                self.add("translation", "mode", "fail", str(e), ["callsubs models download"])
            return
        ok, why = asyncio.run(cli_status(self.cfg.mt.claude_cli.bin))
        if ok and self.probe_claude:
            code, out = _run([self.cfg.mt.claude_cli.bin, "-p", "Reply with: ok", "--model",
                              self.cfg.mt.claude_cli.model, "--tools", "", "--no-session-persistence"], timeout=15)
            ok = code == 0 and "ok" in out.lower()
            why = "test call answered" if ok else f"test call failed or took > 15 s: {out.strip()[:120]}"
        if ok:
            self.add("translation", "claude CLI", "ok", f"{why} (Claude refines finals in hybrid mode)")
        else:
            self.add("translation", "claude CLI", "warn", f"{why}; translation stays fully local",
                     ["npm install -g @anthropic-ai/claude-code && claude   # log in once (optional)"])
        if api_key(self.cfg.mt.claude_api):
            self.add("translation", "Claude API key", "ok", "set (Max plans include monthly API credits)")
        try:
            plan = asyncio.run(hybrid.resolve_mode(self.cfg))
            self.add("translation", "mode", "ok", f"{plan.mode}: {plan.reason}")
        except RuntimeError as e:
            self.add("translation", "mode", "fail", str(e), ["callsubs models download"])
        if self.cfg.mt.local.model.startswith("hy-mt2"):
            for lang in {self.cfg.session.their, self.cfg.session.mine}:
                if not languages.hymt2_supports(lang):
                    self.add("translation", f"language {lang}", "warn", "Hy-MT2 does not support it: use "
                             "--translator claude-cli or claude-api")

    def power(self) -> None:
        if paths.on_battery():
            self.add("system", "power", "warn", "running on battery: CPU and GPU are power-limited, subtitles "
                     "and translation get noticeably slower (measured: translation 0.25 s → 2.6 s)",
                     ["plug in the charger for calls"])
        else:
            self.add("system", "power", "ok", "on mains power")
        from callsubs import hardware as hwm

        hw = hwm.detect()
        t = hwm.tier(hw)
        gpu = f"{hw.nvidia} {hw.vram_mb} MB" if hw.nvidia else "no NVIDIA GPU"
        self.add("system", "hardware", "ok", f"level {t}: {hw.cores} cores, {hw.ram_gb:.0f} GB RAM, {gpu} — "
                 f"{hwm.TIER_NOTES[t]}", ["panel → System → Apply the recommended settings"])

    def misc(self) -> None:
        try:
            paths.ensure_runtime_dir()
            self.add("system", "runtime dir", "ok", str(paths.runtime_dir()))
        except PermissionError as e:
            self.add("system", "runtime dir", "fail", str(e), [f"rm -rf {paths.runtime_dir()} (check who created it)"])
        f = paths.config_file()
        self.add("system", "config", "ok", str(f) if f.is_file() else f"{f} (not created yet — defaults in use)")
        s = self.cfg.session
        if s.save_transcript or s.save_audio:
            from callsubs.sessionlog import sessions_dir

            what = " and ".join(x for x, on in (("speech text", s.save_transcript), ("sound", s.save_audio)) if on)
            self.add("system", "session log", "warn", f"{what} of each session is written to {sessions_dir()} "
                     f"(kept {s.keep_days or 'forever'} days)")

    def run_all(self) -> list[Check]:
        steps: list[Callable[[], None]] = [self.session, self.audio, self.models_and_gpu, self.asr, self.mt,
                                           self.hotkeys, self.power, self.misc]
        for step in steps:
            try:
                step()
            except Exception as e:  # a broken check must not hide the others
                self.add("doctor", step.__name__, "warn", f"check crashed: {e}")
        return self.checks


ICON = {"ok": "✓", "warn": "!", "fail": "✗"}


def write_echo_cancel_dropin(confirm: Callable[[str], bool]) -> int:
    target = paths.config_dir().parent / "pipewire/pipewire.conf.d/60-callsubs-echo-cancel.conf"
    print(f"This writes {target}:\n\n{ECHO_CANCEL_CONF}")
    if target.exists():
        print("(the file already exists and will be overwritten)")
    if not confirm("Write this PipeWire drop-in?"):
        print("nothing changed")
        return 1
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(ECHO_CANCEL_CONF)
    print(f"written. Apply it when no call is running:\n  systemctl --user restart pipewire pipewire-pulse\n"
          f"then start with:  callsubs start --mic echo-cancel-source\nundo:  rm {target}")
    return 0


def run_doctor(cfg: Config, setup_echo_cancel: bool = False, as_json: bool = False) -> int:
    if setup_echo_cancel:
        import typer

        return write_echo_cancel_dropin(lambda q: bool(typer.confirm(q, default=False)))
    checks = Doctor(cfg).run_all()
    if as_json:
        print(json.dumps([asdict(c) for c in checks], ensure_ascii=False, indent=1))
    else:
        area = ""
        for c in checks:
            if c.area != area:
                area = c.area
                print(f"\n[{area}]")
            print(f" {ICON[c.status]} {c.name}: {c.detail}")
            for f in c.fix:
                print(f"     → {f}")
        fails = sum(c.status == "fail" for c in checks)
        warns = sum(c.status == "warn" for c in checks)
        print(f"\n{len(checks)} checks: {fails} failed, {warns} warnings")
    return 1 if any(c.status == "fail" for c in checks) else 0
