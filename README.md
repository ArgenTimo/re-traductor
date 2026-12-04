# CallSubs

Live translated subtitles and voice dubbing for calls, running locally on your computer.

CallSubs listens to the call audio, recognises speech in both directions and translates it, so two people without a shared language can talk over Zoom, Meet, Discord, Telegram or any other call app. Speech recognition and translation run on your own machine by default (CPU or GPU) and nothing leaves it; Claude or other cloud services are used only if you switch them on. The app only reads a copy of the audio and does not change what the call app sends or receives, unless you turn on dubbing.

Russian version of this README: [docs/README.ru.md](docs/README.ru.md).

## How it works

There are two independent lanes, each with its own languages and engines:

```
incoming:  what my speakers play ─► VAD ─► streaming ASR ─► fast MT ─► subtitles for me
                                                       └─► careful MT (whole sentence, with context) ─► replaces the fast text
outgoing:  my microphone ────────► VAD ─► streaming ASR ─► MT ─► subtitles for the other side
                                                                └─► optional TTS into a virtual microphone
```

- **Incoming** captures the system output (or one app, e.g. `--incoming-source app:firefox`), so the other person's speech shows up in my language at the bottom of the screen.
- **Outgoing** captures my microphone and translates into the other person's language. They see it as subtitles when I share my screen, or hear it as synthesised speech through the virtual microphone "CallSubs Microphone".
- Text appears in two passes: a fast translation of the phrase while it is still being said (yellow), then the finished sentence is translated again as a whole with context and replaced in place (light green).
- The core is an asyncio process with no GUI imports. The overlay, the control panel and the conversation window are separate Qt processes that talk to the core over local sockets (127.0.0.1 with a token, or a Unix socket). External tools (`parec`, `pw-record`, `llama-server`, `claude`) are started with `asyncio.create_subprocess_exec` and argument lists, never through a shell.
- If the machine falls behind, the incoming lane keeps priority: the outgoing lane drops its live partial translations first.

### Audio routing guard

Dubbing has to reroute sound: on Linux it loads temporary PipeWire/pipewire-pulse modules (null sinks, a virtual source, loopbacks) and moves the default output; on Windows and macOS it switches the default devices to a virtual cable. Nothing is written to system config files. Before anything changes, the original state is saved to a file, and a small detached guard process (`src/callsubs/audio/guard.py`) watches the core's PID. If the core exits normally it restores the routing itself; if it crashes or is killed, the guard restores the routing from the state file. Either way your speakers and microphone come back as they were.

## Features

- Subtitle overlay that stays on top and lets clicks through, with display modes from one live line to the whole session (`--scope line|sentence|utterance|turn|all`), free placement by mouse, and per-element visibility rules for screen sharing.
- Control panel (`callsubs gui`): on/off switch, first-run model download with progress, languages, session text, every setting, profiles, and presets for a call, a video, or a film watched with a friend.
- Conversation window: a messenger-style side panel instead of bottom subtitles. Each speaker gets a colour, questions are marked, and my own speech is translated back into my language so I can check what the other side read.
- Screen-share handling: a share preset (`Ctrl+Alt+S`) and automatic detection of Chrome, Firefox and Zoom share indicators; a "broadcast" window that shows a copy of the screen without CallSubs windows, with subtitles for the viewer in their language.
- Dubbing: Piper voices (39 voices in 15 languages in the catalogue), an external program, a Python plugin, or any OpenAI-compatible TTS service. Optional zero-shot voice cloning with Qwen3-TTS 0.6B from a 10–20 s sample, installed separately.
- Speaker clustering per lane (WeSpeaker embeddings via sherpa-onnx), question detection from words, punctuation and pitch, and an echo filter that hides my microphone picking up the other side from the speakers. `callsubs doctor --setup-echo-cancel` can set up PipeWire echo cancellation after asking.
- Optional reply suggestions from a local Qwen3-4B model (off with `--no-assist`).
- Claude console: `callsubs ask "bigger subtitles"` or the field in the panel. Claude returns only a JSON plan; the app validates it against the config schema and applies it. Claude gets no tools and never sees speech, keys or files.
- Any stage can be moved to an external service: OpenAI-compatible LLM and ASR endpoints (OpenAI, OpenRouter, DeepSeek, Ollama, LM Studio), DeepL. Keys are kept in private files, not in the config.
- Hardware tiers: the panel detects the machine and picks model sizes; custom models are added in `~/.config/callsubs/models.toml`.
- Interface in 24 languages.

## Models and translation backends

| Stage | Default | Alternatives |
|---|---|---|
| VAD | Silero VAD | |
| ASR | NVIDIA Nemotron 3.5 ASR Streaming via sherpa-onnx (int8 on CPU, fp32 on CUDA) | NeMo on GPU, chunked Whisper (faster-whisper), OpenAI-compatible ASR API |
| MT | Tencent Hy-MT2-1.8B (Q4) in llama.cpp `llama-server` (Vulkan GPU if present, else CPU) | Hy-MT2-7B, TranslateGemma 4B, Claude, OpenAI-compatible LLMs, DeepL |
| TTS | Piper | Qwen3-TTS clone, OpenAI-compatible TTS, external command |

`--translator` picks the MT mode:

| Mode | What it does |
|---|---|
| `local` | Hy-MT2 for both the live and the final translation |
| `hybrid` | local translation shown at once, Claude refines the final sentence in the background |
| `claude-cli` | everything through your installed `claude` CLI (`claude -p`, persistent stream-json process) |
| `claude-api` | Anthropic API with your own `ANTHROPIC_API_KEY` |
| `auto` | `hybrid` if the `claude` CLI is logged in and the local model is present, else `local` |
| `none` | live subtitles in the speaker's language, no translation |

CallSubs never reads Claude's OAuth tokens. It talks to Claude only through the official CLI or with your API key.

Model downloads go to `~/.local/share/callsubs/` and are checked against the SHA-256 sums in `src/callsubs/models.lock.json`.

## Platform support

- **Linux**: the main platform, developed and tested live on Ubuntu 24.04 (GNOME, X11) with PipeWire. Audio is captured with `parec` or `pw-record`. The overlay is a Qt window on X11 and on GNOME Wayland (through XWayland). A GTK4 layer-shell backend for KDE/Sway/Hyprland is written but has not been run. Setup commands for Fedora and Arch are in the scripts but untested on clean systems.
- **Windows and macOS**: beta. Audio uses PyAudioWPatch (WASAPI loopback) on Windows and sounddevice with BlackHole 2ch on macOS; dubbing needs VB-Audio Virtual Cable on Windows. Subtitle windows are excluded from screen capture (`WDA_EXCLUDEFROMCAPTURE` on Windows 10 2004+, `NSWindow.sharingType = none` on macOS; some capture apps on macOS 15+ ignore it). Both are built and tested in CI, but have not been run on real Windows or Mac hardware yet.

On Linux X11 and GNOME an app cannot hide its window from a full-screen share. CallSubs hides or moves the overlay with the share preset, or you share the broadcast window instead of the whole screen.

## Install and run (Linux, from source)

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and PipeWire (or PulseAudio).

```bash
git clone https://github.com/ArgenTimo/re-traductor.git callsubs && cd callsubs
scripts/install-system-deps.sh          # prints the packages for Ubuntu/Fedora/Arch; --yes runs them with sudo
uv sync
uv run callsubs models download         # ~1.8 GB: Silero VAD, Nemotron 3.5 int8, Hy-MT2 1.8B, llama-server
uv run callsubs doctor                  # checks the setup and prints fix commands
```

On an NVIDIA GPU, `scripts/enable-cuda-asr.sh` installs the CUDA build of sherpa-onnx and the fp32 Nemotron model (about 3 GB of CUDA runtime plus 2.5 GB of model); run it again after each `uv sync`. For KDE/Sway/Hyprland: `scripts/install-system-deps.sh --layershell` and `uv sync --extra layershell`.

`scripts/install-desktop.sh` (or `--cuda`) installs `callsubs` into `~/.local/bin` with a menu entry and icon.

```bash
callsubs start --their en --mine ru                  # they speak English, I speak Russian
callsubs start --their en --mine ru --no-outgoing    # listen only, the microphone is not opened
callsubs gui                                         # control panel
callsubs devices                                     # devices and apps that are playing sound
callsubs ctl status | stats                          # running session; per-stage latency p50/p95
```

Hotkeys (GlobalShortcuts portal on KDE, Hyprland and recent GNOME, XGrabKey on X11; `doctor` prints `callsubs ctl …` commands to bind by hand otherwise):

| Keys | Action |
|---|---|
| `Ctrl+Alt+1` / `Ctrl+Alt+2` | show or hide my subtitles / the subtitles for the other side |
| `Ctrl+Alt+S` | screen-share preset |
| `Ctrl+Alt+H` | hide everything, and back |
| `Ctrl+Alt+L` | next display mode |
| `Ctrl+Alt+C` | conversation window instead of subtitles |
| `Ctrl+Alt+P` | pause |
| `Ctrl+Alt+Q` | quit |

Config lives in `~/.config/callsubs/config.toml` (schema in `docs/CONFIG.md`), with `CALLSUBS_*` environment variables and CLI flags on top.

Prebuilt packages: `.github/workflows/release.yml` builds a Windows installer (Inno Setup), a macOS `.dmg` and a single-file Linux `.sh` installer with PyInstaller on tagged releases. See `docs/PACKAGING.md`.

## Privacy

By default nothing goes to the network, and speech text is not written to logs at INFO level or to disk. A session log (text, and optionally the incoming audio) is saved only with `[session] save_transcript = true` / `save_audio = true`, into directories with mode 0700 and files with 0600, and deleted after `keep_days` (14). The microphone is not opened while the outgoing lane is off.

## Tests and benchmarks

```bash
uv sync --extra dev
uv run pytest                     # 396 tests, no models, audio or display needed
uv run pytest -m models           # also: -m pipewire, -m gui, -m claude (calls the real CLI)
uv run ruff check && uv run mypy src   # mypy in strict mode
```

CI runs the test suite on Ubuntu 24.04, Windows 2022 and macOS 14.

Benchmarks use WAV fixtures built from the FLEURS dev set (CC-BY-4.0) by `scripts/make_fixtures.py`; reference transcripts and pause marks are in `tests/fixtures/`. `callsubs bench asr | mt | e2e --realtime` writes results to `bench-results/`, and `scripts/soak.py --minutes 60` runs a long soak test. Results recorded in `docs/PROGRESS.md` (development laptop, under heavy background load from other apps):

| Setup | Command | Result |
|---|---|---|
| GPU: RTX 3070, ASR on CUDA, MT on Vulkan | `callsubs bench e2e --realtime` | incoming: first text p50 0.84 s / p95 1.33 s, final after a pause p50 0.76 s / p95 1.29 s; ASR RTF 0.22 / 0.20 |
| CPU only, ASR without MT, two lanes at once | `callsubs bench asr` | RTF 0.28 at load average 1, 0.38 at load average 17 |
| CPU only, full pipeline, load average 16–18 | `callsubs bench e2e --realtime` | first text p50 3.95 s, final p50 4.35 s (misses the 1.5 s / 1.0 s target) |
| ASR accuracy, Nemotron int8 on CPU | `callsubs bench asr` | WER en 9.5–10.0 %, ru 11.8–13.8 % |
| GPU ASR, 60 min soak | `scripts/soak.py --minutes 60` | RSS +75 MB over 55 min, RTF 0.14–0.21 with no upward trend |

## Status and limitations

- Version 0.1.0, a personal project. Linux is the only platform it has been run on live; Windows and macOS are beta.
- CPU-only machines: the 1.8B translation model is too slow on a busy CPU to meet the latency target above. A GPU (NVIDIA, or AMD/Intel through Vulkan) is recommended.
- On a single monitor with full-screen sharing on Linux, there is no way to keep a lane visible only to me; use the share preset, a second monitor, or share a single window.
- GNOME Wayland has no layer-shell, so the overlay can fall behind full-screen windows. The layer-shell backend for other compositors has not been run.
- Russian WER on read FLEURS speech is 12–15 %, mostly word endings and proper names.
- Speaker clustering is per lane and works on voice embeddings only; it is a first step, not full diarization.
- Profanity bleeping (`docs/BLEEP.md`) is planned and not implemented.

## Stack

Python 3.12, asyncio, uv, sherpa-onnx and onnxruntime, llama.cpp (`llama-server`), PySide6 (Qt), PipeWire/PulseAudio tools, PyAudioWPatch and pycaw on Windows, sounddevice on macOS, python-xlib and dbus-fast on Linux, pydantic, Typer, structlog, httpx, Anthropic SDK, PyInstaller, GitHub Actions. Lint and types: ruff, mypy (strict).

## Documentation

Design and module specs are in `docs/` (in Russian): `DESIGN.md`, `ARCHITECTURE.md`, `TECH_DECISIONS.md`, `AUDIO.md`, `ASR.md`, `TRANSLATION.md`, `OVERLAY.md`, `DUB.md`, `UI.md`, `CONFIG.md`, `SCALING.md`, `TESTING.md`. Progress and measurements are in `docs/PROGRESS.md`, design decisions in `docs/DECISIONS_LOG.md`.

Built with Claude Code as the coding agent, working from the author's specifications in `docs/`.

## License

MIT (see `pyproject.toml`).
