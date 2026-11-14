"""Configuration schema (docs/CONFIG.md §2).

Priority: CLI flags (init kwargs) > env ``CALLSUBS_*`` (nested via ``__``) > config.toml > defaults.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

from callsubs import paths

Lane = Literal["incoming", "outgoing"]
LANES: tuple[Lane, Lane] = ("incoming", "outgoing")

TranslatorName = Literal["auto", "local", "claude-cli", "claude-api", "hybrid", "none"]
Scope = Literal["line", "sentence", "utterance", "turn", "all"]
SCOPES: tuple[Scope, ...] = ("line", "sentence", "utterance", "turn", "all")  # order of `ctl scope next`
ASRName = Literal["auto", "sherpa-nemotron", "nemo-gpu", "whisper-chunked"]
OverlayBackend = Literal["auto", "layershell", "x11"]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


_LANG_RE = re.compile(r"[a-z]{2,3}(-[a-z0-9]{2,8})?")
_PROVIDER_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
ASR_ENGINES = ("default", "auto", "sherpa-nemotron", "whisper-chunked", "nemo-gpu")
FAST_ENGINES = ("default", "auto", "local", "none", "hybrid", "claude-cli", "claude-api")
CAREFUL_ENGINES = ("default", "off", "auto", "local", "assist", "claude-cli", "claude-api")


def provider_ref(engine: str) -> str | None:
    """"provider:<name>" → name."""
    return engine.split(":", 1)[1] if engine.startswith("provider:") else None


def _engine(v: str, allowed: tuple[str, ...]) -> str:
    v = v.strip()
    name = provider_ref(v)
    if v in allowed or (name is not None and _PROVIDER_RE.fullmatch(name)):
        return v
    raise ValueError(f"engine must be one of {', '.join(allowed)} or provider:<name>")


class SessionConfig(_Section):
    their: str = "auto"  # "auto": the speaker's language is detected by the ASR (DL-41)
    mine: str = "ru"
    their_default: str = "en"  # with their = "auto": the language my speech is translated into
    incoming_enabled: bool = True
    outgoing_enabled: bool = True
    save_transcript: bool = False  # session log: recognised text, fast and refined translations, timings
    save_audio: bool = False  # session log: the incoming sound itself (FLAC/WAV next to the transcript)
    keep_days: int = Field(14, ge=0)  # session logs older than this are deleted at start; 0 = keep forever

    @field_validator("their", "mine", "their_default")
    @classmethod
    def _lang(cls, v: str, info: ValidationInfo) -> str:
        v = v.strip().lower()
        if v == "auto" and info.field_name == "their":
            return v
        if not _LANG_RE.fullmatch(v):
            raise ValueError(f"invalid language code: {v!r}")
        return v


class AudioConfig(_Section):
    incoming_source: str = "default"
    mic: str = "default"
    capture_tool: Literal["auto", "parec", "pw-record"] = "auto"
    bleed_filter: bool = True
    mic_gate_dbfs: float = -45.0


class VadConfig(_Section):
    threshold: float = Field(0.5, ge=0.05, le=0.95)
    pause_ms: int = Field(600, ge=100, le=5000)
    sentence_pause_ms: int = Field(350, ge=100, le=5000)  # pause that closes an already finished sentence
    min_speech_ms: int = Field(96, ge=0, le=2000)
    preroll_ms: int = Field(200, ge=0, le=2000)


class SegmentConfig(_Section):
    max_utt_sec: float = Field(12.0, gt=1.0)
    max_words: int = Field(40, ge=5)
    fade_after_sec: float = Field(0.0, ge=0.0)  # silence before the subtitles fade out; 0 = never (DL-40)


class AsrConfig(_Section):
    backend: ASRName = "auto"
    device: Literal["auto", "cpu", "cuda"] = "auto"  # sherpa-nemotron: cuda needs the CUDA wheel + fp32 model
    incoming_model: str = "auto"
    outgoing_model: str = "auto"
    gpu_chunk_ms: int = 160  # chunk on the CUDA backend (cheap there, earlier first words); 0 = as on CPU
    incoming_chunk_ms: int = 320
    outgoing_chunk_ms: int = 320
    threads_incoming: int = Field(4, ge=1, le=64)
    threads_outgoing: int = Field(2, ge=1, le=64)
    late_tail_ms: int = Field(1000, ge=0, le=5000)
    reset_after_silence_sec: float = Field(3.0, gt=0.0)
    reset_min_stream_sec: float = Field(60.0, ge=0.0)
    reset_force_stream_sec: float = Field(120.0, gt=0.0)

    @field_validator("incoming_chunk_ms", "outgoing_chunk_ms", "gpu_chunk_ms")
    @classmethod
    def _chunk(cls, v: int, info: ValidationInfo) -> int:
        if v == 0 and info.field_name == "gpu_chunk_ms":
            return v
        if v not in (80, 160, 320, 560, 1120):
            raise ValueError("chunk must be one of 80, 160, 320, 560, 1120 ms (Nemotron presets)")
        return v


class MtLocalConfig(_Section):
    model: str = "hy-mt2-1.8b-q4"
    manage_server: bool = True
    server_bin: str = "auto"
    threads: int = Field(4, ge=1, le=64)
    url: str = "http://127.0.0.1:18731"
    gpu_layers: Literal["auto"] | int = "auto"
    device: str = "auto"  # "auto" (discrete GPU first) | llama.cpp device id, e.g. "Vulkan1"
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    top_p: float = Field(0.6, gt=0.0, le=1.0)
    top_k: int = Field(20, ge=0)
    repetition_penalty: float = Field(1.05, ge=1.0, le=2.0)


class MtClaudeCliConfig(_Section):
    bin: str = "claude"
    model: str = "haiku"
    restart_every: int = Field(40, ge=1)
    restart_minutes: float = Field(20, gt=0)


class MtClaudeApiConfig(_Section):
    model: str = "claude-haiku-5-5"
    key_env: str = "ANTHROPIC_API_KEY"
    key_file: str = ""


class MtHybridConfig(_Section):
    partial: Literal["local"] = "local"
    final: Literal["claude-cli", "claude-api", "local"] = "claude-cli"


class MtRefineConfig(_Section):
    """Careful second pass (DL-42): finished sentences are re-translated in the background with
    more context and replace the fast translation on screen (shown in ``refined_color``)."""

    enabled: bool = True
    backend: Literal["auto", "local", "assist", "claude-cli", "claude-api"] = "auto"
    settle_sec: float = Field(1.5, ge=0.0, le=30.0)  # the newest sentence waits this long before the pass
    max_chars: int = Field(500, ge=50, le=4000)  # one block of sentences per request
    context_blocks: int = Field(2, ge=0, le=10)  # earlier refined blocks given as context
    # find questions in the original (words, "?", intonation), give them "?" and question_color (DL-68)
    questions: bool = True
    # the same on the instant translation as soon as a phrase is finished (DL-70); the careful pass redoes it
    questions_fast: bool = True


class MtConfig(_Section):
    backend: TranslatorName = "local"  # free and private by default; auto may pick Claude (DL-45)
    context_turns: int = Field(2, ge=0, le=10)
    debounce_ms_local: int = Field(250, ge=0)
    debounce_ms_local_gpu: int = Field(100, ge=0)  # translation takes ~0.15 s on a GPU: update more often
    debounce_ms_claude: int = Field(900, ge=0)
    min_words_partial: int = Field(2, ge=1)
    final_timeout_sec: float = Field(6.0, gt=0)
    translate_outgoing_partials: bool = True
    local: MtLocalConfig = MtLocalConfig()
    claude_cli: MtClaudeCliConfig = MtClaudeCliConfig()
    claude_api: MtClaudeApiConfig = MtClaudeApiConfig()
    hybrid: MtHybridConfig = MtHybridConfig()
    refine: MtRefineConfig = MtRefineConfig()


class LaneStyle(_Section):
    visible: bool = True
    # Windows / macOS (DL-95): the subtitle windows are left out of screen sharing; True shows this lane in
    # the shared picture (the viewer's language when watching together). Linux cannot exclude windows.
    in_screen_share: bool = False
    # steady live text (DL-83): within a turn the box only grows, wrapped text is left-aligned
    stable: bool = True
    monitor: str = "focused"
    anchor: Literal["bottom", "top"] = "bottom"
    margin_pct: float = Field(8, ge=0, le=95)
    # ~65 characters a line at 1080p: long lines make the eye travel (subtitling guidelines, DL-90)
    max_width_pct: float = Field(60, gt=5, le=100)
    font_px: int = Field(34, ge=8, le=200)
    font_family: str = ""  # "" = [overlay] font_family
    bold: bool = True
    color: str = "#FFE45C"  # fast text (live, may still change)
    refined_color: str = "#B9F5B0"  # text the careful pass has re-translated (DL-42)
    question_color: str = "#8FD3FF"  # questions found by the careful pass (DL-68)
    background: str = "rgba(0,0,0,0.55)"
    show_source: bool = True
    source_font_px: int = Field(20, ge=6, le=200)
    source_color: str = "#C8C8C8"
    # the original in its own plate of fixed width and height at the screen edge, left-aligned: the
    # translation grows above it and no longer drags it around (DL-58); false = one line inside the plate
    # how much of the original is shown, independently of the translation (DL-61): the last sentence
    # being said, the whole current phrase, or the same window as the translation
    source_scope: Literal["sentence", "utterance", "same"] = "sentence"
    source_separate: bool = True
    source_max_lines: int = Field(2, ge=1, le=6)
    source_background: str = "rgba(0,0,0,0.45)"
    previous_opacity: float = Field(0.7, ge=0.1, le=1.0)
    outline_px: int = Field(2, ge=0, le=8)
    outline_color: str = "#000000"
    corner_radius: int = Field(10, ge=0, le=40)
    # "anchor": centred, at margin_pct from the top/bottom edge; "free": where it was dragged to
    # (move mode, DL-47): x_pct = horizontal centre, y_pct = bottom edge, in % of the monitor
    position: Literal["anchor", "free"] = "anchor"
    x_pct: float = Field(50.0, ge=0.0, le=100.0)
    y_pct: float = Field(90.0, ge=0.0, le=100.0)
    max_lines: int = Field(2, ge=1, le=10)
    show_previous: bool = True
    label: bool = False
    # line (one live line) | sentence | utterance (since the last pause) | turn (until the other side
    # speaks) | all (everything since the start; the screen shows the last turn_max_lines lines)
    scope: Scope = "turn"
    turn_max_lines: int = Field(5, ge=1, le=30)
    turn_gap_sec: float = Field(20.0, gt=0)  # silence that ends a "turn" even if the other side stays quiet


def _outgoing_style() -> LaneStyle:
    # dimmer and smaller than incoming: the translation into my language is the brightest text (DL-39)
    return LaneStyle(margin_pct=22, font_px=24, color="#B8C2CC", background="rgba(0,0,0,0.40)", show_source=False,
                     source_font_px=16, show_previous=False, label=True, scope="utterance")


def _assist_style() -> LaneStyle:
    return LaneStyle(anchor="top", margin_pct=4, max_width_pct=45, font_px=19, color="#A9C1D9",
                     background="rgba(0,0,0,0.35)", show_source=False, max_lines=3, show_previous=False, label=True)


class OverlayConfig(_Section):
    backend: OverlayBackend = "auto"
    x11_bypass_wm: bool = False
    font_family: str = "Inter, Noto Sans, sans-serif"
    incoming: LaneStyle = LaneStyle()
    outgoing: LaneStyle = Field(default_factory=_outgoing_style)
    assist: LaneStyle = Field(default_factory=_assist_style)

    @field_validator("outgoing", "assist", mode="before")
    @classmethod
    def _merge_lane_defaults(cls, v: Any, info: ValidationInfo) -> Any:
        """A partial ``[overlay.outgoing]`` table keeps that lane's own defaults for the other keys."""
        if isinstance(v, dict):
            base = _outgoing_style() if info.field_name == "outgoing" else _assist_style()
            return {**base.model_dump(), **v}
        return v

    def lane(self, lane: Lane) -> LaneStyle:
        return self.incoming if lane == "incoming" else self.outgoing


class ShareModeConfig(_Section):
    incoming: str = "auto"
    outgoing: str = "keep"
    auto_detect: bool = True  # watch for the browser/Zoom "you are sharing" indicator window
    auto_action: Literal["share", "hide_all"] = "share"  # what to do while sharing is detected
    detect_patterns: list[str] = Field(default_factory=list)  # extra title regexes (case-insensitive)
    # what else to hide while sharing (DL-48): reply suggestions, start-up notice, the panel, the tray icon
    assist: Literal["hide", "keep"] = "hide"
    notice: Literal["hide", "keep"] = "hide"
    panel: Literal["hide", "keep"] = "keep"
    tray: Literal["hide", "keep"] = "keep"

    @field_validator("incoming", "outgoing")
    @classmethod
    def _action(cls, v: str) -> str:
        if v in ("auto", "hide", "keep") or (v.startswith("move:") and len(v) > 5):
            return v
        raise ValueError("share_mode action must be auto | hide | keep | move:<monitor>")


class HotkeysConfig(_Section):
    toggle_incoming: str = "<Ctrl><Alt>1"
    toggle_outgoing: str = "<Ctrl><Alt>2"
    share_mode: str = "<Ctrl><Alt>s"
    pause: str = "<Ctrl><Alt>p"
    quit: str = "<Ctrl><Alt>q"
    hide_all: str = "<Ctrl><Alt>h"
    scope: str = "<Ctrl><Alt>l"
    assist: str = "<Ctrl><Alt>a"
    move: str = "<Ctrl><Alt>m"
    chat: str = "<Ctrl><Alt>c"  # conversation panel on/off


class AssistConfig(_Section):
    """Reply suggestions for me from a local LLM (shown only to me, hidden in share mode)."""

    enabled: bool = True  # active only if the model is downloaded
    model: str = "qwen3-4b-instruct-q4"
    language: Literal["mine", "their"] = "mine"
    url: str = "http://127.0.0.1:18733"
    threads: int = Field(4, ge=1, le=64)
    gpu_layers: Literal["auto"] | int = "auto"
    device: str = "auto"
    min_words: int = Field(3, ge=1)
    # suggest only when the other side asked a question (words, "?", intonation — DL-68/80); questions
    # are suggested for in any case, and answered directly
    only_questions: bool = False
    context_turns: int = Field(6, ge=0, le=30)
    show_sec: float = Field(30.0, gt=0)
    timeout_sec: float = Field(8.0, gt=0)


class LaneEngines(_Section):
    """Per-lane input → output (DL-49): languages and the engine of every stage."""

    # what this lane listens to: its own capture (incoming: the speakers, outgoing: the microphone) or
    # "incoming" — the same sound as the first lane, recognised once and translated into a second
    # language (two languages for one film, DL-51; outgoing only)
    source: Literal["own", "incoming"] = "own"
    src: str = ""  # language spoken on this lane; "" = from [session] (incoming: their, outgoing: mine)
    dst: str = ""  # language of its subtitles; "" = from [session]
    # default = the global section; provider:<name> = a [providers.<name>] service
    asr: str = "default"  # default ([asr]) | auto | sherpa-nemotron | whisper-chunked | nemo-gpu | provider:<name>
    fast: str = "default"  # default ([mt]) | auto | local | none | hybrid | claude-cli | claude-api | provider:<name>
    careful: str = "default"  # default ([mt.refine]) | off | auto | local | assist | claude-* | provider:<name>

    @field_validator("src", "dst")
    @classmethod
    def _lang(cls, v: str, info: ValidationInfo) -> str:
        v = v.strip().lower()
        if v == "" or (v == "auto" and info.field_name == "src") or _LANG_RE.fullmatch(v):
            return v
        raise ValueError(f"invalid language code: {v!r}")

    @field_validator("asr")
    @classmethod
    def _asr(cls, v: str) -> str:
        return _engine(v, ASR_ENGINES)

    @field_validator("fast")
    @classmethod
    def _fast(cls, v: str) -> str:
        return _engine(v, FAST_ENGINES)

    @field_validator("careful")
    @classmethod
    def _careful(cls, v: str) -> str:
        return _engine(v, CAREFUL_ENGINES)


class LanesConfig(_Section):
    incoming: LaneEngines = LaneEngines()
    outgoing: LaneEngines = LaneEngines()

    def lane(self, lane: Lane) -> LaneEngines:
        return self.incoming if lane == "incoming" else self.outgoing


class ProviderConfig(_Section):
    """A third-party service any stage can use (``provider:<name>``, DL-49). Keys are never stored
    here: ``key_env`` or ``key_file`` (default ``~/.config/callsubs/keys/<name>``, 0600)."""

    kind: Literal["openai-chat", "openai-asr", "deepl", "openai-tts"]
    base_url: str = ""  # OpenAI-compatible: https://api.openai.com/v1, https://openrouter.ai/api/v1,
    #                     http://127.0.0.1:11434/v1 (Ollama) …; deepl: https://api-free.deepl.com/v2
    model: str = ""
    key_env: str = ""
    key_file: str = ""
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    timeout_sec: float = Field(20.0, gt=0)
    prompt: str = ""  # openai-chat: own system prompt ("{lang}" = target language)
    partial_step_sec: float = Field(1.0, ge=0.0)  # openai-asr: re-transcribe the phrase every N s; 0 = finals only


def _broadcast_style(lane: str) -> LaneStyle:
    # sizes are for a 1080-pixel-high frame and scale with the broadcast picture
    if lane == "incoming":
        return LaneStyle(visible=False, margin_pct=6, max_width_pct=65, font_px=38, source_font_px=22,
                         show_source=False)
    return LaneStyle(visible=True, margin_pct=6, max_width_pct=65, font_px=38, color="#FFFFFF", show_source=False,
                     show_previous=False, scope="utterance", max_lines=2)


class BroadcastConfig(_Section):
    """The broadcast window (DL-51, DL-54): a live copy of my screen (or of one window) with chosen
    subtitles burnt in. Share THIS window in the call app: the viewers see their subtitles, while
    my own subtitles stay on my screen only. X11 only (Wayland gives no access to other windows)."""

    enabled: bool = False
    # screen: a copy of a whole monitor as the screen share would show it, but without CallSubs' own
    # windows (my subtitles, the panel) — built from the visible windows (DL-54); window: one window
    source: Literal["screen", "window"] = "screen"
    monitor: str = "primary"  # screen: "primary" or a connector name ("eDP", "HDMI-1")
    window_class: str = ""  # window: WM_CLASS of the source window, e.g. "google-chrome", "mpv", "vlc"
    window_title: str = ""  # part of its title (case-insensitive); "" = the largest window of that class
    # the exact window picked in the panel (X11 id, valid for that window's lifetime): while set, only that
    # window is copied; when it closes the broadcast shows a notice instead of picking another window
    window_id: int = Field(0, ge=0)
    fps: int = Field(20, ge=1, le=60)  # each frame copies the source window (~15 ms at 2.5K): 20 fps ≈ 40 % of a core
    max_width: int = Field(1920, ge=320, le=7680)  # the picture is scaled down to this width
    crop_left_pct: float = Field(0.0, ge=0.0, le=45.0)
    crop_top_pct: float = Field(0.0, ge=0.0, le=45.0)
    crop_right_pct: float = Field(0.0, ge=0.0, le=45.0)
    crop_bottom_pct: float = Field(0.0, ge=0.0, le=45.0)
    keep_below: bool = False  # keep the window under the others (it is still shared; watch the film itself)
    incoming: LaneStyle = Field(default_factory=lambda: _broadcast_style("incoming"))
    outgoing: LaneStyle = Field(default_factory=lambda: _broadcast_style("outgoing"))

    @field_validator("incoming", "outgoing", mode="before")
    @classmethod
    def _merge_defaults(cls, v: Any, info: ValidationInfo) -> Any:
        if isinstance(v, dict):
            return {**_broadcast_style(str(info.field_name)).model_dump(), **v}
        return v

    @model_validator(mode="before")
    @classmethod
    def _keep_window_source(cls, data: Any) -> Any:
        """A config that already names a source window (written before ``source`` existed) keeps
        broadcasting that one window: switching it silently to the whole screen would show the
        viewers more than was chosen (security review, DL-54)."""
        chosen = isinstance(data, dict) and any(data.get(k) for k in ("window_class", "window_title", "window_id"))
        if chosen and isinstance(data, dict) and "source" not in data:
            return {**data, "source": "window"}
        return data

    def lane(self, lane: Lane) -> LaneStyle:
        return self.incoming if lane == "incoming" else self.outgoing


TTS_ENGINES = ("auto", "piper", "command")


class DubLane(_Section):
    """Dubbing of one lane (DL-55): its subtitles spoken by a synthesiser.

    incoming: the call's / computer's sound is intercepted (a virtual speaker becomes the default
    output), I hear the synthesised translation and, quieter, the original. outgoing: my microphone
    is recognised and translated, the synthesised speech goes into the virtual microphone
    "CallSubs Microphone" — choose it as the microphone in the call app."""

    enabled: bool = False
    # auto (a local Piper voice for the language) | piper | clone:<my voice> (calibrated, DL-63) |
    # provider:<name> (openai-tts) | command | plugin:<module>:<Class> — a Python class with the TTSEngine
    # interface (e.g. my own trained voice)
    engine: str = "auto"
    voice: str = ""  # piper: model name (piper-ru_RU-irina-medium); openai-tts: voice id; plugin: its own
    speed: float = Field(1.1, ge=0.5, le=2.0)  # dubbing must keep pace with live speech
    volume: int = Field(100, ge=0, le=200)  # % of the synthesised speech
    original_volume: int = Field(15, ge=0, le=100)  # % of the original sound still heard / sent
    # the original's speech band (300–3400 Hz) this much quieter, its music and noise as they are (DL-75);
    # 0 = off. With it, a higher original_volume (40–70 %) keeps the background without the voice on top
    original_voice_cut_db: float = Field(0.0, ge=0.0, le=30.0)
    # incoming: separate the original's voice from its background in real time (DL-76, NVIDIA GPU, model
    # uvr-mdxnet-9482): the background at background_volume %, the voice at original_volume %; the
    # original is delayed by ≈ 2 s. Without a GPU / if it fails: the plain original (or the filter above)
    separate_voice: bool = False
    # uvr-mdxnet-9482 (30 MB, 0.18 s of GPU per 1.5 s) | uvr-mdx-net-voc-ft (67 MB, +1 dB, 0.34 s) — DL-81
    separation_model: Literal["uvr-mdxnet-9482", "uvr-mdx-net-voc-ft"] = "uvr-mdxnet-9482"
    background_volume: int = Field(100, ge=0, le=150)
    command: list[str] = Field(default_factory=list)  # engine "command": argv; text on stdin, WAV on stdout
    options: dict[str, str] = Field(default_factory=dict)  # free settings for plugins (paths, speaker id …)
    # a voice per speaker (DL-72, needs [speakers]): speaker 1 keeps ``voice``, the others get these
    # (Piper model names or service voice ids); empty = other installed Piper voices of the language
    voice_per_speaker: bool = True
    speaker_voices: list[str] = Field(default_factory=list)

    @field_validator("engine")
    @classmethod
    def _engine_name(cls, v: str) -> str:
        v = v.strip()
        if v in TTS_ENGINES or provider_ref(v) is not None or re.fullmatch(r"plugin:[\w.]+:\w+", v) \
                or re.fullmatch(r"clone:[\w\- ]{1,40}", v):
            return v
        raise ValueError("dub engine must be auto | piper | command | clone:<my voice> | provider:<name> | "
                         "plugin:<module>:<Class>")


class DubConfig(_Section):
    incoming: DubLane = DubLane()
    outgoing: DubLane = Field(default_factory=lambda: DubLane(original_volume=0))
    max_lag_sec: float = Field(6.0, gt=0)  # speech this far behind → faster, then older phrases are skipped
    # where I hear the dub: empty = the default output, or — if that is a virtual sink (another app's) — a
    # real device (playing, Bluetooth first); or a sink name from `pactl list short sinks`
    output_device: str = ""
    # speak each complete, stable sentence of a translation still in progress instead of waiting for the
    # end of the utterance (long utterances otherwise add their whole length to the delay, DL-57)
    early: bool = True
    # pauses follow the speaker (DL-71): the silence between two phrases of the original is repeated
    # (scaled, capped) even when the dub is behind; where the speaker did not pause, the dub does not either
    follow_pauses: bool = True
    pause_scale: float = Field(0.6, ge=0.0, le=1.5)
    max_pause_sec: float = Field(1.2, ge=0.0, le=5.0)
    sentence_pause_sec: float = Field(0.15, ge=0.0, le=1.0)  # a breath between sentences of one phrase
    # save my microphone phrases (WAV + text, LJSpeech layout) to train my own voice later; private, opt-in
    collect_my_voice: bool = False

    def lane(self, lane: Lane) -> DubLane:
        return self.incoming if lane == "incoming" else self.outgoing


class SpeakersConfig(_Section):
    """Who is speaking (DL-69): each voice gets its own colour — several people at the other end or at
    my microphone. Needs the 27 MB model ``wespeaker-resnet34``."""

    enabled: bool = True
    incoming: bool = True
    outgoing: bool = True
    style: Literal["tag", "text"] = "tag"  # tag: a coloured ● where the speaker changes; text: colour the text
    threshold: float = Field(0.8, ge=0.3, le=0.95)  # cosine similarity to count as the same voice
    min_new_sec: float = Field(1.5, ge=0.5, le=10.0)  # shorter phrases never start a new voice
    # a long phrase (≥ split_min_sec) is checked in 1.5 s windows for a second person (DL-74)
    split: bool = True
    split_min_sec: float = Field(4.0, ge=2.5, le=30.0)
    show_names: bool = True  # a speaker renamed in the panel ("Voice 2" → "Anna"): "● Anna" in the subtitles
    palette: list[str] = Field(default_factory=lambda: ["#FFD166", "#06D6A0", "#EF476F", "#4CC9F0", "#F78C6B",
                                                         "#B388EB", "#9BE564", "#FF9EC4"])


class UiConfig(_Section):
    @field_validator("language")
    @classmethod
    def _ui_language(cls, v: str) -> str:
        from callsubs.i18n import CODES

        v = v.strip().lower()
        if v != "auto" and v not in CODES:
            raise ValueError(f"unknown interface language {v!r}: auto or one of {', '.join(sorted(CODES))}")
        return v

    # interface language (DL-79): auto = my language (session.mine) if the interface has it, else English;
    # or a code from callsubs.i18n.LANGUAGES (24 languages)
    language: str = "auto"
    # Claude console (DL-89): auto = the official claude CLI if installed, else the Anthropic API with a key
    assistant_engine: Literal["auto", "claude-cli", "claude-api"] = "auto"
    assistant_model_cli: str = "sonnet"  # model alias for `claude -p`
    assistant_model_api: str = "claude-sonnet-5-5"  # model for the API
    keep_warm_min: float = Field(10.0, ge=0.0)  # switched off: models stay loaded this long (fast re-start)
    startup_notice: bool = True  # show start-up progress on screen where the subtitles appear
    close_to_tray: bool = True  # closing the panel window keeps subtitles running (tray icon)
    show_tray: bool = True  # tray icon of the panel
    show_in_taskbar: bool = True  # the panel window in the taskbar / dock
    hide_all_hides_app: bool = False  # "hide everything" also hides the panel window and the tray icon


class ChatConfig(_Section):
    """Conversation panel (DL-98): a side window like a messenger — every speaker's lines in my language,
    my own lines translated back for a self-check. While it is on, the subtitles at the bottom are hidden
    (the pipeline runs as usual). The text lives only in the window's memory."""

    enabled: bool = False
    # language my own speech is translated into for the self-check: auto = my language below if set, else
    # the interface language if set explicitly, else my language ([session] mine)
    selfcheck_lang: str = "auto"
    # the call's languages while the panel is on (DL-99): they override [session] / [lanes.*] src and dst.
    # my native language ("" = [session] mine), the other side's, and the one we speak to each other
    # ("auto" = recognised); native = each speaks their own language (the switch in the window)
    my_lang: str = ""
    their_lang: str = "es-ar"
    dialogue_lang: str = "en"
    native: bool = False
    font_px: int = Field(16, ge=9, le=40)
    theme: Literal["system", "light", "dark"] = "system"
    opacity: float = Field(0.94, ge=0.3, le=1.0)  # of the window background (text stays opaque)
    density: Literal["compact", "comfortable"] = "comfortable"
    show_originals: bool = False  # under every message; each message has its own toggle too
    # a new message of the same speaker only after this much silence (otherwise the turn grows)
    turn_gap_sec: float = Field(25.0, ge=2.0, le=600.0)
    assist: bool = False  # reply suggestions stay off while the panel is on
    # window geometry; "" monitor = docked at the right edge of the incoming lane's monitor
    monitor: str = ""
    x: int = 0
    y: int = 0
    width: int = Field(0, ge=0)
    height: int = Field(0, ge=0)

    @field_validator("selfcheck_lang", "my_lang", "their_lang", "dialogue_lang")
    @classmethod
    def _lang(cls, v: str, info: ValidationInfo) -> str:
        v = v.strip().lower()
        if info.field_name == "my_lang" and v == "":
            return v
        auto = info.field_name in ("selfcheck_lang", "dialogue_lang")
        if not v or not re.fullmatch(r"auto|[a-z]{2,3}(-[a-z0-9]{2,8})?", v) or (v == "auto" and not auto):
            raise ValueError(f"{info.field_name}: {'auto or ' if auto else ''}a language code such as ru")
        return v


class LoggingConfig(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_text: bool = False


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CALLSUBS_",
        env_nested_delimiter="__",
        extra="forbid",
        validate_assignment=True,
    )
    _toml_path: ClassVar[Path | None] = None

    session: SessionConfig = SessionConfig()
    audio: AudioConfig = AudioConfig()
    vad: VadConfig = VadConfig()
    segment: SegmentConfig = SegmentConfig()
    asr: AsrConfig = AsrConfig()
    mt: MtConfig = MtConfig()
    overlay: OverlayConfig = OverlayConfig()
    share_mode: ShareModeConfig = ShareModeConfig()
    hotkeys: HotkeysConfig = HotkeysConfig()
    assist: AssistConfig = AssistConfig()
    lanes: LanesConfig = LanesConfig()
    broadcast: BroadcastConfig = BroadcastConfig()
    dub: DubConfig = DubConfig()
    speakers: SpeakersConfig = SpeakersConfig()
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    ui: UiConfig = UiConfig()
    chat: ChatConfig = ChatConfig()
    logging: LoggingConfig = LoggingConfig()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings]
        if cls._toml_path is not None and cls._toml_path.is_file():
            sources.append(TomlConfigSettingsSource(settings_cls, toml_file=cls._toml_path))
        return tuple(sources)

    @model_validator(mode="after")
    def _check(self) -> Config:
        if not (self.session.incoming_enabled or self.session.outgoing_enabled):
            raise ValueError("both lanes are disabled")
        for name in self.providers:
            if not _PROVIDER_RE.fullmatch(name):
                raise ValueError(f"provider name {name!r}: lowercase letters, digits, '-' and '_'")
        if self.lanes.outgoing.source == "incoming" and self.session.outgoing_enabled \
                and not self.session.incoming_enabled:
            raise ValueError("lanes.outgoing.source = incoming needs the incoming lane to be enabled")
        if self.lanes.incoming.source != "own":
            raise ValueError("lanes.incoming.source must be own (only the second lane can share the first one's sound)")
        for ln in LANES:
            ref = provider_ref(self.dub.lane(ln).engine)
            if ref is not None and (ref not in self.providers or self.providers[ref].kind != "openai-tts"):
                raise ValueError(f"dub.{ln}.engine: provider {ref!r} must be defined with kind = \"openai-tts\"")
        kinds = {"asr": ("openai-asr",), "fast": ("openai-chat", "deepl"), "careful": ("openai-chat", "deepl")}
        for ln in LANES:
            le = self.lanes.lane(ln)
            for stage, ok in kinds.items():
                ref = provider_ref(getattr(le, stage))
                if ref is None:
                    continue
                prov = self.providers.get(ref)
                if prov is None:
                    raise ValueError(f"lanes.{ln}.{stage}: provider {ref!r} is not defined in [providers]")
                if prov.kind not in ok:
                    raise ValueError(f"lanes.{ln}.{stage}: provider {ref!r} is {prov.kind}, needs {' or '.join(ok)}")
        return self

    def lane_langs(self, lane: Lane) -> tuple[str, str]:
        """(source, destination) language for a lane (TRANSLATION §3); [lanes.*] src/dst override."""
        s = self.session
        chat = self.chat_langs()
        if chat is not None and not self.mirrored(lane):
            return (chat[2], chat[0]) if lane == "incoming" else (chat[3], chat[1])
        if lane == "incoming":
            src, dst = s.their, s.mine
        else:
            src, dst = s.mine, (s.their_default if s.their == "auto" else s.their)
            if self.lanes.outgoing.source == "incoming":
                src = self.lane_langs("incoming")[0]  # the same sound as the first lane
        le = self.lanes.lane(lane)
        return le.src or src, le.dst or dst

    def mirrored(self, lane: Lane) -> bool:
        """The lane has no capture of its own: it translates the first lane's recognised speech."""
        return lane == "outgoing" and self.lanes.outgoing.source == "incoming"

    def lane_engine(self, lane: Lane, stage: Literal["asr", "fast", "careful"]) -> str:
        """The engine of a stage with "default" resolved to the global sections."""
        v = getattr(self.lanes.lane(lane), stage)
        if v != "default":
            return str(v)
        if stage == "asr":
            return self.asr.backend
        if stage == "fast":
            return self.mt.backend
        return self.mt.refine.backend if self.mt.refine.enabled else "off"

    def chat_langs(self) -> tuple[str, str, str, str] | None:
        """While the conversation panel is on (DL-99): (my language, theirs, what they speak, what I speak).
        Dialogue: both speak the dialogue language; native: each speaks their own."""
        c = self.chat
        if not c.enabled:
            return None
        mine = c.my_lang or self.session.mine
        if c.native:
            return mine, c.their_lang, c.their_lang, mine
        return mine, c.their_lang, c.dialogue_lang, c.dialogue_lang

    def selfcheck_langs(self) -> tuple[str, str]:
        """(source, destination) of the self-check: my speech → the language I read best (DL-98)."""
        dst = self.chat.selfcheck_lang
        if dst == "auto":
            dst = self.chat.my_lang or (self.ui.language if self.ui.language != "auto" else self.session.mine)
        return self.lane_langs("outgoing")[0], dst

    def theirs_langs(self) -> tuple[str, str]:
        """(source, destination) of the other side's own view (DL-99): their speech → their language."""
        return self.lane_langs("incoming")[0], self.chat.their_lang

    def lane_enabled(self, lane: Lane) -> bool:
        return self.session.incoming_enabled if lane == "incoming" else self.session.outgoing_enabled


def load_config(path: Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Load config: ``overrides`` (CLI) > env > TOML at ``path`` (default XDG) > defaults."""
    toml_path = path if path is not None else paths.config_file()
    if path is not None and not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    if toml_path.is_file():
        # parse early to report TOML syntax errors with the file name
        with open(toml_path, "rb") as f:
            tomllib.load(f)
    Config._toml_path = toml_path
    try:
        return Config(**(overrides or {}))
    finally:
        Config._toml_path = None


def nest(flat: dict[str, Any]) -> dict[str, Any]:
    """{"session.their": "en"} → {"session": {"their": "en"}}; None values are dropped."""
    out: dict[str, Any] = {}
    for key, value in flat.items():
        if value is None:
            continue
        cur = out
        *parents, leaf = key.split(".")
        for p in parents:
            cur = cur.setdefault(p, {})
        cur[leaf] = value
    return out


def _toml_value(v: Any) -> str:
    if isinstance(v, list | tuple):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return repr(v)
    s = str(v).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'


def save_config(cfg: Config, path: Path | None = None) -> Path:
    """Write the values that differ from the defaults as TOML (the control panel remembers
    choices this way). Defaults are left out so that improved defaults reach existing users."""
    target = path or paths.config_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# CallSubs settings: only values that differ from the defaults (docs/CONFIG.md)", ""]
    Config._toml_path = None
    defaults = Config.model_construct()

    def emit(prefix: str, model: BaseModel, default: BaseModel | None) -> None:
        """``default`` None: write every value (entries of a user-defined table like [providers.x])."""
        scalars: list[tuple[str, Any]] = []
        nested: list[tuple[str, BaseModel, BaseModel | None]] = []
        for name in type(model).model_fields:
            v = getattr(model, name)
            d = getattr(default, name, None) if default is not None else None
            if isinstance(v, BaseModel):
                nested.append((name, v, d))
            elif isinstance(v, dict) and v and all(isinstance(x, BaseModel) for x in v.values()):
                nested += [(f"{name}.{key}", item, None) for key, item in v.items()]
            elif default is None or v != d:
                scalars.append((name, v))
        if scalars:
            lines.append(f"[{prefix}]")
            lines.extend(f"{k} = {_toml_value(v)}" for k, v in scalars)
            lines.append("")
        for k, v, d in nested:
            emit(f"{prefix}.{k}", v, d)

    for name in Config.model_fields:
        v = getattr(cfg, name)
        if isinstance(v, dict):
            for key, item in v.items():
                emit(f"{name}.{key}", item, None)
        else:
            emit(name, v, getattr(defaults, name))
    tmp = target.with_suffix(".tmp")
    tmp.write_text("\n".join(lines))
    tmp.replace(target)
    return target
